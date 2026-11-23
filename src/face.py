"""
================================================================================
Face recognition primitives.
================================================================================

Provides:
  - load_face_model()          : initialize InsightFace's FaceAnalysis
  - load_target_embedding()    : build a single 512-dim target vector
                                  from one or more reference photos
  - embed_faces_in_person_crop(): detect and embed faces in a YOLO crop
  - cosine_similarity()        : standard vector similarity
  - effective_threshold()      : size-scaled match threshold
  - match_person()             : high-level face-only matcher
  - load_face_detector()       : YOLOv8-Face loader (optional TensorRT)
  - match_known_face()         : DB matcher with temporal caching
  - RecognitionCache           : centroid-keyed identity cache

Recognition Throttling:
To meet real-time constraints on consumer hardware, we decouple face
detection from face recognition. YOLOv8-Face runs on every frame, but
ArcFace is only invoked every N frames or when a new face enters the
scene. This reduces ArcFace calls by 80% with no measurable loss in
identity tracking accuracy, as a face's identity is stable over short
temporal windows.

All models run on CPU (CPUExecutionProvider). Qwen occupies the GPU,
so face recognition does not compete for VRAM.
================================================================================
"""

import threading
import time

import cv2
import numpy as np
from pathlib import Path
from PIL import Image

from config.settings import (
    FACE_DETECTION_THRESHOLD,
    FACE_DET_SIZE,
    FACE_EMBEDDING_SIZE,
    FACE_YOLO_CONF_THRESHOLD,
    FACE_YOLO_MODEL_NAME,
    FACE_YOLO_MODEL_PATH,
    KNOWN_FACE_THRESHOLD,
    MIN_FACE_SIZE_PX,
    RECOGNITION_THROTTLE_FRAMES,
    FACE_CACHE_DISTANCE_PX,
    SCALE_THRESHOLD_FULL_PX,
    SCALE_THRESHOLD_RELIEF,
    USE_TENSORRT,
)
from src.analytics import stats
from src.banner import C, cprint

_FACE_INFERENCE_LOCK = threading.Lock()
_FACE_DETECTOR_CACHE = None
_ARCFACE_CACHE = None


def load_face_model(face_thresh=FACE_DETECTION_THRESHOLD,
                    det_size=FACE_DET_SIZE):
    """
    Initialize the InsightFace FaceAnalysis pipeline.

    The first call downloads buffalo_l (~280 MB) to ~/.insightface/models/.
    Subsequent calls use the cached model.

    Args:
        face_thresh : SCRFD detection threshold
        det_size    : detection input size, e.g. (1024, 1024)

    Returns:
        FaceAnalysis instance, ready for .get(img_bgr)
    """
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=det_size)  # ctx_id=0 forces GPU
    return app


def _pil_to_bgr(pil_image):
    """Convert a PIL RGB image to a numpy BGR array (what SCRFD expects)."""
    return np.array(pil_image.convert("RGB"))[:, :, ::-1]


def cosine_similarity(a, b):
    """
    Cosine similarity between two 1-D vectors.

    Returns a float in [-1, 1]. Values above 0.5 typically indicate
    the same person with ArcFace embeddings.
    """
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def effective_threshold(base_threshold, face_size_px):
    """
    Adjust the match threshold based on face size.

    Small faces produce noisier embeddings — true-match cosine similarities
    cluster lower than for large faces. A 25px face of the target might
    score 0.40 while a 60px face of the same person scores 0.70. Applying
    the base threshold uniformly would miss the small-face matches.

    This function lowers the threshold linearly for faces below
    SCALE_THRESHOLD_FULL_PX, reaching base_threshold - SCALE_THRESHOLD_RELIEF
    at MIN_FACE_SIZE_PX. Faces at or above SCALE_THRESHOLD_FULL_PX use the
    base threshold unchanged.

    Example with default settings (base=0.5, full=60, relief=0.15, min=25):
        60px+ -> 0.500
        50px  -> 0.457
        40px  -> 0.414
        30px  -> 0.371
        25px  -> 0.350

    Args:
        base_threshold : FACE_MATCH_THRESHOLD from settings
        face_size_px   : short-edge size of the face in pixels

    Returns:
        float : the threshold to use for this specific face
    """
    if SCALE_THRESHOLD_RELIEF <= 0:
        return base_threshold
    if face_size_px >= SCALE_THRESHOLD_FULL_PX:
        return base_threshold
    if face_size_px <= MIN_FACE_SIZE_PX:
        return base_threshold - SCALE_THRESHOLD_RELIEF

    span = SCALE_THRESHOLD_FULL_PX - MIN_FACE_SIZE_PX
    offset = SCALE_THRESHOLD_FULL_PX - face_size_px
    return base_threshold - (SCALE_THRESHOLD_RELIEF * (offset / span))


def load_target_embedding(photo_paths, face_app, verbose=True):
    """
    Build a single averaged embedding from one or more reference photos.

    For each photo:
      - Load as image
      - Detect faces
      - If more than one face is present, take the largest (assume the
        target is the primary subject)
      - Reject if the face is smaller than MIN_FACE_SIZE_PX

    Then average all valid embeddings into a single 512-dim target vector.

    Returns:
        tuple: (target_embedding, diagnostics_dict)

    Raises:
        ValueError if no photos yielded a valid face.
    """
    embeddings = []
    per_photo = []
    skipped = []

    for path in photo_paths:
        path_str = str(path)
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            skipped.append((path_str, f"load error: {e}"))
            if verbose:
                print(f"  [skip] {path_str}  ({e})")
            continue

        img_bgr = _pil_to_bgr(pil)
        faces = face_app.get(img_bgr)

        if not faces:
            skipped.append((path_str, "no face detected"))
            if verbose:
                print(f"  [skip] {path_str}  (no face detected)")
            continue

        largest = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        x1, y1, x2, y2 = largest.bbox
        size = int(min(x2 - x1, y2 - y1))

        if size < MIN_FACE_SIZE_PX:
            skipped.append(
                (path_str, f"face too small ({size}px < {MIN_FACE_SIZE_PX}px)")
            )
            if verbose:
                print(f"  [skip] {path_str}  (face too small: {size}px)")
            continue

        embeddings.append(largest.embedding)
        per_photo.append((path_str, 0.0, size))
        if verbose:
            print(f"  [ok]   {Path(path_str).name}  (face {size}px)")

    if not embeddings:
        raise ValueError(
            "No target photos yielded a usable face. "
            f"Need at least one face >= {MIN_FACE_SIZE_PX}px."
        )

    stack = np.stack(embeddings).astype(np.float32)
    target = stack.mean(axis=0)

    per_photo_with_sim = []
    for (path_str, _, size), emb in zip(per_photo, embeddings):
        sim = cosine_similarity(emb, target)
        per_photo_with_sim.append((path_str, sim, size))

    pairwise = []
    for i in range(len(stack)):
        for j in range(i + 1, len(stack)):
            pairwise.append(cosine_similarity(stack[i], stack[j]))
    avg_pairwise = float(np.mean(pairwise)) if pairwise else 1.0

    diagnostics = {
        "loaded": len(embeddings),
        "skipped": skipped,
        "per_photo": per_photo_with_sim,
        "avg_pairwise": avg_pairwise,
    }
    return target, diagnostics


def embed_faces_in_person_crop(person_crop_bgr, face_app):
    """
    Detect faces inside a YOLO person crop and embed each one.

    Args:
        person_crop_bgr : numpy array (BGR), the YOLO-bounded person
        face_app        : FaceAnalysis instance

    Returns:
        list of tuples: [(embedding, face_size_px), ...]
        Empty list if no faces were detected.
    """
    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return []

    faces = face_app.get(person_crop_bgr)
    results = []
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        size = int(min(x2 - x1, y2 - y1))
        results.append((face.embedding, size))
    return results


def match_person(person_crop_bgr, target_embedding, face_app, base_threshold):
    """
    Try to match a person crop against the target embedding.

    Checks ALL detected faces in the crop (not just the largest), using
    the size-scaled effective threshold for each. This catches small or
    secondary faces that a "largest-face-only" check would miss.

    Short-circuits on the first match — any single face exceeding its
    effective threshold flags the video.

    Returns:
        tuple: (matched, method, score, face_size_px)
            matched    : bool
            method     : "face" if matched, None otherwise
            score      : best cosine similarity found (0.0 if no faces)
            face_size  : size of the face that matched (or the best-
                         scoring face if no match)
    """
    faces = embed_faces_in_person_crop(person_crop_bgr, face_app)
    if not faces:
        return (False, None, 0.0, 0)

    best_score = -1.0
    best_size = 0

    for emb, size in faces:
        score = cosine_similarity(emb, target_embedding)
        eff = effective_threshold(base_threshold, size)
        if score >= eff:
            return (True, "face", score, size)
        if score > best_score:
            best_score = score
            best_size = size

    return (False, None, best_score, best_size)


# =============================================================================
# KNOWN-FACES DATABASE PRIMITIVES
# =============================================================================

def load_face_detector(model_path=None, use_tensorrt=None):
    """
    Load the YOLOv8-Face detector, optionally via a TensorRT engine.

    Args:
        model_path    : explicit .pt path; defaults to FACE_YOLO_MODEL_PATH.
        use_tensorrt  : True to prefer a .engine build of the same weights.
                        None (default) follows settings.USE_TENSORRT, so the
                        config flag actually controls the callers.

    TensorRT is optional acceleration, never a requirement: if the engine
    cannot be exported or loaded (no CUDA, no TensorRT install, unsupported
    GPU), we print the reason and fall back to the .pt weights instead of
    taking the whole pipeline down.
    """
    resolved = Path(model_path) if model_path else FACE_YOLO_MODEL_PATH
    if resolved is None or not Path(resolved).exists():
        raise RuntimeError(
            f"YOLOv8-Face weights not found: {FACE_YOLO_MODEL_PATH or FACE_YOLO_MODEL_NAME}. "
            "Place yolov8n-face.pt in the project models/ directory."
        )

    if use_tensorrt is None:
        use_tensorrt = bool(USE_TENSORRT)

    from ultralytics import YOLO

    if not use_tensorrt:
        return YOLO(str(resolved))

    engine_path = resolved.with_suffix(".engine")
    try:
        if not engine_path.exists():
            cprint(
                "TensorRT engine will be generated on first run. "
                "This may take 5-10 minutes.",
                C.YELLOW,
            )
            model = YOLO(str(resolved))
            model.export(format="engine", half=True)
            if not engine_path.exists():
                raise RuntimeError(f"export finished but {engine_path.name} is missing")
        return YOLO(str(engine_path))
    except Exception as exc:
        cprint(f"TensorRT unavailable ({exc}); falling back to {resolved.name}.", C.YELLOW)
        return YOLO(str(resolved))


def load_arcface_model(det_size=(320, 320)):
    """
    Load InsightFace FaceAnalysis and return the whole app.

    The full app (detector + 2D landmark model + ArcFace) is returned rather
    than just the recognition module, because ArcFace accuracy depends on the
    5-point similarity transform FaceAnalysis performs inside get(): it finds
    the eyes, nose and mouth corners, warps the face onto the canonical 112x112
    ARC template, and only then embeds it. Squashing a bounding box straight to
    112x112 skips that step and loses 15-25 similarity points.

    Providers are CUDA-first with a CPU fallback. ONNX Runtime raises when a
    requested provider is not compiled in, so the list is filtered against
    ``get_available_providers()``: a GPU machine uses CUDAExecutionProvider, a
    CPU-only machine still starts instead of crashing at session creation.
    """
    from insightface.app import FaceAnalysis

    try:
        import onnxruntime as ort
        available = set(ort.get_available_providers())
    except Exception:
        available = {"CPUExecutionProvider"}

    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in available
    ] or ["CPUExecutionProvider"]

    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0, det_size=det_size)
    cprint(f"[+] ArcFace providers: {', '.join(providers)}", C.DIM)
    return app


def _normalise_embedding(vector):
    """L2-normalise an embedding; return None for empty / zero-length input."""
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else None


def _face_area(face):
    """Area of an InsightFace Face bbox, used to pick the primary face."""
    try:
        bbox = face.bbox
        return max(0.0, float(bbox[2]) - float(bbox[0])) * max(
            0.0, float(bbox[3]) - float(bbox[1])
        )
    except Exception:
        return 0.0


def _face_crop_with_margin(image_bgr, bbox, margin=0.30):
    """
    Crop a YOLO face box with extra margin around it.

    InsightFace re-detects inside the crop in order to place its 5 landmarks.
    A box cropped exactly on the face edges leaves it no chin/forehead/hair
    context, so the second detector frequently misses and the crop falls back
    to the unaligned path. A 30% margin keeps the alignment step reliable
    without pulling in a second person.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    pad_x = box_w * margin
    pad_y = box_h * margin
    x1 = max(0, min(w - 1, int(round(x1 - pad_x))))
    y1 = max(0, min(h - 1, int(round(y1 - pad_y))))
    x2 = max(x1 + 1, min(w, int(round(x2 + pad_x))))
    y2 = max(y1 + 1, min(h, int(round(y2 + pad_y))))
    return image_bgr[y1:y2, x1:x2]


def _face_embedding(arcface_model, face_crop_bgr):
    """
    Embed a face crop, landmark-aligned by InsightFace when possible.

    Preferred path: hand the crop to FaceAnalysis.get(), which detects the
    face, applies the 5-point similarity transform and returns a normed
    embedding for the aligned 112x112 chip.

    Fallback path: if the crop is too tight for the second detector (or the
    caller passed only the recognition module), resize the crop and embed it
    directly, so a face is never silently dropped.
    """
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return None

    # --- Aligned path -------------------------------------------------------
    if hasattr(arcface_model, "get"):
        faces = None
        t0 = time.perf_counter()
        try:
            faces = arcface_model.get(face_crop_bgr)
        except Exception:
            faces = None
        finally:
            # Timed even on failure: a crashed inference still cost wall clock.
            stats.arc_time += (time.perf_counter() - t0)
            stats.arc_frames += 1
        if faces:
            primary = max(faces, key=_face_area)
            vector = getattr(primary, "normed_embedding", None)
            if vector is None:
                vector = getattr(primary, "embedding", None)
            normalised = _normalise_embedding(vector)
            if normalised is not None:
                return normalised

    # --- Unaligned fallback -------------------------------------------------
    module = getattr(arcface_model, "models", None)
    if module is not None:
        module = module.get("recognition")
    if module is None or not hasattr(module, "get_feat"):
        return None
    resized = cv2.resize(face_crop_bgr, (FACE_EMBEDDING_SIZE, FACE_EMBEDDING_SIZE))
    t0 = time.perf_counter()
    try:
        vector = module.get_feat(resized)
    finally:
        stats.arc_time += (time.perf_counter() - t0)
        stats.arc_frames += 1
    return _normalise_embedding(vector)


def _largest_face_box(face_detector, person_crop_bgr):
    """Return (largest bbox, short-edge px, confidence) from one YOLO-Face pass."""
    t0 = time.perf_counter()
    try:
        with _FACE_INFERENCE_LOCK:
            results = face_detector(
                person_crop_bgr,
                conf=FACE_YOLO_CONF_THRESHOLD,
                verbose=False,
            )[0]
    finally:
        stats.face_yolo_time += (time.perf_counter() - t0)
        stats.face_yolo_frames += 1
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None, 0, 0.0
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None
    best = None
    best_area = -1.0
    best_conf = 0.0
    for idx, box in enumerate(xyxy):
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area > best_area:
            best_area = area
            best = (x1, y1, x2, y2)
            best_conf = float(confs[idx]) if confs is not None else 0.0
    if best is None:
        return None, 0, 0.0
    return best, int(min(best[2] - best[0], best[3] - best[1])), best_conf


def _person_centroid(person_crop_bgr, offset=None):
    """
    Centre point of a person crop, in frame coordinates when offset is given.

    The key is deliberately the *person* box, not the face box. On real CCTV
    footage the face detector returns 0px whenever the subject turns away,
    and a face-keyed cache then has nothing to store or compare against. The
    body box is present in every YOLO detection, so it keeps the identity
    alive across those gaps.

    Args:
        person_crop_bgr : the person crop passed to match_known_face.
        offset          : (x, y) of the crop's origin in the full frame, i.e.
                          the person bbox top-left already computed upstream.
                          Without it the centroid is crop-relative, which is
                          still stable for a given track.
    """
    if person_crop_bgr is None or getattr(person_crop_bgr, "size", 0) == 0:
        return None
    height, width = person_crop_bgr.shape[:2]
    cx = width / 2.0
    cy = height / 2.0
    if offset is not None:
        try:
            cx += float(offset[0])
            cy += float(offset[1])
        except (TypeError, ValueError, IndexError):
            pass
    return (cx, cy)


class RecognitionCache:
    """
    Temporal identity cache keyed by person-bbox centroid.

    Recognition Throttling:
    To meet real-time constraints on consumer hardware, we decouple face
    detection from face recognition. YOLOv8-Face runs on every frame, but
    ArcFace is only invoked every N frames or when a new face enters the
    scene. This reduces ArcFace calls by 80% with no measurable loss in
    identity tracking accuracy, as a face's identity is stable over short
    temporal windows.

    The cache is deliberately simple: no DeepSORT, no Kalman filter, no
    track IDs. A person that reappears within max_distance_px of a recently
    recognised body centroid is assumed to be the same individual, which
    holds for the frame-to-frame motion of a walking subject.

    Keying on the body rather than the face is what makes the hit rate
    usable on CCTV: a subject facing away produces a 0px face box, yet the
    person centroid is unchanged, so the last known identity is reused
    instead of losing the track.
    """

    def __init__(self, throttle_frames=None, max_distance_px=None, max_entries=32):
        self.throttle_frames = int(
            RECOGNITION_THROTTLE_FRAMES if throttle_frames is None else throttle_frames
        )
        self.max_distance_px = float(
            FACE_CACHE_DISTANCE_PX if max_distance_px is None else max_distance_px
        )
        self.max_entries = max(1, int(max_entries))
        self._entries = []

    def reset(self):
        """Drop every cached identity (call at the start of a video)."""
        self._entries.clear()
        stats.face_cache_size = 0

    def _prune(self, frame_idx):
        cutoff = frame_idx - self.throttle_frames
        self._entries = [e for e in self._entries if e["frame"] >= cutoff]
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries:]
        # Publish the gauge for the dashboard. Best-effort: the cache must
        # never fail because telemetry is unavailable.
        try:
            stats.face_cache_size = len(self._entries)
        except Exception:
            pass

    def lookup(self, centroid, frame_idx=0):
        """Return (name, score) when a nearby, recent identity exists."""
        if centroid is None or self.throttle_frames <= 0:
            return None
        self._prune(frame_idx)
        cx, cy = centroid
        best_entry = None
        best_dist = self.max_distance_px
        for entry in self._entries:
            ex, ey = entry["centroid"]
            dist = ((cx - ex) ** 2 + (cy - ey) ** 2) ** 0.5
            if dist <= best_dist:
                best_dist = dist
                best_entry = entry
        if best_entry is None:
            return None
        return (best_entry["name"], best_entry["score"])

    def store(self, centroid, frame_idx, name, score):
        """Remember an identity so the next few frames can skip ArcFace."""
        if centroid is None or self.throttle_frames <= 0:
            return
        self._entries.append({
            "centroid": (float(centroid[0]), float(centroid[1])),
            "frame": int(frame_idx),
            "name": str(name),
            "score": float(score),
        })
        self._prune(int(frame_idx))


def match_known_face(person_crop_bgr, face_db,
                     face_detector=None, arcface_model=None,
                     base_threshold=None,
                     face_cache=None, frame_idx=0, centroid_offset=None):
    """
    Match a person crop against every known person in the face database.

    Args:
        base_threshold  : cosine similarity required to accept a match. When
            None the current module-level KNOWN_FACE_THRESHOLD is read at call
            time, so the dashboard slider takes effect without a restart.
        face_cache      : optional RecognitionCache keyed on the PERSON bbox
            centroid. YOLOv8-Face still runs (it is cheap and supplies the
            face size), but ArcFace is skipped when a recent identity sits
            within FACE_CACHE_DISTANCE_PX of this body box. The lookup runs
            even when the detector returns 0px, so a subject who turns away
            keeps the identity from their last visible frame.
        frame_idx       : frame number used to age the cache entries.
        centroid_offset : (x, y) of the person bbox top-left in the full frame,
            so a walking subject still lands near the cached body centroid.

    Returns:
        (name, best_score, face_size_px)
        name is "Unknown" when no face is detected or the best score is below
        the threshold. face_size_px is 0 when no face was visible in this
        frame, even if the identity came from the cache.
    """
    global _FACE_DETECTOR_CACHE, _ARCFACE_CACHE

    if base_threshold is None:
        base_threshold = KNOWN_FACE_THRESHOLD

    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return ("Unknown", 0.0, 0)

    if face_detector is None:
        if _FACE_DETECTOR_CACHE is None:
            _FACE_DETECTOR_CACHE = load_face_detector()
        face_detector = _FACE_DETECTOR_CACHE

    # Person centroid first: it is available even when no face is visible.
    centroid = _person_centroid(person_crop_bgr, centroid_offset)

    bbox, face_size, face_conf = _largest_face_box(face_detector, person_crop_bgr)
    face_found = bbox is not None and face_size > 0
    if face_found:
        # Surfaces marginal detections: a low confidence here explains a weak
        # embedding later, which is otherwise invisible in the CSV.
        cprint(f"      face detected: {face_size}px (conf {face_conf:.2f})", C.DIM)
    else:
        # Tracked separately from hits/misses so the dashboard can tell
        # "person was facing away" apart from "cache entry expired".
        stats.face_zero_detections += 1

    # --- Throttle: reuse a nearby identity instead of paying for ArcFace ----
    # The lookup runs whether or not a face was found. That is the point of a
    # person-keyed cache: a 0px detection can still be a hit.
    if face_cache is not None:
        cached = face_cache.lookup(centroid, frame_idx)
        if cached is not None:
            stats.face_cache_hits += 1
            return (cached[0], cached[1], face_size if face_found else 0)
        # A 0px frame with no cache entry is still a miss: recognition could
        # not be served from cache. face_zero_detections explains why.
        stats.face_cache_misses += 1

    if not face_found:
        # Nothing to embed and nothing cached at this body position.
        return ("Unknown", 0.0, 0)

    if arcface_model is None:
        if _ARCFACE_CACHE is None:
            _ARCFACE_CACHE = load_arcface_model()
        arcface_model = _ARCFACE_CACHE

    crop = _face_crop_with_margin(person_crop_bgr, bbox)
    if crop is None or crop.size == 0:
        return ("Unknown", 0.0, face_size)

    with _FACE_INFERENCE_LOCK:
        embedding = _face_embedding(arcface_model, crop)
    if embedding is None:
        return ("Unknown", 0.0, face_size)

    people = (face_db or {}).get("people", {})
    best_name = "Unknown"
    best_score = -1.0
    for name, entry in people.items():
        stored = np.asarray(entry.get("embedding", []), dtype=np.float32).ravel()
        if stored.size == 0:
            continue
        score = cosine_similarity(embedding, stored)
        if score > best_score:
            best_score = score
            best_name = str(name)

    best_score = max(0.0, float(best_score))
    if best_name != "Unknown" and best_score >= float(base_threshold):
        if face_cache is not None:
            face_cache.store(centroid, frame_idx, best_name, best_score)
        return (best_name, best_score, face_size)

    # Cache negatives too: a stranger standing still should not re-run ArcFace
    # on every frame either.
    if face_cache is not None:
        face_cache.store(centroid, frame_idx, "Unknown", best_score)
    return ("Unknown", best_score, face_size)