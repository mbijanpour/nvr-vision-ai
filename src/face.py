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

All models run on CPU (CPUExecutionProvider). Qwen occupies the GPU,
so face recognition does not compete for VRAM.
================================================================================
"""

import threading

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
    SCALE_THRESHOLD_FULL_PX,
    SCALE_THRESHOLD_RELIEF,
)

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
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_thresh=face_thresh, det_size=det_size)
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

def load_face_detector(model_path=None):
    """Load the YOLOv8-Face detector. Missing local weights are a hard error."""
    resolved = Path(model_path) if model_path else FACE_YOLO_MODEL_PATH
    if resolved is None or not Path(resolved).exists():
        raise RuntimeError(
            f"YOLOv8-Face weights not found: {FACE_YOLO_MODEL_PATH or FACE_YOLO_MODEL_NAME}. "
            "Place yolov8n-face.pt in the project models/ directory."
        )
    from ultralytics import YOLO
    return YOLO(str(resolved))


def load_arcface_model(det_size=(320, 320)):
    """Load InsightFace and return only the ArcFace recognition module."""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=det_size)
    return app.models["recognition"]


def _face_embedding(arcface_model, face_crop_bgr):
    """Embed a bbox-cropped face using ArcFace only (no second face detector)."""
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return None
    aligned = cv2.resize(face_crop_bgr, (FACE_EMBEDDING_SIZE, FACE_EMBEDDING_SIZE))
    if hasattr(arcface_model, "get_feat"):
        embedding = arcface_model.get_feat(aligned)
    elif hasattr(arcface_model, "get"):
        embedding = arcface_model.get(aligned)
    else:
        raise RuntimeError("The ArcFace model does not expose get_feat().")
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


def _largest_face_box(face_detector, person_crop_bgr):
    """Return (largest bbox, short-edge px) from a YOLO-Face inference pass."""
    with _FACE_INFERENCE_LOCK:
        results = face_detector(
            person_crop_bgr,
            conf=FACE_YOLO_CONF_THRESHOLD,
            verbose=False,
        )[0]
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None, 0
    xyxy = boxes.xyxy.cpu().numpy()
    best = None
    best_area = -1.0
    for box in xyxy:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area > best_area:
            best_area = area
            best = (x1, y1, x2, y2)
    if best is None:
        return None, 0
    return best, int(min(best[2] - best[0], best[3] - best[1]))


def match_known_face(person_crop_bgr, face_db,
                     face_detector=None, arcface_model=None,
                     base_threshold=KNOWN_FACE_THRESHOLD):
    """
    Match a person crop against every known person in the face database.

    Returns:
        (name, best_score, face_size_px)
        name is "Unknown" when no face is detected or the best score is below
        the threshold.
    """
    global _FACE_DETECTOR_CACHE, _ARCFACE_CACHE

    if person_crop_bgr is None or person_crop_bgr.size == 0:
        return ("Unknown", 0.0, 0)

    if face_detector is None:
        if _FACE_DETECTOR_CACHE is None:
            _FACE_DETECTOR_CACHE = load_face_detector()
        face_detector = _FACE_DETECTOR_CACHE
    if arcface_model is None:
        if _ARCFACE_CACHE is None:
            _ARCFACE_CACHE = load_arcface_model()
        arcface_model = _ARCFACE_CACHE

    bbox, face_size = _largest_face_box(face_detector, person_crop_bgr)
    if bbox is None or face_size <= 0:
        return ("Unknown", 0.0, 0)

    h, w = person_crop_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    crop = person_crop_bgr[y1:y2, x1:x2]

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
        return (best_name, best_score, face_size)
    return ("Unknown", best_score, face_size)