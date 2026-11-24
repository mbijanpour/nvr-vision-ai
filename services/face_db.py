"""
Known-faces database builder.

The database is a pickle containing one averaged ArcFace embedding per person:

    {
      "version": 1,
      "created_at": "...",
      "model": "buffalo_l",
      "people": {
        "Alice": {
          "embedding": np.ndarray(512,),
          "samples": 4,
          "source_dir": "targets/Alice",
          "hair_signature": {...} | None,
        }
      }
    }

YOLOv8-Face detects faces; InsightFace ArcFace only produces embeddings.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from config.settings import FACE_DB_PATH, FACE_YOLO_CONF_THRESHOLD
from src.face import (
    _face_crop_with_margin,
    _face_embedding,
    _largest_face_box,
    load_arcface_model,
    load_face_detector,
)
from src.hair import build_hair_signature

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_DB_VERSION = 1


def _person_dirs(targets_dir: Path) -> list[Path]:
    if not targets_dir.exists() or not targets_dir.is_dir():
        return []
    return sorted(
        [p for p in targets_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name.lower(),
    )


def _person_images(person_dir: Path) -> list[Path]:
    images = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
        images.extend(person_dir.rglob(pattern))
    return sorted({p.resolve() for p in images if p.is_file()}, key=lambda p: str(p).lower())


def _embed_image(path: Path, face_detector, arcface_model) -> np.ndarray | None:
    try:
        image = Image.open(path).convert("RGB")
    except Exception as exc:
        print(f"[WARN] Could not open reference image {path.name}: {exc}")
        return None
    bgr = np.array(image)[:, :, ::-1]
    try:
        bbox, face_size, _ = _largest_face_box(face_detector, bgr)
        if bbox is None or face_size <= 0:
            return None
        crop = _face_crop_with_margin(bgr, bbox)
        if crop is None or crop.size == 0:
            return None
        embedding = _face_embedding(arcface_model, crop)
    except Exception as exc:
        # A missing face is reported above via bbox/embedding, so anything
        # reaching here is a real bug (shape mismatch, model failure). Log it
        # instead of silently reporting "no face detected".
        print(f"[WARN] Face embedding failed for {path.name}: {exc}")
        return None
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


def build_face_database(targets_dir=FACE_DB_PATH.parent.parent / "targets",
                        output_path=FACE_DB_PATH,
                        face_detector=None,
                        arcface_model=None) -> dict:
    """
    Scan targets/<person>/ images and write an averaged face database.

    Missing face weights raise RuntimeError from load_face_detector(); a person
    with no usable face is skipped rather than failing the whole rebuild.
    """
    targets_dir = Path(targets_dir)
    output_path = Path(output_path)
    if not targets_dir.exists() or not targets_dir.is_dir():
        raise RuntimeError(f"Targets directory not found: {targets_dir}")

    face_detector = face_detector or load_face_detector()
    arcface_model = arcface_model or load_arcface_model()

    people: dict[str, dict] = {}
    skipped_people: list[str] = []

    for person_dir in _person_dirs(targets_dir):
        image_paths = _person_images(person_dir)
        embeddings: list[np.ndarray] = []
        for path in image_paths:
            embedding = _embed_image(path, face_detector, arcface_model)
            if embedding is not None:
                embeddings.append(embedding)

        if not embeddings:
            skipped_people.append(person_dir.name)
            continue

        average = np.mean(np.stack(embeddings), axis=0)
        norm = np.linalg.norm(average)
        if norm > 0:
            average = average / norm

        hair_signature = None
        try:
            hair_signature = build_hair_signature(image_paths, verbose=False)
        except Exception:
            hair_signature = None

        people[person_dir.name] = {
            "embedding": average.astype(np.float32),
            "samples": len(embeddings),
            "source_dir": str(person_dir),
            "hair_signature": hair_signature,
        }

    payload = {
        "version": _DB_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": "buffalo_l",
        "people": people,
        "skipped": skipped_people,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("wb") as handle:
        pickle.dump(payload, handle)
    temp_path.replace(output_path)
    return payload


def load_face_database(db_path=FACE_DB_PATH) -> dict:
    """Load and minimally validate the database; missing file -> empty DB."""
    path = Path(db_path)
    empty = {
        "version": _DB_VERSION,
        "created_at": None,
        "model": "buffalo_l",
        "people": {},
        "skipped": [],
    }
    if not path.exists():
        return empty
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as exc:
        raise RuntimeError(f"Could not load face database {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Face database {path} has an invalid format.")
    people = payload.get("people")
    if not isinstance(people, dict):
        payload["people"] = {}
    payload.setdefault("version", _DB_VERSION)
    payload.setdefault("model", "buffalo_l")
    payload.setdefault("skipped", [])
    return payload


def database_hair_signatures(face_db: dict) -> dict:
    """Return {person_name: hair_signature} for entries that have one."""
    result = {}
    for name, entry in (face_db or {}).get("people", {}).items():
        signature = entry.get("hair_signature")
        if signature:
            result[str(name)] = signature
    return result


__all__ = [
    "build_face_database",
    "load_face_database",
    "database_hair_signatures",
]
