"""
InsightFace embeddings with a disk cache, cosine-distance verification and resumable
CSV results. Shared by distance.py and self_distance.py.
"""
import csv
import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from common.const import column

MODEL = "buffalo_l"
DETECTOR = "scrfd"

logger = logging.getLogger(__name__)

_face_app = None


def _get_face_app():
    global _face_app
    if _face_app is None:
        from insightface.app import FaceAnalysis

        _face_app = FaceAnalysis(
            name=MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(320, 320))
    return _face_app


def compute_embeddings(path: str) -> np.ndarray:
    """Normalized embeddings (n_faces x 512) of an image, largest face first."""
    import cv2

    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    faces = _get_face_app().get(img)
    if not faces:
        raise ValueError(f"Face could not be detected in {path}")
    # Sort by bounding box area (descending) to avoid small false positives
    faces.sort(
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True
    )
    return np.array([f.normed_embedding for f in faces])


def cosine_distance(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(1.0 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))


class EmbeddingStore:
    """
    Embeddings looked up in memory, then on disk (fixed images only), then computed.

    Fixed images (morphs and originals) never change between runs, so they are cached
    in `cache_dir`. Demorphed images are only kept in memory.
    """

    def __init__(self, cache_dir, fixed_dirs=(), compute=None):
        self.cache_dir = Path(cache_dir)
        # Trailing separator: "/data/morphs_out" must not match "/data/morphs"
        self.fixed_dirs = tuple(os.path.join(os.path.abspath(d), "") for d in fixed_dirs)
        self._compute = compute or (lambda path: compute_embeddings(path))
        self._memory: dict[str, np.ndarray] = {}
        self.hits = self.disk_hits = self.misses = 0

    def is_fixed(self, path: str) -> bool:
        return bool(self.fixed_dirs) and os.path.abspath(path).startswith(self.fixed_dirs)

    def cache_file(self, path: str) -> Path:
        key = f"{os.path.abspath(path)}|{MODEL}|{DETECTOR}"
        h = hashlib.sha1(key.encode()).hexdigest()[:12]
        return self.cache_dir / f"{Path(path).stem}_{h}.npy"

    def get(self, path: str) -> np.ndarray:
        if path in self._memory:
            self.hits += 1
            return self._memory[path]

        emb = None
        if self.is_fixed(path):
            f = self.cache_file(path)
            if f.is_file():
                try:
                    emb = np.load(f)
                    self.disk_hits += 1
                except Exception:  # corrupted file: recompute
                    emb = None
            if emb is None:
                emb = self._compute(path)
                self.misses += 1
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
                np.save(tmp, emb)
                os.replace(tmp, f)  # atomic write
        else:
            emb = self._compute(path)
            self.misses += 1

        self._memory[path] = emb
        return emb

    def info(self) -> str:
        return f"memory hits={self.hits}, disk hits={self.disk_hits}, computed={self.misses}"


def compare(store: EmbeddingStore, couples: dict, threshold: float):
    """
    Cosine distance of every (label -> (img1, img2)) couple.
    Returns (results, errors): results[label] = {"distance", "verified"}.
    """
    results, errors = {}, []
    for label, (p1, p2) in couples.items():
        try:
            d = cosine_distance(store.get(p1)[0], store.get(p2)[0])
            results[label] = {"distance": d, "verified": d <= threshold}
        except ValueError as e:
            msg = f"{e} calculating {label} with img1={p1} and img2={p2}"
            print(msg)
            logger.error(msg)
            errors.append(msg)
    return results, errors


class ResultsCsv:
    """Append-only CSV of results; rows already written are skipped on the next run."""

    def __init__(self, path, fields, key_fields):
        self.path = Path(path)
        self.fields = list(fields)
        self.key_fields = tuple(key_fields)

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()

    def key(self, row: dict) -> tuple:
        return tuple(str(row.get(k, "")) for k in self.key_fields)

    def done(self) -> set:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return set()
        with open(self.path, newline="", encoding="utf-8") as f:
            return {
                self.key(row)
                for row in csv.DictReader(f)
                if all(row.get(k) not in (None, "") for k in self.key_fields)
            }

    def append(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


def stats_columns(labels, stats: dict) -> dict:
    """<label>_distance / <label>_verified columns for one CSV row."""
    row = {}
    for lab in labels:
        r = stats.get(lab)
        row[column(lab, "distance")] = r["distance"] if r else ""
        row[column(lab, "verified")] = r["verified"] if r else ""
    return row
