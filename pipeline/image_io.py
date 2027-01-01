"""Lecture et écriture d'images compatibles avec les chemins accentués sous Windows."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from schemas import atomic_write_bytes


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise OSError(f"Impossible d'encoder l'image : {path}")
    atomic_write_bytes(path, buf.tobytes())
