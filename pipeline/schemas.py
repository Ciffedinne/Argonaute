"""Modèle de données Page / Region, provenance et écriture atomique."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
RUN_ID_PATTERN = r"^\d{8}T\d{6}Z-[0-9a-f]{6}$"

Point = tuple[int, int]
Box = tuple[int, int, int, int]
Lang = Literal["ja", "ko", "en", "zh"]


class IntegrityError(ValueError):
    """Provenance ou identifiants incohérents : le run doit s'arrêter."""


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", validate_assignment=True, allow_inf_nan=False
    )


def region_id(source_sha256: str, bbox: Box, polygons: list[list[Point]]) -> str:
    """Identifiant dérivé de l'image source et de la géométrie détectée."""
    payload = json.dumps([source_sha256, bbox, polygons], separators=(",", ":"))
    return "r" + hashlib.sha256(payload.encode("ascii")).hexdigest()[:12]


class Region(StrictModel):
    id: str = Field(pattern=r"^r[0-9a-f]{12}$")
    order: int = Field(ge=0)
    text_bbox: Box
    line_polygons: list[list[Point]]
    bubble_polygon: list[Point] | None = None
    kind: Literal["unknown", "bubble", "free_text", "sfx"] = "unknown"
    vertical: bool = False
    font_size: float = -1.0
    ocr: str = ""
    ocr_score: float | None = Field(default=None, ge=0, le=1)
    fr: str = ""
    status: Literal["ok", "skipped", "needs_review"] = "ok"
    review: list[str] = Field(default_factory=list)  # alertes, ex. "texte_hors_support"


class Page(StrictModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    page_name: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    lang: Lang
    size: tuple[int, int]  # (largeur, hauteur)
    regions: list[Region]
    review_zones: list[Box] = Field(default_factory=list)  # détecté hors de tout support

    @model_validator(mode="after")
    def _check_regions(self) -> "Page":
        width, height = self.size
        if width <= 0 or height <= 0:
            raise ValueError("taille de page invalide")
        ids = [r.id for r in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("identifiants de région en double")
        if sorted(r.order for r in self.regions) != list(range(len(ids))):
            raise ValueError("order doit couvrir 0..n-1 sans trou ni doublon")
        for r in self.regions:
            x1, y1, x2, y2 = r.text_bbox
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"{r.id} : bbox hors page {r.text_bbox}")
            for poly in r.line_polygons:
                if len(poly) < 3 or any(not (0 <= x <= width and 0 <= y <= height) for x, y in poly):
                    raise ValueError(f"{r.id} : polygone invalide")
            if r.id != region_id(self.source_sha256, r.text_bbox, r.line_polygons):
                raise ValueError(f"{r.id} : région étrangère à cette image ou géométrie modifiée")
        return self

    def ordered(self) -> list[Region]:
        return sorted(self.regions, key=lambda r: r.order)

    def translatable_ids(self) -> set[str]:
        return {r.id for r in self.regions if r.status != "skipped" and r.ocr.strip()}


def check_ids(expected: set[str], received: Iterable[str]) -> None:
    got = list(received)
    duplicates = sorted({i for i in got if got.count(i) > 1})
    missing = sorted(expected - set(got))
    unknown = sorted(set(got) - expected)
    if duplicates or missing or unknown:
        raise IntegrityError(f"manquants={missing} inconnus={unknown} doublons={duplicates}")


def apply_translations(page: Page, items: list[tuple[str, str]]) -> None:
    """Applique [(id, fr)] seulement si l'ensemble des IDs est exact."""
    check_ids(page.translatable_ids(), [i for i, _ in items])
    by_id = {r.id: r for r in page.regions}
    for rid, fr in items:
        by_id[rid].fr = fr.strip()
        if not fr.strip():
            by_id[rid].status = "needs_review"


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows : antivirus ou visionneuse
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))  # sans BOM


def save_page(page: Page, path: str | Path) -> None:
    text = page.model_dump_json(indent=2) + "\n"
    Page.model_validate_json(text)  # revalide les modifications faites sur les régions
    atomic_write_text(path, text)


def load_page(path: str | Path, *, run_id: str, source_path: str | Path) -> Page:
    page = Page.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))
    if page.run_id != run_id:
        raise IntegrityError(f"run_id inattendu : {page.run_id} au lieu de {run_id}")
    if page.source_sha256 != sha256_file(source_path):
        raise IntegrityError(f"l'image source ne correspond pas à {path}")
    return page
