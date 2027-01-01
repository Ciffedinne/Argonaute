"""Configuration centralisée, sauvegardée avec chaque run."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from schemas import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]


class PipelineConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # Détection
    detector_model: str = "models/comictextdetector.pt.onnx"
    detector_input_size: int = Field(1024, gt=0)
    keep_undetected_mask: bool = True  # sert à signaler ; n'efface rien hors support
    crop_pad: int = Field(4, ge=0)
    min_region_size: int = Field(12, ge=1)
    reading_band_ratio: float = Field(0.22, gt=0, le=1)

    # Masque
    mask_threshold: int = Field(40, ge=0, le=254)
    support_dilate_ratio: float = Field(0.15, ge=0, le=1)  # de la hauteur de ligne
    mask_dilate_px: int = Field(3, ge=0)
    review_min_area: int = Field(50, ge=1)

    # Inpainting
    lama_model: str = "models/lama_fp32.onnx"
    inpaint_context: int = Field(96, ge=16, le=200)
    inpaint_feather: int = Field(2, ge=0, le=8)
    group_px: int = Field(9, ge=1)
    flat_tolerance: int = Field(12, ge=0, le=255)
    flat_ratio: float = Field(0.97, gt=0, le=1)

    # Composition
    output_min_width: int = Field(1200, ge=0)  # agrandit les petites pages ; 0 = jamais

    # Traduction
    llm_model: str = "qwen2.5:14b"
    llm_temperature: float = Field(0.1, ge=0, le=2)
    llm_max_retries: int = Field(3, ge=0)
    llm_seed: int = 42
    llm_num_ctx: int = Field(4096, ge=512)
    llm_timeout: int = Field(120, gt=0)
    llm_context_lines: int = Field(3, ge=0)  # répliques précédentes fournies ; 0 = aucun contexte

    def resolve(self, relative: str) -> Path:
        """Chemin absolu, indépendant du dossier courant."""
        return ROOT / relative

    def save(self, run_dir: Path) -> Path:
        path = run_dir / "config.json"
        atomic_write_text(path, self.model_dump_json(indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))
