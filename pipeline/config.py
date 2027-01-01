"""Configuration centralis?e, sauvegard?e avec chaque run."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from schemas import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]


class PipelineConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # D?tection
    detector_model: str = "models/comictextdetector.pt.onnx"
    detector_input_size: int = Field(1024, gt=0)
    keep_undetected_mask: bool = True  # comportement actuel, revu ? l'?tape 3
    crop_pad: int = Field(4, ge=0)
    min_region_size: int = Field(12, ge=1)
    reading_band_ratio: float = Field(0.22, gt=0, le=1)

    # Traduction
    llm_model: str = "qwen2.5:14b"
    llm_temperature: float = Field(0.1, ge=0, le=2)
    llm_max_retries: int = Field(3, ge=0)

    def resolve(self, relative: str) -> Path:
        """Chemin absolu, ind?pendant du dossier courant."""
        return ROOT / relative

    def save(self, run_dir: Path) -> Path:
        path = run_dir / "config.json"
        atomic_write_text(path, self.model_dump_json(indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))
