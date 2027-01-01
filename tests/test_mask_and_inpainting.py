import inspect
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import inpainter
import translator
from config import PipelineConfig
from mask_utils import build_mask, find_residue
from schemas import Region

CFG = PipelineConfig()


def region(x1, y1, x2, y2, rid="r000000000000"):
    poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return Region(id=rid, order=0, text_bbox=(x1, y1, x2, y2), line_polygons=[poly])


class FakeLama:
    """Remplit en vert, note la taille des tuiles et l'encre visible hors masque."""

    def __init__(self):
        self.calls, self.visible_ink = [], 0

    def run(self, _, feed):
        image, mask = feed["image"], feed["mask"]
        self.calls.append(image.shape)
        self.visible_ink += int(((image[0].max(axis=0) == 0) & (mask[0, 0] == 0)).sum())
        out = image * 255
        out[0][:, mask[0, 0] > 0] = np.array([0, 255, 0], np.float32)[:, None]
        return [out]


def textured(h, w):
    noise = np.random.default_rng(0).integers(60, 200, (h, w, 1), np.uint8)
    return np.repeat(noise, 3, axis=2)


def test_mask_never_leaves_line_support():
    raw = np.zeros((200, 300), np.uint8)
    raw[60:80, 60:280] = 255  # texte fusionné avec un décor qui file à droite
    result = build_mask(raw, [region(50, 60, 150, 80)], raw.shape, CFG)
    assert result.mask[70, 100] == 255
    assert not result.mask[:, 154:].any()  # marge = 15 % de 20 px = 3 px
    assert result.cut_ids == {"r000000000000"}
    assert result.review_zones and result.review_zones[0][2] == 280


def test_exclude_mask_wins_and_empty_region_is_reported():
    raw = np.zeros((100, 100), np.uint8)
    raw[40:50, 20:60] = 255
    exclude = np.zeros_like(raw)
    exclude[:, :] = 255
    result = build_mask(raw, [region(20, 40, 60, 50)], raw.shape, CFG, exclude)
    assert not result.mask.any() and result.pixels["r000000000000"] == 0


def test_flat_background_uses_median_and_touches_only_the_mask():
    image = np.full((100, 200, 3), 250, np.uint8)
    image[40:50, 40:90] = 0
    mask = np.zeros((100, 200), np.uint8)
    mask[38:52, 38:92] = 255
    out, stats = inpainter.inpaint_image(image, mask, CFG, session=None)
    assert stats == {"flat": 1, "lama": 0}
    assert (out == 250).all()


def test_lama_tiles_are_native_and_never_see_the_text():
    image = textured(700, 1200)
    mask = np.zeros((700, 1200), np.uint8)
    mask[300:340, 100:1000] = 255  # plus large qu'une tuile
    image[mask > 0] = 0
    session = FakeLama()
    out, stats = inpainter.inpaint_image(image, mask, CFG, session=session)
    assert stats["lama"] == 1 and len(session.calls) > 1
    assert set(session.calls) == {(1, 3, 512, 512)}
    assert session.visible_ink == 0
    assert (out[mask > 0] == (0, 255, 0)).all()  # aucun mélange avec l'original
    allowed = np.zeros_like(mask)
    allowed[298:342, 98:1002] = 1
    assert np.array_equal(out[allowed == 0], image[allowed == 0])


def test_small_page_and_protected_pixels():
    image = textured(90, 120)
    mask = np.zeros((90, 120), np.uint8)
    mask[30:50, 30:80] = 255
    image[mask > 0] = 0
    protect = np.zeros_like(mask)
    protect[30:50, 60:80] = 255
    session = FakeLama()
    out, _ = inpainter.inpaint_image(image, mask, CFG, session=session, protect=protect)
    assert np.array_equal(out[protect > 0], image[protect > 0])
    assert (out[40, 40] == (0, 255, 0)).all()


def test_residue_detection():
    left, right = region(10, 10, 60, 30), region(100, 10, 160, 30, "r111111111111")
    detected = np.zeros((60, 200), np.uint8)
    detected[15:25, 110:130] = 255
    assert find_residue(detected, [left, right], CFG) == {"r111111111111"}


def test_translator_accepts_what_main_passes():
    params = inspect.signature(translator.translate_single).parameters
    assert {"source_lang", "model", "temperature", "max_retries"} <= set(params)


def test_sources_have_no_lost_accents():
    lost = re.compile(r"[A-Za-z]\?[a-z]")
    for path in [*ROOT.glob("pipeline/*.py"), *ROOT.glob("tests/*.py")]:
        text = path.read_text(encoding="utf-8-sig")
        assert not lost.search(text), f"accent remplacé par ? dans {path.name}"
