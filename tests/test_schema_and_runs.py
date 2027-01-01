import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

import schemas as s
from config import PipelineConfig

RUN = "20270101T120000Z-abc123"


def make_page(source: Path) -> s.Page:
    digest = s.sha256_file(source)
    bbox = (10, 10, 60, 40)
    poly = [[(10, 10), (60, 10), (60, 40), (10, 40)]]
    region = s.Region(id=s.region_id(digest, bbox, poly), order=0,
                      text_bbox=bbox, line_polygons=poly, ocr="Hello")
    return s.Page(run_id=RUN, page_name=source.stem, source_sha256=digest,
                  lang="en", size=(200, 100), regions=[region])


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "planche é.png"
    path.write_bytes(cv2.imencode(".png", np.full((100, 200, 3), 255, np.uint8))[1].tobytes())
    return path


def test_roundtrip_utf8_without_bom(tmp_path, source):
    page, target = make_page(source), tmp_path / "page.json"
    page.regions[0].fr = "Ça alors !"
    s.save_page(page, target)
    assert not target.read_bytes().startswith(b"\xef\xbb\xbf")
    assert s.load_page(target, run_id=RUN, source_path=source) == page


def test_strict_types_and_unknown_fields(source):
    region = make_page(source).regions[0].model_dump()
    for bad in ({"order": "0"}, {"order": np.int32(0)}, {"surprise": 1}):
        with pytest.raises(ValidationError):
            s.Region(**{**region, **bad})


def test_rejects_other_run_and_changed_source(tmp_path, source):
    target = tmp_path / "page.json"
    s.save_page(make_page(source), target)
    with pytest.raises(s.IntegrityError):
        s.load_page(target, run_id="20270101T120000Z-ffffff", source_path=source)
    source.write_bytes(source.read_bytes() + b"x")
    with pytest.raises(s.IntegrityError):
        s.load_page(target, run_id=RUN, source_path=source)


def test_rejects_foreign_region(tmp_path, source):
    page = make_page(source)
    page.regions[0].text_bbox = (11, 10, 60, 40)
    with pytest.raises(ValidationError):
        s.save_page(page, tmp_path / "page.json")
    assert not (tmp_path / "page.json").exists()


@pytest.mark.parametrize("ids", [[], ["rintrus"], ["OK", "rintrus"], ["OK", "OK"]])
def test_translation_ids_must_match(source, ids):
    page = make_page(source)
    items = [(page.regions[0].id if i == "OK" else i, "Salut") for i in ids]
    with pytest.raises(s.IntegrityError):
        s.apply_translations(page, items)
    assert page.regions[0].fr == ""


def test_atomic_write_keeps_previous_file(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    s.atomic_write_text(target, "ancien")

    def boom(*_):
        raise OSError("disque")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        s.atomic_write_text(target, "nouveau")
    assert target.read_text(encoding="utf-8") == "ancien"
    assert list(tmp_path.iterdir()) == [target]


def test_config_roundtrip(tmp_path):
    config = PipelineConfig(crop_pad=7)
    assert PipelineConfig.load(config.save(tmp_path)) == config


class Blk:
    vertical = False
    font_size = np.float32(18)

    def __init__(self, x):
        self.xyxy = np.array([x, 10, x + 40, 40], np.int32)
        self.lines = [np.array([[x, 10], [x + 40, 10], [x + 40, 40], [x, 40]], np.int32)]  # comme en amont


def fake_detector(img, **_):
    # Comme un vrai détecteur : le masque suit l'encre présente dans l'image
    mask = np.where(img[..., 0] < 128, 255, 0).astype(np.uint8)
    return mask, mask, [Blk(20), Blk(120)]


def test_run_keeps_ids_from_detection_to_export(tmp_path, source, monkeypatch):
    import json
    import detector
    ocr = pytest.importorskip("ocr")
    import main

    monkeypatch.setattr(detector, "_get_detector", lambda config: fake_detector)
    monkeypatch.setattr(main, "extract_text", lambda path, source_lang: Path(path).stem)
    monkeypatch.setattr(main, "translate_single", lambda text, **_: f"FR {text}")

    page_img = np.full((100, 200, 3), 255, np.uint8)
    page_img[20:30, 30:50] = page_img[20:30, 130:150] = 0
    source.write_bytes(cv2.imencode(".png", page_img)[1].tobytes())

    run_dir = main.run([source], "ja", PipelineConfig(), runs_root=tmp_path / "runs")
    page_dir = run_dir / source.stem
    page = s.load_page(page_dir / "page.json", run_id=run_dir.name, source_path=source)
    assert [r.text_bbox[0] for r in page.ordered()] == [120, 20]  # droite -> gauche
    assert all(r.ocr == r.id and r.fr == f"FR {r.id}" for r in page.regions)
    ordered = page.ordered()
    expected = [r.id for r in sorted(page.regions, key=lambda r: (-r.text_bbox[1], -r.text_bbox[0]))]
    assert [r.id for r in ordered] == expected
    assert all(r.status == "ok" and r.fr == f"FR {r.id}" for r in ordered)
    assert (run_dir / "config.json").exists()
    assert (cv2.imdecode(np.fromfile(page_dir / "cleaned.png", np.uint8), 1) == 255).all()
    assert all(r.review == [] for r in page.regions)


def test_reading_order_depends_on_language_and_layout():
    import detector

    columns = [type("B", (), {"vertical": True})()] * 2
    rows = [type("B", (), {"vertical": False})()] * 2
    assert detector.right_to_left("ja", rows) and detector.right_to_left("zh", columns)
    assert not detector.right_to_left("zh", rows) and not detector.right_to_left("ko", columns)
    # webtoon très haut : la bulle du dessus passe avant, même située à droite
    top, low = (500, 100, 600, 200), (100, 900, 200, 1000)
    keys = [detector._reading_key(b, (800, 12000), False, 0.22) for b in (top, low)]
    assert keys[0] < keys[1]
