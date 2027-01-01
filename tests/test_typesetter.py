"""Bulles synthétiques : aucune image ni coordonnée propre à une page."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from config import PipelineConfig
from detector import min_side
from layout import fit_area, usable_area
from mask_utils import leftover_ink
from schemas import Page, Region, load_page, region_id, sha256_file
from typesetter import (NOT_ERASED, OVERFLOW, find_font, french_spaces, render_page,
                        typeset_page)

SHA = "0" * 64
RUN = "20270101T000000Z-abcdef"


def region(box, order=0, fr="Bonjour à tous !", sha=SHA):
    x1, y1, x2, y2 = box
    poly = [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
    return Region(id=region_id(sha, box, poly), order=order, text_bbox=box,
                  line_polygons=poly, fr=fr, ocr="x")


def bubble(axes=(110, 150)):
    img = np.full((500, 400, 3), 90, np.uint8)
    cv2.ellipse(img, (200, 250), axes, 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (200, 250), axes, 0, 0, 360, (0, 0, 0), 3)
    return img


def page(*regions, sha=SHA):
    return Page(run_id=RUN, page_name="p", source_sha256=sha, lang="zh",
                size=(400, 500), regions=list(regions))


def render(p, img, erase=None):
    if erase is None:
        erase = np.zeros(img.shape[:2], np.uint8)
        for r in p.regions:
            x1, y1, x2, y2 = r.text_bbox
            erase[y1:y2, x1:x2] = 255
    return render_page(p, img, img, erase, PipelineConfig(output_min_width=0))


def test_narrow_column_uses_bubble_width_and_stays_inside():
    img = bubble()
    r = region((188, 170, 212, 330), fr="Je compte vraiment sur vous maintenant !")
    result, boxes, refused = render(page(r), img)
    assert not refused
    assert boxes[r.id][2] - boxes[r.id][0] > 24
    inside = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(inside, (200, 250), (108, 148), 0, 0, 360, 255, -1)
    changed = (result != img).any(axis=2)
    assert changed.any() and not changed[inside == 0].any()


def test_two_regions_in_one_bubble_do_not_overlap():
    left = region((140, 200, 165, 300), 0)
    right = region((235, 200, 260, 300), 1)
    _, boxes, refused = render(page(left, right), bubble((130, 150)))
    assert not refused
    a, b = boxes[left.id], boxes[right.id]
    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_review_zone_is_excluded():
    img = bubble()
    support = np.zeros(img.shape[:2], bool)
    support[200:300, 185:215] = True
    area = usable_area(img, support, np.zeros_like(support), [(90, 100, 310, 190)])
    assert area.any() and not area[100:190, 90:310].any()


def test_open_background_stays_local():
    img = np.full((500, 400, 3), 255, np.uint8)
    support = np.zeros(img.shape[:2], bool)
    support[200:300, 185:215] = True
    xs = np.nonzero(usable_area(img, support, np.zeros_like(support), []))[1]
    assert xs.max() - xs.min() < 120


def test_long_word_is_hyphenated():
    pytest.importorskip("pyphen")
    area = np.zeros((300, 120), bool)
    area[10:290, 25:95] = True
    layout = fit_area("extraordinairement", area, find_font(""), 16, 20, 0.0)
    assert layout and len(layout.lines) > 1


def test_overflow_restores_source():
    img = bubble((20, 20))
    r = region((190, 240, 210, 260), fr="anticonstitutionnellement " * 20)
    source = img.copy()
    source[245:255, 195:205] = 0
    erase = np.zeros(img.shape[:2], np.uint8)
    erase[245:255, 195:205] = 255
    result, _, refused = render_page(page(r), source, img, erase, PipelineConfig(output_min_width=0))
    assert refused == {r.id: OVERFLOW}
    assert np.array_equal(result, source)


def test_not_erased_is_left_untouched():
    img = bubble()
    r = region((180, 200, 220, 300))
    result, _, refused = render(page(r), img, np.zeros(img.shape[:2], np.uint8))
    assert refused == {r.id: NOT_ERASED}
    assert np.array_equal(result, img)


def test_page_json_ids_and_text_survive_typesetting(tmp_path):
    img = bubble()
    source = tmp_path / "p.png"
    cv2.imwrite(str(source), img)
    sha = sha256_file(source)
    r = region((180, 200, 220, 300), sha=sha)
    page_dir = tmp_path / RUN / "p"
    page_dir.mkdir(parents=True)
    (page_dir / "page.json").write_text(page(r, sha=sha).model_dump_json(), encoding="utf-8")
    cv2.imwrite(str(page_dir / "cleaned.png"), img)
    cv2.imwrite(str(page_dir / "erase_mask.png"), np.full(img.shape[:2], 255, np.uint8))
    typeset_page(source, page_dir, PipelineConfig())
    saved = load_page(page_dir / "page.json", run_id=RUN, source_path=source)
    assert [(x.id, x.text_bbox, x.fr) for x in saved.regions] == [(r.id, r.text_bbox, r.fr)]
    assert not (page_dir / "page.json").read_bytes().startswith(b"\xef\xbb\xbf")


def test_short_word_with_punctuation_is_never_hyphenated():
    area = np.zeros((200, 120), bool)
    area[10:190, 30:90] = True
    layout = fit_area("Merci\u00a0!", area, find_font(""), 8, 40, 0.0)
    assert [line[0] for line in layout.lines] == ["Merci\u00a0!"]


def test_free_text_over_art_falls_back_to_original_footprint():
    img = np.full((500, 400, 3), 255, np.uint8)
    for x in range(0, 400, 14):  # traits du dessin derrière le texte
        cv2.line(img, (x, 0), (x + 40, 499), (150, 150, 150), 2)
    r = region((170, 180, 230, 300), fr="Je ne pense pas que ce soit un niveau ordinaire.")
    _, boxes, refused = render(page(r), img)
    assert not refused
    x1, y1, x2, y2 = boxes[r.id]
    assert x1 >= 140 and x2 <= 260 and y1 >= 170 and y2 <= 310


def test_duplicate_and_merged_regions_are_dropped():
    top = region((170, 190, 230, 230), 0)
    bottom = region((170, 270, 230, 310), 1)
    merged = region((170, 190, 230, 310), 2)
    copy = region((170, 191, 230, 230), 3)
    _, boxes, refused = render(page(top, bottom, merged, copy), bubble())
    assert set(boxes) == {top.id, bottom.id}
    assert refused == {merged.id: "doublon", copy.id: "doublon"}


def test_small_page_is_enlarged_and_boxes_stay_in_page_coordinates():
    img = bubble()
    r = region((180, 200, 220, 300))
    erase = np.full(img.shape[:2], 255, np.uint8)
    result, boxes, refused = render_page(page(r), img, img, erase, PipelineConfig())
    assert not refused and result.shape[:2] == (1500, 1200)
    assert 90 <= boxes[r.id][0] < boxes[r.id][2] <= 310


def test_leftover_ink_takes_stray_marks_but_not_the_bubble_outline():
    img = bubble()
    img[200:300, 195:205] = 0      # colonne détectée
    img[305:309, 198:202] = 0      # point de suspension oublié
    r = region((194, 200, 206, 300))
    ink = leftover_ink(img, [r], img.shape[:2], 0.15)
    assert ink[307, 200]
    assert not ink[250, 90] and not ink[100, 200]


def test_small_text_is_kept_on_small_pages():
    config = PipelineConfig()
    assert min_side(422, config) <= 8      # « GOSH » mesure 9 px de haut sur 422 px de large
    assert min_side(1600, config) == config.min_region_size


def test_lines_share_one_axis_and_ignore_the_bubble_tail():
    area = np.zeros((420, 400), np.uint8)
    cv2.ellipse(area, (200, 180), (110, 120), 0, 0, 360, 1, -1)
    cv2.fillPoly(area, [np.array([[230, 270], [270, 260], [360, 410]])], 1)  # queue
    layout = fit_area("Je ne pense pas que ce soit un niveau ordinaire.", area > 0,
                      find_font(""), 10, 30, 0.0)
    xs = {x for _, x, _ in layout.lines}
    assert len(xs) == 1 and abs(xs.pop() - 200) <= 6
    middle = (layout.lines[0][2] + layout.lines[-1][2]) / 2
    assert abs(middle - 180) <= 25


def test_french_spaces_before_glued_marks():
    assert french_spaces("Quoi?! Non !") == "Quoi\u00a0?! Non\u00a0!"
