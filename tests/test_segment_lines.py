import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from uzreader import preprocess


@pytest.mark.parametrize('scale', [1, 2])
def test_segments_printed_lines(scale):
    page = Image.new('L', (460 * scale, 230 * scale), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=24 * scale)
    for x, y in [(32, 22), (46, 82), (35, 149)]:
        draw.text((x * scale, y * scale), 'A printed Uzbek line', fill=0, font=font)
    draw.point((400 * scale, 210 * scale), fill=0)
    flat = np.asarray(page)
    result = preprocess.segment_lines({'binary': np.where(flat < 128, 0, 255), 'flat': flat})
    assert len(result) == 3
    for line, expected_y in zip(result, [22, 82, 149]):
        crop, (x0, y0, x1, y1) = line['crop'], line['box']
        assert abs(y0 - expected_y * scale) < 12 * scale
        assert 0 < x0 < x1 < flat.shape[1]
        assert crop.dtype == np.uint8 and np.any(crop < 128)
        assert np.array_equal(crop, flat[y0:y1, x0:x1])


def test_blank_page():
    flat = np.full((100, 100), 255, dtype=np.uint8)
    assert preprocess.segment_lines({'binary': flat, 'flat': flat}) == []


def test_splits_touching_lines_at_low_ink_valley():
    page = Image.new('L', (440, 245), 255)
    draw = ImageDraw.Draw(page)
    for y in (23, 81, 111, 180):
        draw.text((35, y), 'A printed Uzbek line', fill=0, font=ImageFont.load_default(size=30))
    draw.rectangle((65, 103, 68, 119), fill=0)
    flat = np.asarray(page)
    lines = preprocess.segment_lines({'binary': flat, 'flat': flat})
    assert len(lines) == 4
    assert lines[1]['box'][3] <= lines[2]['box'][1]


def framed_page(lines: int = 5) -> Image.Image:
    """A certificate-style page: double rules with a dotted ornament between them."""
    page = Image.new('L', (620, 820), 255)
    draw = ImageDraw.Draw(page)
    for inset in (6, 44):
        draw.rectangle((inset, inset, 619 - inset, 819 - inset), outline=0, width=3)
    for x in range(14, 606, 6):                     # ornament dots between the rules
        for y in (18, 26, 34, 786, 794, 802):
            draw.rectangle((x, y, x + 2, y + 2), fill=0)
    for y in range(14, 806, 6):
        for x in (18, 26, 34, 586, 594, 602):
            draw.rectangle((x, y, x + 2, y + 2), fill=0)
    font = ImageFont.load_default(size=26)
    for i in range(lines):
        draw.text((90, 120 + 110 * i), 'A printed Uzbek line', fill=0, font=font)
    return page


def test_frame_around_the_page_is_ignored():
    flat = np.asarray(framed_page())
    lines = preprocess.segment_lines({'binary': flat, 'flat': flat})
    assert len(lines) == 5
    for i, line in enumerate(lines):
        x0, y0, x1, y1 = line['box']
        assert 50 < x0 and x1 < 570                 # boxes hold the text, not the frame
        assert y0 <= 120 + 110 * i + 5 < y1


def test_dense_small_print_is_not_merged():
    # 70 lines of small print on a tall page: smoothing sized by the page height alone
    # (1600 // 300 = 5 rows each way) would fill the gaps between the lines.
    page = Image.new('L', (1100, 1600), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=13)
    for i in range(70):
        draw.text((60, 70 + 20 * i), 'Ozbekiston Respublikasi, Andijon viloyati, 170100 ' * 2,
                  fill=0, font=font)
    flat = np.asarray(page)
    lines = preprocess.segment_lines({'binary': flat, 'flat': flat})
    assert len(lines) == 70


def test_clear_two_columns_are_read_left_first():
    page = Image.new('L', (640, 245), 255)
    draw = ImageDraw.Draw(page)
    for x in (27, 358):
        for y in (22, 85, 149):
            draw.text((x, y), 'Printed Uzbek text', fill=0, font=ImageFont.load_default(size=24))
    flat = np.asarray(page)
    lines = preprocess.segment_lines({'binary': flat, 'flat': flat})
    assert len(lines) == 6
    assert all(line['box'][2] < 320 for line in lines[:3])
    assert all(line['box'][0] > 320 for line in lines[3:])
