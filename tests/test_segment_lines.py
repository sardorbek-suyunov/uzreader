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
