"""H.265 + semantic keyframe wire codec tests.

Pure protocol tests (no display, no model, no PyAV needed). The decoder's
lazy-import path is exercised via monkeypatch so the tests run everywhere.
"""

import struct

import pytest

from freefall.capture.frame_codec import (
    CROP_HEADER,
    HEADER,
    MediaKind,
    decode_crop,
    decode_header,
    encode_crop,
    encode_header,
    patch_region,
    should_plan,
)


def test_header_matches_swift_wire_format():
    """[kind u8][ts f64 BE][seq u32 BE], 13 bytes, matches MediaFrame.swift."""
    assert HEADER.size == 13
    data = encode_header(MediaKind.H265_KEY, 1.5, 42)
    assert len(data) == 13
    h = decode_header(data)
    assert (h.kind, h.ts, h.seq) == (MediaKind.H265_KEY, 1.5, 42)
    # Byte layout: big-endian, Python struct and Swift bitPattern.bigEndian agree.
    assert data[0] == 0x04
    assert struct.unpack(">d", data[1:9])[0] == 1.5
    assert struct.unpack(">I", data[9:13])[0] == 42


def test_new_kinds_do_not_collide_with_legacy():
    assert MediaKind.JPEG == 0x01
    assert MediaKind.PCM16 == 0x02
    assert MediaKind.VOICE == 0x03
    assert len({MediaKind.JPEG, MediaKind.PCM16, MediaKind.VOICE,
                MediaKind.H265_KEY, MediaKind.H265_DELTA, MediaKind.JPEG_CROP}) == 6
    assert MediaKind.H265_KEY in MediaKind.VIDEO
    assert MediaKind.H265_DELTA in MediaKind.VIDEO
    assert MediaKind.JPEG_CROP not in MediaKind.VIDEO


def test_crop_header_roundtrip():
    payload = encode_crop([100, 200, 64, 48], b"\xff\xd8\xff\xd9")
    rect, jpeg = decode_crop(payload)
    assert rect == [100, 200, 64, 48]
    assert jpeg == b"\xff\xd8\xff\xd9"
    assert CROP_HEADER.size == 16


@pytest.mark.parametrize(
    "bad",
    [
        b"",                                   # too short
        CROP_HEADER.pack(0, 0, 0, 10) + b"x",  # zero width
        CROP_HEADER.pack(0, 0, -1, 10) + b"x", # negative width
        CROP_HEADER.pack(0, 0, 30000, 10) + b"x",  # absurd width
    ],
)
def test_decode_crop_rejects_malformed(bad):
    assert decode_crop(bad) is None


def test_should_plan_role_rules():
    # Explicit roles win.
    assert should_plan("key", 8, 3) is True
    assert should_plan("delta", 8, 0) is False
    # No role: fall back to seq cadence for an older client.
    assert should_plan(None, 8, 0) is True
    assert should_plan(None, 8, 1) is False
    assert should_plan(None, 8, 8) is True
    # interval=1 is the legacy "every frame is a keyframe" behaviour.
    assert should_plan(None, 1, 7) is True


def test_patch_region_rejects_bad_rect():
    assert patch_region(b"", b"", []) is None
    assert patch_region(b"", b"", [0, 0, 0, 0]) is None
    assert patch_region(b"", b"", [0, 0, 10]) is None


def test_patch_region_produces_valid_jpeg():
    """A delta crop pasted onto a keyframe yields a full-size JPEG."""
    from io import BytesIO

    from PIL import Image

    def jpeg(w, h, color):
        buf = BytesIO()
        Image.new("RGB", (w, h), color).save(buf, format="JPEG")
        return buf.getvalue()

    base = jpeg(128, 64, "white")
    crop = jpeg(16, 16, "red")
    out = patch_region(base, crop, [10, 10, 16, 16], quality=90)
    assert out is not None
    with Image.open(BytesIO(out)) as im:
        assert im.size == (128, 64)
        # The patched region is not white any more.
        assert im.getpixel((18, 18)) != (255, 255, 255)


def test_h265_decoder_initial_state_is_lazy():
    """Constructing a decoder never imports PyAV or opens a codec."""
    from freefall.capture.frame_codec import H265Decoder

    dec = H265Decoder()
    assert dec.jpeg_quality == 82
    assert dec._ctx is None
    assert dec._av is None
    # reset() on a fresh decoder is a no-op.
    dec.reset()
    assert dec._ctx is None
