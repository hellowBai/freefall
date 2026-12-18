"""H.265 + semantic keyframe wire codec for the screen capture channel.

The client (Swift mac app) sends binary media frames over the WebSocket:

    [1 byte kind][8 bytes float64 ts, big-endian][4 bytes uint32 seq, big-endian][payload]

This module extends the original JPEG-only channel with three new kinds while
keeping every existing kind (jpeg=1, pcm16=2, voice=3) untouched:

    jpegCrop  = 0x06   delta frame: a JPEG of the CHANGED REGION only
    h265Key   = 0x04   semantic keyframe: a full H.265 access unit (Annex-B,
                       with SPS/PPS) covering the whole screen
    h265Delta = 0x05   H.265 P-frame (references the last keyframe)

A "semantic keyframe" is a regular keyframe plus a role marker in the FrameMeta
envelope (`frame_role: key`).  It is the frame that carries the full picture and
the Accessibility element table, so it is the one the model plans on.  Between
keyframes, delta frames only carry the changed rectangle: the brain reuses the
last keyframe's pixels and patches the region, so the model sees a fresh picture
without paying for a full frame every step.

Design constraints:
- Zero dependency at import time: Pillow / PyAV are imported lazily, so the
  module is safe to import in unit tests and on machines without H.265 support.
- Fails closed and visibly: an undecodable H.265 frame is DROPPED (never fed to
  the model as garbage).  The caller may enable a JPEG fallback for keyframes.
- Pure functions where possible (header encode/decode, region patching) so the
  protocol is unit-testable without a display or a model.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MediaKind",
    "HEADER",
    "FrameRole",
    "CROP_HEADER",
    "decode_header",
    "encode_header",
    "encode_crop",
    "decode_crop",
    "H265Decoder",
    "patch_region",
    "should_plan",
]

# Keep in sync with FreefallCore/MediaFrame.swift.
HEADER = struct.Struct(">BdI")

# jpegCrop payload = [4 x int32 BE: x, y, w, h in keyframe pixels][JPEG bytes].
# Self-contained so the delta frame carries its own region: the JSON meta
# envelope arrives separately and may lag the binary frame.
CROP_HEADER = struct.Struct(">iiii")


def encode_crop(rect: list[int] | tuple[int, int, int, int], jpeg: bytes) -> bytes:
    x, y, w, h = rect
    return CROP_HEADER.pack(int(x), int(y), int(w), int(h)) + jpeg


def decode_crop(payload: bytes) -> tuple[list[int], bytes] | None:
    if len(payload) < CROP_HEADER.size + 2:
        return None
    x, y, w, h = CROP_HEADER.unpack_from(payload)
    if w <= 0 or h <= 0 or w > 20000 or h > 20000:
        return None
    return [x, y, w, h], payload[CROP_HEADER.size :]


class MediaKind:
    """Wire media-frame kinds. Values 1-3 are the original protocol."""

    JPEG = 0x01
    PCM16 = 0x02
    VOICE = 0x03
    H265_KEY = 0x04
    H265_DELTA = 0x05
    JPEG_CROP = 0x06

    VIDEO = frozenset({H265_KEY, H265_DELTA})
    ALL = frozenset({JPEG, PCM16, VOICE, H265_KEY, H265_DELTA, JPEG_CROP})

    @classmethod
    def name(cls, kind: int) -> str:
        return {
            cls.JPEG: "jpeg",
            cls.PCM16: "pcm16",
            cls.VOICE: "voice",
            cls.H265_KEY: "h265Key",
            cls.H265_DELTA: "h265Delta",
            cls.JPEG_CROP: "jpegCrop",
        }.get(kind, f"unknown({kind})")


class FrameRole:
    KEY = "key"
    DELTA = "delta"


@dataclass(frozen=True)
class MediaHeader:
    kind: int
    ts: float
    seq: int


def decode_header(msg: bytes | memoryview) -> MediaHeader:
    kind, ts, seq = HEADER.unpack_from(msg)
    return MediaHeader(kind=kind, ts=ts, seq=seq)


def encode_header(kind: int, ts: float, seq: int) -> bytes:
    return HEADER.pack(kind, ts, seq)


def should_plan(role: str | None, interval: int, seq: int) -> bool:
    """True when this frame is a semantic keyframe the planner should see.

    The client marks the role explicitly, but we also fall back to a sequence
    rule so an older client that only sends `key_interval` still plans on a
    predictable cadence.  A frame with no role info is treated as a keyframe
    (the original always-full-JPEG behaviour).
    """
    if role == FrameRole.DELTA:
        return False
    if role == FrameRole.KEY:
        return True
    if interval > 1:
        return seq % interval == 0
    return True


@dataclass
class H265Decoded:
    jpeg: bytes
    width: int
    height: int
    is_keyframe: bool


class H265Decoder:
    """Decode Annex-B H.265 access units into JPEG frames.

    Uses PyAV when available (`av` package).  A long-lived CodecContext is kept
    so P-frames can reference earlier keyframes.  When the decoder is replaced
    or the stream resolution changes, call `reset()`.

    ``decode(data, want_jpeg=True)`` returns the decoded frame as JPEG bytes,
    because every downstream provider consumes `Frame.jpeg` / `data_url()`.
    """

    def __init__(self, jpeg_quality: int = 82) -> None:
        self.jpeg_quality = jpeg_quality
        self._ctx: Any = None
        self._av: Any = None
        self._error: str | None = None

    @property
    def available(self) -> bool:
        if self._av is None and self._error is None:
            self._load()
        return self._ctx is not None

    def _load(self) -> None:
        try:
            import av  # type: ignore[import-not-found]

            self._av = av
            self._ctx = av.CodecContext.create("hevc", "r")
        except Exception as exc:  # pragma: no cover - depends on host packages
            self._av = None
            self._ctx = None
            self._error = f"H.265 decoder unavailable: {type(exc).__name__}"

    def reset(self) -> None:
        self._ctx = None
        self._error = None
        if self._av is not None:
            try:
                self._ctx = self._av.CodecContext.create("hevc", "r")
            except Exception:
                self._ctx = None

    def decode(self, data: bytes, *, want_jpeg: bool = True) -> H265Decoded | None:
        """Decode one access unit. Returns None on any failure (caller drops it)."""
        if self._ctx is None:
            self._load()
        if self._ctx is None:
            return None
        try:
            packets = self._ctx.decode([self._av.Packet(data)])
        except Exception:
            # A corrupt or out-of-order P-frame: the next keyframe resyncs.
            return None
        if not packets:
            return None
        frame = packets[-1]
        if want_jpeg:
            try:
                from io import BytesIO

                from PIL import Image  # type: ignore[import-not-found]

                rgb = frame.to_rgb().to_ndarray()
                buf = BytesIO()
                Image.fromarray(rgb).save(
                    buf, format="JPEG", quality=self.jpeg_quality, subsampling=2
                )
                jpeg = buf.getvalue()
            except Exception:
                return None
        else:  # pragma: no cover - not used by the brain today
            jpeg = b""
        return H265Decoded(
            jpeg=jpeg,
            width=frame.width,
            height=frame.height,
            is_keyframe=bool(getattr(frame, "key_frame", True)),
        )


def patch_region(
    base_jpeg: bytes,
    crop_jpeg: bytes,
    rect: list[int],
    *,
    quality: int = 82,
) -> bytes | None:
    """Overlay a delta crop onto the last keyframe, returning a full JPEG.

    `rect` is `[x, y, w, h]` in the keyframe's pixel coordinates (the same space
    as FrameMeta.changed_rect).  Used for `jpegCrop` delta frames so the model
    always sees a full-screen image even when only a region changed.
    """
    if not rect or len(rect) != 4:
        return None
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None
    try:
        from io import BytesIO

        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(BytesIO(base_jpeg)) as base_im, Image.open(
            BytesIO(crop_jpeg)
        ) as crop_im:
            base = base_im.convert("RGB").copy()
            crop = crop_im.convert("RGB")
            if crop.size != (w, h):
                crop = crop.resize((w, h))
            base.paste(crop, (x, y))
            buf = BytesIO()
            base.save(buf, format="JPEG", quality=quality, subsampling=2)
            return buf.getvalue()
    except Exception:
        return None
