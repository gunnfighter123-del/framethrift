# SPDX-License-Identifier: GPL-2.0-or-later
"""Writes half float OpenEXR (ZIP, scan lines): just enough to hand linear frames and extra passes to a compositor."""
import struct
import zlib
import numpy as np


def write(path, channels, level=1):
    """channels: name -> (height, width) array. Names as Blender's multilayer files have them, say "ViewLayer.Combined.R"."""
    names = sorted(channels)
    H, W = channels[names[0]].shape
    text = lambda s: s.encode() + b"\0"
    field = lambda name, kind, data: text(name) + text(kind) + struct.pack("<i", len(data)) + data
    box = struct.pack("<4i", 0, 0, W - 1, H - 1)
    head = struct.pack("<2i", 20000630, 2 | (0x400 if any(len(n) > 31 for n in names) else 0))
    head += field("channels", "chlist", b"".join(text(n) + struct.pack("<iB3x2i", 1, 0, 1, 1) for n in names) + b"\0")
    head += field("compression", "compression", b"\3") + field("dataWindow", "box2i", box) + field("displayWindow", "box2i", box)
    head += field("lineOrder", "lineOrder", b"\0") + field("pixelAspectRatio", "float", struct.pack("<f", 1.))
    head += field("screenWindowCenter", "v2f", struct.pack("<2f", 0., 0.)) + field("screenWindowWidth", "float", struct.pack("<f", 1.)) + b"\0"
    x = np.stack([np.clip(np.nan_to_num(channels[n]), -65504., 65504.).astype("<f2") for n in names], 1)      # line, channel, column
    parts, at, table = [], len(head) + 8 * -(-H // 16), []
    for y in range(0, H, 16):
        raw = np.frombuffer(x[y:y + 16].tobytes(), np.uint8)
        b = np.concatenate([raw[::2], raw[1::2]]).astype(np.int16)
        b[1:] = b[1:] - b[:-1] + 128
        z = zlib.compress(b.astype(np.uint8).tobytes(), level)
        if len(z) >= len(raw):
            z = raw.tobytes()
        table.append(at)
        parts.append(struct.pack("<2i", y, len(z)) + z)
        at += len(parts[-1])
    with open(path, "wb") as h:
        h.write(head + struct.pack(f"<{len(table)}Q", *table) + b"".join(parts))
