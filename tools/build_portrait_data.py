import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

PROJECT_DIR = Path(__file__).resolve().parents[1]
IMG_PATH = PROJECT_DIR / "assets" / "portrait.png"
OUT_JS = PROJECT_DIR / "portrait-data.js"

COLS = 260
ROWS = 174
RAMP = " .,:;-~=+*!?#%@08&$"

R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_HAND = 6
R_BODY = 7

FACE_POLYS = [
    [
        (218, 0), (550, 0), (601, 88), (613, 177), (583, 274),
        (551, 342), (515, 403), (451, 443), (355, 440), (282, 404),
        (230, 339), (197, 250), (181, 162), (188, 69),
    ],
    [
        (778, 96), (852, 69), (941, 78), (989, 122), (1008, 193),
        (1018, 273), (1008, 355), (980, 426), (939, 488), (891, 522),
        (842, 520), (794, 493), (756, 451), (730, 394), (714, 329),
        (719, 246), (735, 165),
    ],
]

PERSON_POLY = [
    (0, 300), (48, 302), (99, 299), (145, 286), (176, 267),
    (184, 218), (183, 162), (190, 95), (218, 34), (232, 0),
    (727, 0), (739, 35), (775, 45), (821, 36), (918, 35),
    (979, 49), (1034, 83), (1073, 133), (1104, 202), (1128, 268),
    (1140, 322), (1147, 350), (1147, 767), (0, 767),
]

HAIR_POLY = [
    (650, 337), (653, 222), (682, 139), (724, 82), (783, 45),
    (849, 34), (922, 38), (981, 61), (1034, 105), (1075, 168),
    (1104, 249), (1117, 344), (1136, 455), (1147, 590),
    (1118, 704), (1054, 746), (1001, 727), (978, 653),
    (998, 567), (1036, 486), (1050, 390), (1037, 304),
    (1007, 228), (969, 167), (923, 127), (867, 111),
    (815, 124), (772, 158), (741, 211), (728, 278),
    (735, 356), (769, 432), (801, 489), (757, 510),
    (706, 478), (673, 416),
]

HAND_POLYS = []

EYE_L = {"cx": 816.0, "cy": 267.0, "rx": 31.0, "ry": 14.0, "tilt": -0.02}
EYE_R = {"cx": 973.0, "cy": 270.0, "rx": 31.0, "ry": 14.0, "tilt": -0.02}
FACE_CENTER = (877.0, 348.0)


def point_in_poly(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def eye_local_coords(x, y, eye):
    dx = x - eye["cx"]
    dy = y - eye["cy"]
    ct, st = math.cos(eye["tilt"]), math.sin(eye["tilt"])
    u = (dx * ct + dy * st) / eye["rx"]
    v = (-dx * st + dy * ct) / eye["ry"]
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return u, v / (max_v + 1e-6)
    return None


def main():
    img = ImageOps.exif_transpose(Image.open(IMG_PATH)).convert("L")
    width, height = img.size
    cell_w = width / COLS
    cell_h = height / ROWS
    detail = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=130, threshold=3))
    smooth = np.array(img.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=float)
    raw = np.array(detail, dtype=float)
    cells = []
    region_counts = {region: 0 for region in (R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_HAND, R_BODY)}

    for row in range(ROWS):
        y0 = int(row * cell_h)
        y1 = max(y0 + 1, int((row + 1) * cell_h))
        cy = (row + 0.5) * cell_h
        for col in range(COLS):
            x0 = int(col * cell_w)
            x1 = max(x0 + 1, int((col + 1) * cell_w))
            cx = (col + 0.5) * cell_w
            if not point_in_poly(cx, cy, PERSON_POLY):
                continue

            pixels = raw[y0:y1, x0:x1]
            value = 0.5 * smooth[y0:y1, x0:x1].mean() + 0.35 * pixels.mean() + 0.15 * np.percentile(pixels, 90)

            left_eye = eye_local_coords(cx, cy, EYE_L)
            right_eye = eye_local_coords(cx, cy, EYE_R)
            extra = {}
            if left_eye is not None:
                region = R_EYE_L
                extra = {"u": left_eye[0], "v": left_eye[1]}
            elif right_eye is not None:
                region = R_EYE_R
                extra = {"u": right_eye[0], "v": right_eye[1]}
            elif any(point_in_poly(cx, cy, poly) for poly in FACE_POLYS):
                region = R_FACE
            elif point_in_poly(cx, cy, HAIR_POLY):
                region = R_HAIR
            elif any(point_in_poly(cx, cy, poly) for poly in HAND_POLYS):
                region = R_HAND
            else:
                region = R_BODY

            if region == R_HAIR:
                value = max(0.0, (value - 4.0) * 1.35)
                value = (value / 255.0) ** 0.88 * 255.0 if value > 0 else 0.0
                threshold = 10.5
            elif region in (R_EYE_L, R_EYE_R):
                value = min(255.0, max(0.0, (value - 6.0) * 1.34))
                threshold = -1.0
            else:
                value = min(255.0, max(0.0, (value - 6.0) * 1.32))
                threshold = 12.0

            if value < threshold:
                continue

            hair_weight = 0
            strand = 0
            zone = 0
            if region == R_HAIR:
                hair_weight = int(round(48 + min(42, abs(cx - 383) * 0.32 + max(0, cy - 130) * 0.12)))
                zone = 0 if cy < 185 else (1 if cx < 383 else 2)
                strand = int((cx + math.sin(cy * 0.025) * 12) / 12) % 16

            char_index = 0 if value < 10 else min(
                len(RAMP) - 1,
                max(1, int((value / 255.0) ** 0.90 * (len(RAMP) - 1))),
            )
            luminance = int(min(255, 0 if value < 10 else 50 + value * 0.82))
            u_int = int(round(extra["u"] * 100)) if extra else 0
            v_int = int(round(extra["v"] * 100)) if extra else 0
            cells.append([col, row, char_index, luminance, region, hair_weight, strand, zone, u_int, v_int])
            region_counts[region] += 1

    payload = {
        "cols": COLS,
        "rows": ROWS,
        "srcW": width,
        "srcH": height,
        "ramp": RAMP,
        "faceCenter": [FACE_CENTER[0] / width, FACE_CENTER[1] / height],
        "eyes": {
            "left": {key: EYE_L[key] / (width if key in ("cx", "rx") else height) for key in ("cx", "cy", "rx", "ry")},
            "right": {key: EYE_R[key] / (width if key in ("cx", "rx") else height) for key in ("cx", "cy", "rx", "ry")},
        },
        "cells": cells,
    }

    with OUT_JS.open("w", encoding="utf-8") as output:
        output.write(f"// Auto-generated from assets/portrait.png ({COLS}x{ROWS} grid)\n")
        output.write("window.PORTRAIT_DATA = ")
        json.dump(payload, output, separators=(",", ":"))
        output.write(";\n")

    print(f"Generated {len(cells)} cells from {IMG_PATH.name} ({width}x{height}).")
    print(f"Region counts: {region_counts}")
    print(f"JavaScript size: {OUT_JS.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
