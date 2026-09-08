"""
Draw the CVAT-annotated skeleton on top of each source image for visual QC.

Usage:
    python overlay_skeleton.py keypoints.csv --images . --out overlay
    python overlay_skeleton.py keypoints.csv --images ./color --out overlay --contact-sheet

Writes one annotated PNG per frame into --out, and optionally a single
contact sheet so you can scan every frame at once.

Left side is drawn in one colour, right side in another, so a swapped
left/right label is obvious at a glance.
"""

import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

FEET6 = [
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]

COCO23 = COCO17 + FEET6

# SMPL-15 (WorldPose evaluation set). Order matches the eval table so that
# joint_idx here == joint index in the 3D evaluation output.
SMPL15 = [
    "nose",
    "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
    "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]


# (joint_a, joint_b, side)  side: 'L' | 'R' | 'C'
EDGES = [
    ("left_shoulder", "right_shoulder", "C"),
    ("left_hip", "right_hip", "C"),
    ("left_shoulder", "left_hip", "C"),
    ("right_shoulder", "right_hip", "C"),
    ("left_shoulder", "left_elbow", "L"),
    ("left_elbow", "left_wrist", "L"),
    ("right_shoulder", "right_elbow", "R"),
    ("right_elbow", "right_wrist", "R"),
    ("left_hip", "left_knee", "L"),
    ("left_knee", "left_ankle", "L"),
    ("right_hip", "right_knee", "R"),
    ("right_knee", "right_ankle", "R"),
    ("nose", "left_eye", "L"),
    ("nose", "right_eye", "R"),
    ("left_eye", "left_ear", "L"),
    ("right_eye", "right_ear", "R"),
    # feet (COCO-WholeBody)
    ("left_ankle", "left_heel", "L"),
    ("left_heel", "left_big_toe", "L"),
    ("left_heel", "left_small_toe", "L"),
    ("left_big_toe", "left_small_toe", "L"),
    ("right_ankle", "right_heel", "R"),
    ("right_heel", "right_big_toe", "R"),
    ("right_heel", "right_small_toe", "R"),
    ("right_big_toe", "right_small_toe", "R"),
    # --- SMPL-15 naming ---
    ("nose", "Rshoulder", "R"), ("nose", "Lshoulder", "L"),
    ("Rshoulder", "Lshoulder", "C"),
    ("Rshoulder", "Relbow", "R"), ("Relbow", "Rwrist", "R"),
    ("Lshoulder", "Lelbow", "L"), ("Lelbow", "Lwrist", "L"),
    ("Rshoulder", "Rhip", "C"), ("Lshoulder", "Lhip", "C"),
    ("Rhip", "Lhip", "C"),
    ("Rhip", "Rknee", "R"), ("Rknee", "Rankle", "R"), ("Rankle", "Rfoot", "R"),
    ("Lhip", "Lknee", "L"), ("Lknee", "Lankle", "L"), ("Lankle", "Lfoot", "L"),
]


def side_of(name):
    """Which side a joint belongs to, for colouring. Handles both naming styles."""
    if name.startswith("left_") or (name.startswith("L") and name[1:2].isupper()):
        return "L"
    if name.startswith("right_") or (name.startswith("R") and name[1:2].isupper()):
        return "R"
    return "C"

# BGR
COL = {
    "L": (80, 90, 255),    # warm red  -> subject's LEFT
    "R": (255, 190, 60),   # cool blue -> subject's RIGHT
    "C": (200, 200, 200),  # torso
}


def load_csv(path):
    """image -> {joint_name: (x, y, v)}"""
    frames = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames[row["image"]][row["joint_name"]] = (
                float(row["x"]), float(row["y"]), int(row["v"]),
            )
    return frames


def draw(img, joints, zoom_box=True):
    h, w = img.shape[:2]
    scale = max(1.0, min(w, h) / 720.0)
    r = max(2, int(3 * scale))

    for a, b, side in EDGES:
        pa, pb = joints.get(a), joints.get(b)
        if not pa or not pb or pa[2] == 0 or pb[2] == 0:
            continue
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                 COL[side], max(1, int(2 * scale)), cv2.LINE_AA)

    for name, (x, y, v) in joints.items():
        if v == 0:
            continue
        side = side_of(name)
        # occluded joints drawn hollow
        thickness = 1 if v == 1 else -1
        cv2.circle(img, (int(x), int(y)), r, COL[side], thickness, cv2.LINE_AA)

    if zoom_box:
        pts = np.array([[x, y] for x, y, v in joints.values() if v > 0])
        if len(pts):
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            cv2.rectangle(img, (int(x0) - 6, int(y0) - 6), (int(x1) + 6, int(y1) + 6),
                          (0, 255, 0), 1)
            label = f"{int(x1 - x0)}x{int(y1 - y0)} px"
            cv2.putText(img, label, (int(x0) - 6, int(y0) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def crop_around(img, joints, pad=0.6):
    pts = np.array([[x, y] for x, y, v in joints.values() if v > 0])
    if not len(pts):
        return img
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (0.5 + pad)
    h, w = img.shape[:2]
    a = max(0, int(cx - half)); b = min(w, int(cx + half))
    c = max(0, int(cy - half)); d = min(h, int(cy + half))
    return img[c:d, a:b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="keypoints.csv from cvat_skeleton_to_xy.py")
    ap.add_argument("--images", default=".", help="folder containing the source images")
    ap.add_argument("--out", default="overlay", help="output folder")
    ap.add_argument("--contact-sheet", action="store_true",
                    help="also write a single grid of zoomed crops")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frames = load_csv(args.csv)

    tiles = []
    for img_name in sorted(frames):
        src = os.path.join(args.images, img_name)
        if not os.path.exists(src):
            print(f"  missing image, skipped: {src}")
            continue
        img = cv2.imread(src)
        if img is None:
            print(f"  unreadable, skipped: {src}")
            continue

        joints = frames[img_name]
        drawn = draw(img.copy(), joints)
        dst = os.path.join(args.out, f"overlay_{img_name}")
        cv2.imwrite(dst, drawn)

        pts = np.array([[x, y] for x, y, v in joints.values() if v > 0])
        hpx = (pts[:, 1].max() - pts[:, 1].min()) if len(pts) else 0
        n_lab = sum(1 for _, _, v in joints.values() if v > 0)
        print(f"  {img_name}: {n_lab}/{len(joints)} labelled, subject height {hpx:.0f} px -> {dst}")

        if args.contact_sheet:
            tile = crop_around(drawn, joints)
            if tile.size:
                tiles.append(cv2.resize(tile, (320, 320)))

    if args.contact_sheet and tiles:
        cols = args.cols
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((rows * 320, cols * 320, 3), dtype=np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet[r * 320:(r + 1) * 320, c * 320:(c + 1) * 320] = t
        path = os.path.join(args.out, "contact_sheet.png")
        cv2.imwrite(path, sheet)
        print(f"  contact sheet -> {path}")


if __name__ == "__main__":
    main()