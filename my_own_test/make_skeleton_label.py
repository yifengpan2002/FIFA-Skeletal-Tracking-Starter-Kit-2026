"""
Generate a CVAT 'raw' label definition for a COCO-WholeBody body+feet skeleton.

    python make_skeleton_label.py            # 23 joints (COCO-17 + 6 feet)  [default]
    python make_skeleton_label.py --n 17     # plain COCO-17

Paste the output into: Task/Project -> Labels -> "Raw" tab -> replace content -> Done.

Joint order follows COCO-WholeBody, so indices match what HRNet-wholebody and
RTMW-wholebody emit:
    0-16  COCO-17 body
    17    left_big_toe     18  left_small_toe    19  left_heel
    20    right_big_toe    21  right_small_toe   22  right_heel

Coordinates live in a 0..100 normalized canvas (CVAT's skeleton SVG space).
Left/right are mirrored so the drawing looks like a person FACING you.
"""

import argparse
import json

# (name, x, y) in 0..100 canvas space
BODY = [
    ("nose",            50.0,  8.0),
    ("left_eye",        53.0,  6.0),
    ("right_eye",       47.0,  6.0),
    ("left_ear",        56.5,  8.0),
    ("right_ear",       43.5,  8.0),
    ("left_shoulder",   60.0, 20.0),
    ("right_shoulder",  40.0, 20.0),
    ("left_elbow",      65.0, 35.0),
    ("right_elbow",     35.0, 35.0),
    ("left_wrist",      68.0, 50.0),
    ("right_wrist",     32.0, 50.0),
    ("left_hip",        57.0, 52.0),
    ("right_hip",       43.0, 52.0),
    ("left_knee",       58.0, 72.0),
    ("right_knee",      42.0, 72.0),
    ("left_ankle",      58.0, 88.0),
    ("right_ankle",     42.0, 88.0),
]

# --- SMPL-15 (WorldPose evaluation set) -------------------------------------
# Order matches the eval table, so CSV joint_idx == eval joint index:
#   0 nose  1 Rshoulder  2 Lshoulder  3 Relbow  4 Lelbow  5 Rwrist  6 Lwrist
#   7 Rhip  8 Lhip  9 Rknee 10 Lknee 11 Rankle 12 Lankle 13 Rfoot 14 Lfoot
# SMPL source indices: 15,17,16,19,18,21,20,2,1,5,4,8,7,11,10
SMPL15 = [
    ("nose",       50.0,  8.0),
    ("Rshoulder",  40.0, 20.0),
    ("Lshoulder",  60.0, 20.0),
    ("Relbow",     35.0, 35.0),
    ("Lelbow",     65.0, 35.0),
    ("Rwrist",     32.0, 50.0),
    ("Lwrist",     68.0, 50.0),
    ("Rhip",       43.0, 52.0),
    ("Lhip",       57.0, 52.0),
    ("Rknee",      42.0, 72.0),
    ("Lknee",      58.0, 72.0),
    ("Rankle",     42.0, 90.0),
    ("Lankle",     58.0, 90.0),
    ("Rfoot",      42.0, 97.0),
    ("Lfoot",      58.0, 97.0),
]

# 1-indexed edges into SMPL15
SMPL15_EDGES = [
    (1, 2), (1, 3),            # nose -> both shoulders
    (2, 3),                    # shoulder line
    (2, 4), (4, 6),            # right arm
    (3, 5), (5, 7),            # left arm
    (2, 8), (3, 9),            # torso sides
    (8, 9),                    # hip line
    (8, 10), (10, 12), (12, 14),   # right leg
    (9, 11), (11, 13), (13, 15),   # left leg
]

# big toe is MEDIAL (toward body centre), small toe is LATERAL (away from it)
FEET = [
    ("left_big_toe",    55.5, 97.0),
    ("left_small_toe",  61.0, 97.0),
    ("left_heel",       58.0, 92.0),
    ("right_big_toe",   44.5, 97.0),
    ("right_small_toe", 39.0, 97.0),
    ("right_heel",      42.0, 92.0),
]

# COCO body edges, 1-indexed into the node list
BODY_EDGES = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13),
    (6, 12), (7, 13), (6, 7), (6, 8), (7, 9),
    (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7),
]

# foot edges: ankle -> heel, then a triangle across the sole so it reads as a foot
FEET_EDGES = [
    (16, 20), (20, 18), (20, 19), (18, 19),   # left  ankle/heel/big/small
    (17, 23), (23, 21), (23, 22), (21, 22),   # right ankle/heel/big/small
]

LABEL_NAME = "person"
COLOR = "#33ddff"


def build_svg(nodes, edges) -> str:
    parts = []
    for a, b in edges:
        x1, y1 = nodes[a - 1][1], nodes[a - 1][2]
        x2, y2 = nodes[b - 1][1], nodes[b - 1][2]
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="black" data-type="edge" '
            f'data-node-from="{a}" data-node-to="{b}"></line>'
        )
    for i, (name, x, y) in enumerate(nodes, start=1):
        parts.append(
            f'<circle r="0.75" stroke="black" fill="#b3b3b3" cx="{x}" cy="{y}" '
            f'stroke-width="0.1" data-type="element node" '
            f'data-element-id="{i}" data-node-id="{i}" '
            f'data-label-name="{name}"></circle>'
        )
    return "".join(parts)


def build_label(nodes, edges) -> list:
    return [{
        "name": LABEL_NAME,
        "type": "skeleton",
        "color": COLOR,
        "attributes": [],
        "sublabels": [
            {"name": name, "type": "points", "attributes": []}
            for name, _, _ in nodes
        ],
        "svg": build_svg(nodes, edges),
    }]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, choices=[15, 17, 23], default=15,
                    help="15 = SMPL/WorldPose eval set (default), "
                         "17 = COCO body, 23 = COCO body + feet")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.n == 15:
        nodes, edges = SMPL15, SMPL15_EDGES
    elif args.n == 23:
        nodes, edges = BODY + FEET, BODY_EDGES + FEET_EDGES
    else:
        nodes, edges = BODY, BODY_EDGES

    tag = "smpl15" if args.n == 15 else f"coco{args.n}"
    out = args.out or f"{tag}_skeleton_label.json"
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(build_label(nodes, edges), indent=2))
    print(f"{len(nodes)} nodes, {len(edges)} edges -> {out}")
    print("joint order:")
    for i, (n, _, _) in enumerate(nodes):
        print(f"  {i:>2}  {n}")


if __name__ == "__main__":
    main()