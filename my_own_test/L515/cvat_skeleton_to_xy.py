"""
Convert a CVAT skeleton export into per-joint pixel coordinates.

Supports two export formats:
  * "CVAT for images 1.1"  -> annotations.xml
  * "COCO Keypoints 1.0"   -> person_keypoints_default.json

Usage:
    python cvat_skeleton_to_xy.py annotations.xml --out keypoints
    python cvat_skeleton_to_xy.py person_keypoints_default.json --out keypoints

Writes:
    keypoints.csv   image, person_id, joint_idx, joint_name, x, y, v
    keypoints.npy   float32 array (num_persons, num_joints, 3) = (x, y, v)

Visibility flag v follows the COCO convention:
    0 = not labeled / outside frame
    1 = labeled but occluded
    2 = labeled and visible
"""

import argparse
import csv
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# COCO-WholeBody foot keypoints, indices 17-22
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


def parse_cvat_xml(path, joint_order=None):
    """Return (records, joint_names). records = list of dicts."""
    root = ET.parse(path).getroot()
    records = []
    names = joint_order

    n_oob = 0
    oob_detail = []

    for image in root.iter("image"):
        img_name = image.get("name")
        try:
            W = int(image.get("width")); H = int(image.get("height"))
        except (TypeError, ValueError):
            W = H = None
        for pid, skel in enumerate(image.iter("skeleton")):
            pts = {}
            for p in skel.iter("points"):
                jname = p.get("label")
                # points="x,y" (a skeleton element always holds exactly one point)
                xy = p.get("points", "").split(";")[0]
                if not xy:
                    continue
                x_str, y_str = xy.split(",")
                x, y = float(x_str), float(y_str)
                outside = p.get("outside", "0") == "1"
                occluded = p.get("occluded", "0") == "1"
                v = 0 if outside else (1 if occluded else 2)

                # A point dragged past the image border is a guess at where a
                # cut-off limb would be. There is no pixel there, so no depth
                # can be sampled -- record it as not-labelled (v=0) rather than
                # letting it masquerade as a real annotation.
                if W and H and v > 0 and not (0 <= x < W and 0 <= y < H):
                    v = 0
                    n_oob += 1
                    oob_detail.append((img_name, jname, x, y))

                pts[jname] = (x, y, v)

            if names is None:
                # preserve the order CVAT wrote them in
                names = list(pts.keys())

            for idx, jname in enumerate(names):
                x, y, v = pts.get(jname, (0.0, 0.0, 0))
                records.append({
                    "image": img_name,
                    "person_id": pid,
                    "joint_idx": idx,
                    "joint_name": jname,
                    "x": x,
                    "y": y,
                    "v": v,
                })
    if n_oob:
        print(f"note: {n_oob} annotated points fall outside the image and were "
              f"marked v=0 (not labelled).")
        by_frame = {}
        for nm, jn, x, y in oob_detail:
            by_frame.setdefault(nm, []).append(jn)
        for nm in sorted(by_frame):
            js = by_frame[nm]
            print(f"  {nm}: {len(js)} -> {', '.join(js)}")
        print("  these are limbs cut off by the frame edge; they cannot be "
              "compared against depth.")

    return records, (names or [])


def parse_coco_keypoints(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    id2img = {im["id"]: im["file_name"] for im in data.get("images", [])}
    names = None
    for cat in data.get("categories", []):
        if cat.get("keypoints"):
            names = cat["keypoints"]
            break
    if names is None:
        names = COCO23

    records = []
    per_image_counter = {}
    for ann in data.get("annotations", []):
        kp = ann.get("keypoints")
        if not kp:
            continue
        img_name = id2img.get(ann["image_id"], str(ann["image_id"]))
        pid = per_image_counter.get(img_name, 0)
        per_image_counter[img_name] = pid + 1
        for idx in range(len(kp) // 3):
            x, y, v = kp[3 * idx], kp[3 * idx + 1], kp[3 * idx + 2]
            records.append({
                "image": img_name,
                "person_id": pid,
                "joint_idx": idx,
                "joint_name": names[idx] if idx < len(names) else f"kp_{idx}",
                "x": float(x),
                "y": float(y),
                "v": int(v),
            })
    return records, names


def to_array(records, num_joints):
    keys = sorted({(r["image"], r["person_id"]) for r in records})
    index = {k: i for i, k in enumerate(keys)}
    arr = np.zeros((len(keys), num_joints, 3), dtype=np.float32)
    for r in records:
        arr[index[(r["image"], r["person_id"])], r["joint_idx"]] = (
            r["x"], r["y"], r["v"],
        )
    return arr, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="annotations.xml or person_keypoints_*.json")
    ap.add_argument("--out", default="keypoints", help="output prefix")
    ap.add_argument(
        "--coco-order",
        action="store_true",
        help="force COCO-17 joint ordering instead of the file's own order",
    )
    args = ap.parse_args()

    ext = os.path.splitext(args.input)[1].lower()
    if ext == ".xml":
        order = None
        if args.coco_order:
            # peek at which joints the file has, then pick 17 vs 23 accordingly
            import xml.etree.ElementTree as _ET
            present = {p.get("label") for p in _ET.parse(args.input).getroot().iter("points")}
            if present & set(SMPL15):
                order, tag = SMPL15, "SMPL-15"
            elif present & set(FEET6):
                order, tag = COCO23, "COCO-23"
            else:
                order, tag = COCO17, "COCO-17"
            print(f"--coco-order: file has {len(present)} joint names -> using {tag}")
        records, names = parse_cvat_xml(args.input, joint_order=order)
    elif ext == ".json":
        records, names = parse_coco_keypoints(args.input)
    else:
        raise SystemExit(f"unsupported input: {ext}")

    if not records:
        raise SystemExit("no skeleton annotations found")

    csv_path = f"{args.out}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["image", "person_id", "joint_idx", "joint_name", "x", "y", "v"]
        )
        w.writeheader()
        w.writerows(records)

    arr, keys = to_array(records, len(names))
    np.save(f"{args.out}.npy", arr)

    print(f"joints : {len(names)} -> {names}")
    print(f"persons: {len(keys)}")
    print(f"wrote  : {csv_path}")
    print(f"wrote  : {args.out}.npy  shape={arr.shape}  (x, y, v)")


if __name__ == "__main__":
    main()