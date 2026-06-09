"""
worldpose_rtmw_wholebody_eval.py

RTMW (RTMPose Wholebody) as a 2D estimator with 133 keypoints including FEET/TOES!
This version uses COCO-Wholebody keypoints (133 total) which includes toe keypoints,
so N_valid should match SAM3D/SMPLestX at 46440 instead of 40248.

Steps
-----
  --step 1       Run RTMW on video frames using pre-computed boxes.
                 Saves  {seq}_skel_2d_rtmw.npy  (T, N, 15, 2)
  --step 2       Project GT SMPL joints to 2D for all (frame, person).
                 Saves  {seq}_gt_2d_15.npy      (T, N, 15, 2)
  --step scatter Compare 2D detection quality: SAM3D vs SMPLestX vs RTMW.
                 Saves  {seq}_rtmw_2d_scatter.png
  --step all     Run 1, 2, then scatter (default)

Dependencies
------------
  pip install rtmlib

COCO-Wholebody Format (133 keypoints)
--------------------------------------
  0-16:   Body (17 keypoints, same as COCO-17)
  17-22:  Feet (6 keypoints) ← WE NEED THESE!
          17=left_big_toe, 18=left_small_toe, 19=left_heel
          20=right_big_toe, 21=right_small_toe, 22=right_heel
  23-90:  Face (68 keypoints)
  91-132: Hands (42 keypoints)

Notes
-----
* RTMW uses 133 keypoints including toes, so Rfoot/Lfoot will have valid data!
* Requires worldpose_eval --step 0 (gt_joints.npy) and --step 1
  (boxes.npy, skel_2d.npy) to have been run first.
* SMPLestX comparison requires worldpose_eval --step smpl to have been run.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import cv2
import torch
from tqdm import trange

REPO    = Path(__file__).parent
DATA_ROOT = REPO / "data"
OUT_DIR = DATA_ROOT / "outputs"

# ALL_SEQS = sorted(
#     p.stem for p in (WP_ROOT / "poses").glob("*.npz")
#     if (WP_ROOT / "video" / f"{p.stem}.mp4").exists()
# )

ALL_SEQS = sorted(
    p.stem for p in (DATA_ROOT / "videos").glob("*.mp4")
)
SEQ      = ALL_SEQS[0]   # overridden by --seq at runtime

# ---------------------------------------------------------------------------
# Joint mappings
# ---------------------------------------------------------------------------

# COCO-Wholebody 133 → our 15-joint format
# Wholebody 0-16:  Same as COCO-17 body keypoints
# Wholebody 17-22: Feet keypoints
#   17=left_big_toe, 18=left_small_toe, 19=left_heel
#   20=right_big_toe, 21=right_small_toe, 22=right_heel
# Our 15:  0=nose  1=Rshoulder  2=Lshoulder  3=Relbow  4=Lelbow
#          5=Rwrist  6=Lwrist  7=Rhip  8=Lhip  9=Rknee  10=Lknee
#         11=Rankle 12=Lankle 13=Rfoot 14=Lfoot

# Mapping: [our_index] = wholebody_index
WHOLEBODY133_TO_OUR15 = [
    0,   # 0:  nose       ← WB nose (0)
    6,   # 1:  Rshoulder ← WB right_shoulder (6)
    5,   # 2:  Lshoulder ← WB left_shoulder (5)
    8,   # 3:  Relbow    ← WB right_elbow (8)
    7,   # 4:  Lelbow    ← WB left_elbow (7)
    10,  # 5:  Rwrist    ← WB right_wrist (10)
    9,   # 6:  Lwrist    ← WB left_wrist (9)
    12,  # 7:  Rhip      ← WB right_hip (12)
    11,  # 8:  Lhip      ← WB left_hip (11)
    14,  # 9:  Rknee     ← WB right_knee (14)
    13,  # 10: Lknee     ← WB left_knee (13)
    16,  # 11: Rankle    ← WB right_ankle (16)
    15,  # 12: Lankle    ← WB left_ankle (15)
    20,  # 13: Rfoot     ← WB right_big_toe (20)  ← KEY DIFFERENCE!
    17,  # 14: Lfoot     ← WB left_big_toe (17)   ← KEY DIFFERENCE!
]

# SMPL 45-joint index → our 15 (shared with worldpose_eval.py)
SMPL_TO_OUR15 = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]

# Body25 (OpenPose) → our 15 (shared with worldpose_eval.py)
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]

# ---------------------------------------------------------------------------
# Helper: COCO-Wholebody 133 → our 15-joint format
# ---------------------------------------------------------------------------

# def wholebody133_to_our15(kpts: np.ndarray) -> np.ndarray:
#     """Map COCO-Wholebody 133 keypoints to our 15-joint format.

#     Args:
#         kpts: (N, 133, 2) float32
#     Returns:
#         (N, 15, 2) float32
#     """
#     N = kpts.shape[0]
#     out = np.full((N, 15, 2), np.nan, dtype=np.float32)
#     for j15, j133 in enumerate(WHOLEBODY133_TO_OUR15):
#         out[:, j15] = kpts[:, j133]
#     return out

def wholebody133_to_our15(kpts):
    if kpts.ndim == 2:
        return kpts[WHOLEBODY133_TO_OUR15]
    else:
        return kpts[:, WHOLEBODY133_TO_OUR15]
# ---------------------------------------------------------------------------
# Step 1 — RTMW extraction
# ---------------------------------------------------------------------------
def _scale_boxes(boxes, scale):
    """Expand XYXY bounding boxes around their centre by *scale*.

    Args:
        boxes: (K, 4) XYXY float
        scale: multiplicative factor, e.g. 1.25 adds 25 % padding on each side
    Returns:
        (K, 4) XYXY float, expanded
    """
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    hw = (boxes[:, 2] - boxes[:, 0]) / 2 * scale
    hh = (boxes[:, 3] - boxes[:, 1]) / 2 * scale
    return np.stack([cx - hw, cy - hh, cx + hw, cy + hh], axis=-1)

def step1_rtmw(cam, video_path, boxes_out, out_dir, mode='balanced', bbox_scale=1.0):
    """Run RTMW (wholebody) per frame using pre-computed bounding boxes.

    Args:
        cam:       dict with K (T,3,3), k (T,5), R (T,3,3), t (T,3)
        video_path: path to the sequence .mp4
        boxes_out: (T, N, 4) XYXY float — NaN where person not visible
        out_dir:   directory to save outputs
        mode:      'lightweight', 'balanced', or 'performance'

    Saves:
        {SEQ}_skel_2d_rtmw.npy  shape (T, N, 15, 2)
    """
    from rtmlib import Wholebody
    import onnxruntime as ort

    providers = ort.get_available_providers()
    print(f"ONNXRuntime providers: {providers}")

    device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"

    wholebody = Wholebody(
        mode=mode,
        backend="onnxruntime",
        device=device,
    )
    print(f"RTMW Wholebody loaded on {device} (mode={mode})")

    T, N = boxes_out.shape[:2]
    skel_2d_rtmw = np.full((T, N, 15, 2), np.nan, dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    for frame_idx in trange(T, desc="RTMW extract"):
        ret, frame = cap.read()
        if not ret:
            print(f"  Video ended at frame {frame_idx}; stopping.")
            break

        valid_idx = np.where(~np.isnan(boxes_out[frame_idx, :, 0]))[0]
        if len(valid_idx) == 0:
            continue

        valid_boxes = boxes_out[frame_idx, valid_idx]   # (K, 4) xyxy
        if bbox_scale != 1.0:
            valid_boxes = _scale_boxes(valid_boxes, bbox_scale)

        for k, person_idx in enumerate(valid_idx):
            x1, y1, x2, y2 = valid_boxes[k].astype(int)

            # clip bbox to frame
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            try:
                # old rtmlib Wholebody only supports image input, no bbox argument
                keypoints, scores = wholebody(crop)
            except Exception as e:
                print(f"  RTMW error frame {frame_idx}, person {person_idx}: {e}")
                continue

            kpts = np.asarray(keypoints, dtype=np.float32)

            if kpts.size == 0:
                continue

            if kpts.ndim == 2:   # single-person edge case
                kpts = kpts[None]

            # choose first prediction from the crop
            kpts133 = kpts[0]   # (133, 2)

            # convert crop coordinates back to full-image coordinates
            kpts133[:, 0] += x1
            kpts133[:, 1] += y1

            kpts15 = wholebody133_to_our15(kpts133[None])[0]
            skel_2d_rtmw[frame_idx, person_idx] = kpts15

    cap.release()

    out_path = out_dir / f"{SEQ}_skel_2d_rtmw_x{bbox_scale}.npy"
    np.save(out_path, skel_2d_rtmw)
    print(f"Saved {out_path}  shape={skel_2d_rtmw.shape}")
    return skel_2d_rtmw


# ---------------------------------------------------------------------------
# Step 2 — Project GT SMPL joints to 2D
# ---------------------------------------------------------------------------

def step2_gt_2d(cam, out_dir):
    """Project 3D ground-truth SMPL joints to 2D for comparison.

    Reads gt_joints.npy (T, N, 45, 3) and projects to image using camera params.

    Saves:
        {SEQ}_gt_2d_15.npy  shape (T, N, 15, 2)
    """
    gt_path = out_dir / f"{SEQ}_gt_joints.npy"
    if not gt_path.exists():
        print(f"GT joints not found: {gt_path}")
        print("  → Run worldpose_eval --step 0 first.")
        return

    gt_joints = np.load(gt_path)
    # Guard: if axes are swapped (N, T, ...) instead of (T, N, ...)
    if gt_joints.shape[0] < gt_joints.shape[1]:
        gt_joints = gt_joints.transpose(1, 0, 2, 3)  # → (T, N, 45, 3)
    
    T, N = gt_joints.shape[:2]

    K = cam["K"]  # (T, 3, 3)
    k = cam["k"]  # (T, 5) distortion
    R = cam["R"]  # (T, 3, 3)
    t = cam["t"]  # (T, 3)

    gt_2d = np.full((T, N, 15, 2), np.nan, dtype=np.float32)

    for frame_idx in trange(T, desc="GT projection"):
        for person_idx in range(N):
            j3d = gt_joints[frame_idx, person_idx]   # (45, 3)
            if np.all(np.isnan(j3d)):
                continue

            # Select the 15 joints from SMPL 45
            j15_3d = j3d[SMPL_TO_OUR15]   # (15, 3)

            # World → Camera
            j_cam = (R[frame_idx] @ j15_3d.T).T + t[frame_idx]

            # Camera → Image
            x_norm = j_cam[:, :2] / (j_cam[:, 2:] + 1e-9)
            r2 = np.sum(x_norm**2, axis=1)
            radial = 1 + k[frame_idx, 0] * r2 + k[frame_idx, 1] * r2**2
            x_dist = x_norm * radial[:, None]
            j_2d = (K[frame_idx, :2, :2] @ x_dist.T).T + K[frame_idx, :2, 2]

            gt_2d[frame_idx, person_idx] = j_2d

    out_path = out_dir / f"{SEQ}_gt_2d_15.npy"
    np.save(out_path, gt_2d)
    print(f"Saved {out_path}  shape={gt_2d.shape}")
    return gt_2d


# ---------------------------------------------------------------------------
# Step scatter — Compare 2D detection quality
# ---------------------------------------------------------------------------

def step_scatter(seq: str, out_dir: Path, person_indices: list, bbox_scale=1.0):
    """Generate scatter plots comparing all available methods."""
    import matplotlib.pyplot as plt

    paths = {
        "gt":        out_dir / f"{seq}_gt_2d_15.npy",
        "sam":       out_dir / f"{seq}_skel_2d.npy",
        "smplx":     out_dir / f"{seq}_smplx_skel_2d_smpl_tracked.npy",
        "rtmw":      out_dir / f"{seq}_skel_2d_rtmw.npy",
        f"rtmw_x{bbox_scale}_lgbb": out_dir / f"{seq}_skel_2d_rtmw_x{bbox_scale}.npy",
    }

    # Check required
    for name in ("gt", "sam"):
        if not paths[name].exists():
            print(f"REQUIRED file not found ({name}): {paths[name]}")
            return

    # Check which optional files exist
    available = {}
    for name, path in paths.items():
        if path.exists():
            available[name] = path
        else:
            print(f"Optional file not found ({name}): {path} — skipping")

    # Load data
    gt_2d   = np.load(available["gt"])
    if gt_2d.shape[0] < gt_2d.shape[1]:     # (N, T, ...) instead of (T, N, ...)
        gt_2d = gt_2d.transpose(1, 0, 2, 3)
    sam_raw = np.load(available["sam"])
    sam_2d  = sam_raw[:, :, OPENPOSE_TO_OURS, :]

    T = gt_2d.shape[0]
    N = gt_2d.shape[1]

    if person_indices is None:
        persons = list(range(N))
    else:
        persons = [p for p in person_indices if p < N]

    # (label, color, data_key)
    METHODS = [
        ("SAM3D",                "steelblue",    "sam"),
        ("SMPLestX",             "darkorange",   "smplx"),
        ("RTMW",                 "forestgreen",  "rtmw"),
        (f"RTMW_x{bbox_scale}", "red",          f"rtmw_x{bbox_scale}_lgbb"),
    ]

    def _joint_errors(det):
        diff = det[:T] - gt_2d[:T]
        err = np.linalg.norm(diff, axis=-1)
        mask = np.isnan(det[:T]).any(-1) | np.isnan(gt_2d[:T]).any(-1)
        err[mask] = np.nan
        return err.astype(np.float32)

    errors = {}
    colors = {}
    for label, color, key in METHODS:
        if key == "sam":
            data = sam_2d
        elif key in available:
            data = np.load(available[key])
        else:
            continue
        errors[label] = _joint_errors(data)
        colors[label] = color

    # --- Summary with body/toe split ---
    BODY_JOINTS = list(range(13))
    TOE_JOINTS  = [13, 14]

    print(f"\n{'='*82}")
    print(f"  2D detection error vs GT  ({seq})  persons={persons}")
    print(f"{'='*82}")
    print(f"  {'Method':<16}  {'Mean':>8}  {'Median':>8}  {'P95':>8}  {'N valid':>8}"
          f"  | {'Body Mean':>10}  {'Toe Mean':>10}")
    print(f"  {'-'*81}")
    for label, err in errors.items():
        flat = err[:, persons, :].ravel()
        flat = flat[~np.isnan(flat)]
        flat_body = err[:, persons, :][:, :, BODY_JOINTS].ravel()
        flat_body = flat_body[~np.isnan(flat_body)]
        flat_toe = err[:, persons, :][:, :, TOE_JOINTS].ravel()
        flat_toe = flat_toe[~np.isnan(flat_toe)]
        if len(flat) == 0:
            print(f"  {label:<16}  {'NaN':>8}  {'NaN':>8}  {'NaN':>8}  {0:>8d}"
                  f"  | {'NaN':>10}  {'NaN':>10}")
        else:
            body_mean = f"{np.mean(flat_body):.2f}" if len(flat_body) else "NaN"
            toe_mean  = f"{np.mean(flat_toe):.2f}"  if len(flat_toe)  else "NaN"
            print(f"  {label:<16}  {np.mean(flat):>8.2f}  {np.median(flat):>8.2f}  "
                  f"{np.percentile(flat, 95):>8.2f}  {len(flat):>8d}"
                  f"  | {body_mean:>10}  {toe_mean:>10}")
    print(f"{'='*82}\n")

    # --- Plot ---
    means  = {k: np.nanmean(v, axis=-1) for k, v in errors.items()}
    jmeans = {k: np.nanmean(v.reshape(-1, 15), axis=0) for k, v in errors.items()}

    n_persons = len(persons)
    n_rows = n_persons + 1
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(14, 3 * n_persons + 4),
        gridspec_kw={"height_ratios": [3] * n_persons + [4]},
    )
    if n_rows == 1:
        axes = [axes]

    frames = np.arange(T)

    for row, p in enumerate(persons):
        ax = axes[row]
        for label, mean_arr in means.items():
            ev = mean_arr[:T, p]
            ax.plot(frames, ev, color=colors[label], lw=0.7, alpha=0.8,
                    label=f"{label:<16} mean={np.nanmean(ev):.1f}px")
            ax.axhline(np.nanmean(ev), color=colors[label], lw=1.2, ls="--", alpha=0.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean 2D error (px)", fontsize=8)
        ax.set_title(f"Person {p} — mean 2D joint error vs GT over time", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    axes[n_persons - 1].set_xlabel("Frame", fontsize=8)

    # Per-joint bar chart
    ax_bar = axes[-1]
    x = np.arange(15)
    n_methods = len(jmeans)
    w = 0.8 / max(n_methods, 1)

    for i, (label, jmean) in enumerate(jmeans.items()):
        offset = (i - n_methods / 2 + 0.5) * w
        ax_bar.bar(x + offset, jmean, w, color=colors[label], alpha=0.82, label=label)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(JOINT_NAMES, rotation=40, ha="right", fontsize=7)
    ax_bar.set_ylabel("Mean 2D error (px)", fontsize=8)
    ax_bar.set_title(
        "Per-joint mean 2D error vs GT  (all persons & frames)\n"
        "RTMW uses COCO-Wholebody 133 — includes toe joints",
        fontsize=9,
    )
    ax_bar.legend(fontsize=8, loc="upper right")
    ax_bar.grid(axis="y", alpha=0.3)

    method_labels = " | ".join(f"{l} ({c})" for l, c in colors.items())
    fig.suptitle(
        f"{seq} — 2D skeleton detection quality vs GT projected\n{method_labels}",
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_path = out_dir / f"{seq}_rtmw_2d_scatter_x{bbox_scale}lgbb.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close()
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global SEQ

    parser = argparse.ArgumentParser(
        description="RTMW (Wholebody) 2D detection quality vs SAM3D and SMPLestX"
    )
    parser.add_argument(
        "--step",
        choices=["1", "2", "scatter", "all"],
        default="all",
        help=(
            "1=RTMW extract  |  2=GT 2D projection  |  "
            "scatter=visualize  |  all=1+2+scatter (default)"
        ),
    )
    parser.add_argument(
        "--seq", default="ARG_CRO_220001",
        choices=ALL_SEQS + ["all"],
        help="Sequence to process",
    )
    parser.add_argument(
        "--persons", type=int, nargs="+", default=None,
        help="Person indices to include in scatter plot",
    )
    parser.add_argument(
        "--mode", default="balanced",
        choices=["lightweight", "balanced", "performance"],
        help="RTMW model size: lightweight (fast) | balanced (default) | performance (best)",
    )
    parser.add_argument(
        "--bbox-scale", type=float, default=1.25,
        help="Expand each bbox by this factor before HRNet inference. "
             "Wholebody models want ~1.25; try 1.0-1.5. (default: 1.25)",
    )
    args = parser.parse_args()

    SEQ = args.seq

    if args.seq == "all":
        seqs = ALL_SEQS
    else:
        seqs = [args.seq]
    
    for seq in seqs:
        SEQ = seq
        out_dir = OUT_DIR / SEQ
        out_dir.mkdir(parents=True, exist_ok=True)
        # out_dir = out_dir / f"{seq}"
        # SEQ = seq
        print(f"\n{'#'*60}")
        print(f"  Processing sequence: {seq}")
        print(f"{'#'*60}\n")

        cam_path = DATA_ROOT / "cameras" / f"{SEQ}.npz"
        if not cam_path.exists():
            print(f"Skipping {seq} — no camera file")
            continue
        cam = dict(np.load(cam_path))

        if args.step in ("2", "all"):
            gt_path = out_dir / f"{SEQ}_gt_joints.npy"
            if not gt_path.exists():
                print(f"Skipping {seq} step 2 — no gt_joints.npy")
                continue
            step2_gt_2d(cam, out_dir)

        if args.step in ("1", "all"):
            boxes_path = DATA_ROOT / "boxes" / f"{SEQ}.npy"
            video_path = DATA_ROOT / "videos" / f"{SEQ}.mp4"
            if not boxes_path.exists():
                print(f"Skipping {seq} step 1 — no boxes.npy")
                continue
            if not video_path.exists():
                print(f"Skipping {seq} step 1 — no video")
                continue
            boxes_out = np.load(boxes_path)
            step1_rtmw(cam, video_path, boxes_out, out_dir, mode=args.mode, bbox_scale=args.bbox_scale)

        if args.step in ("scatter", "all"):
            gt2d_path = out_dir / f"{SEQ}_gt_2d_15.npy"
            if not gt2d_path.exists():
                print(f"Skipping {seq} scatter — no gt_2d_15.npy")
                continue
            step_scatter(SEQ, out_dir, args.persons, bbox_scale=args.bbox_scale)

if __name__ == "__main__":
    main()
