"""
worldpose_rtmpose_eval.py

Adds RTMPose as a third 2D estimator alongside SAM3DBody and SMPLestX, using the
same per-frame bounding boxes produced by worldpose_eval --step 1.  The comparison
is purely in 2D: no 3D grounding is run.

Steps
-----
  --step 1       Run RTMPose on video frames using pre-computed boxes.
                 Saves  {seq}_skel_2d_rtmpose.npy  (T, N, 15, 2)
  --step 2       Project GT SMPL joints to 2D for all (frame, person).
                 Saves  {seq}_gt_2d_15.npy          (T, N, 15, 2)
  --step scatter Compare 2D detection quality: SAM3D vs SMPLestX vs RTMPose.
                 Saves  {seq}_rtmpose_2d_scatter.png
  --step all     Run 1, 2, then scatter (default)

Dependencies
------------
  pip install rtmlib
  (onnxruntime is pulled in automatically)

Notes
-----
* RTMPose uses COCO-17 joints; toe keypoints (our indices 13 & 14) will be NaN.
* Requires worldpose_eval --step 0 (gt_joints.npy) and --step 1
  (boxes.npy, skel_2d.npy) to have been run first.
* SMPLestX comparison requires worldpose_eval --step smpl to have been run
  (produces smplx_skel_2d_smpl_tracked.npy).
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import cv2
import torch
from tqdm import trange

REPO    = Path(__file__).parent
WP_ROOT = REPO / "worldpose"
OUT_DIR = WP_ROOT / "worldpose_eval_predictions"

ALL_SEQS = sorted(p.stem for p in (WP_ROOT / "poses").glob("*.npz"))
SEQ      = ALL_SEQS[0]   # overridden by --seq at runtime

# ---------------------------------------------------------------------------
# Joint mappings
# ---------------------------------------------------------------------------

# COCO-17 → our 15-joint format
# COCO-17:  0=Nose  1=LEye 2=REye 3=LEar 4=REar
#           5=LShoulder  6=RShoulder  7=LElbow  8=RElbow
#           9=LWrist    10=RWrist   11=LHip   12=RHip
#          13=LKnee     14=RKnee   15=LAnkle  16=RAnkle
# Our 15:  0=nose  1=Rshoulder  2=Lshoulder  3=Relbow  4=Lelbow
#          5=Rwrist  6=Lwrist  7=Rhip  8=Lhip  9=Rknee  10=Lknee
#         11=Rankle 12=Lankle 13=Rfoot 14=Lfoot
# -1 = joint not present in COCO-17 (toe) → filled with NaN
COCO17_TO_OUR15 = [0, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, -1, -1]

# SMPL 45-joint index → our 15 (shared with worldpose_eval.py)
SMPL_TO_OUR15 = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]

# Body25 (OpenPose) → our 15 (shared with worldpose_eval.py)
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]

#whole body 133-joint index → our 15 (to be filled in when we switch to Wholebody model)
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

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]

# ---------------------------------------------------------------------------
# RTMPose checkpoint (auto-downloaded and cached by rtmlib on first run)
# ---------------------------------------------------------------------------
# RTMPOSE_CKPT = (
#     "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
#     "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
# )

#for a larger model
# Change from RTMPose-m to RTMPose-x:
RTMPOSE_CKPT = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip"
)

# ---------------------------------------------------------------------------
# Helper: COCO-17 → our 15-joint format
# ---------------------------------------------------------------------------

def coco17_to_our15(kpts: np.ndarray) -> np.ndarray:
    """Map COCO-17 keypoints to our 15-joint format (toes = NaN).

    Args:
        kpts: (N, 17, 2) float32
    Returns:
        (N, 15, 2) float32, NaN where joint is absent
    """
    N = kpts.shape[0]
    out = np.full((N, 15, 2), np.nan, dtype=np.float32)
    for j15, j17 in enumerate(COCO17_TO_OUR15):
        if j17 >= 0:
            out[:, j15] = kpts[:, j17]
    return out


# ---------------------------------------------------------------------------
# Step 1 — RTMPose extraction
# ---------------------------------------------------------------------------

def step1_rtmpose(cam, video_path, boxes_out, out_dir):
    """Run RTMPose per frame using pre-computed bounding boxes.

    Args:
        cam:       dict with K (T,3,3), k (T,5), R (T,3,3), t (T,3)
        video_path: path to the sequence .mp4
        boxes_out: (T, N, 4) XYXY float — NaN where person not visible
        out_dir:   directory to save outputs

    Saves:
        {SEQ}_skel_2d_rtmpose.npy  shape (T, N, 15, 2)
    """
    # from rtmlib import RTMPose

    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # pose_estimator = RTMPose(
    #     RTMPOSE_CKPT,
    #     model_input_size=(288, 384),   # rtmlib uses (W, H); model is 256-high × 192-wide
    #     backend="onnxruntime",
    #     device=device,
    # )

    from rtmlib import Wholebody

    # Simple approach - use pre-configured mode
    wholebody = Wholebody(
        mode='balanced',  # 'lightweight', 'balanced', or 'performance'
        backend='onnxruntime',
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    # Then call it on each frame with bboxes
    keypoints, scores = wholebody(frame, bboxes=valid_boxes)
    # keypoints: (K, 133, 2) instead of (K, 17, 2)

    print(f"RTMPose loaded on {device}")

    T, N = boxes_out.shape[:2]
    skel_2d_rtm = np.full((T, N, 15, 2), np.nan, dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    for frame_idx in trange(T, desc="RTMPose extract"):
        ret, frame = cap.read()
        if not ret:
            print(f"  Video ended at frame {frame_idx}; stopping.")
            break

        valid_idx = np.where(~np.isnan(boxes_out[frame_idx, :, 0]))[0]
        if len(valid_idx) == 0:
            continue

        valid_boxes = boxes_out[frame_idx, valid_idx]   # (K, 4) xyxy

        try:
            # rtmlib RTMPose expects BGR image and (N,4) xyxy bboxes
            keypoints, scores = pose_estimator(frame, bboxes=valid_boxes)
            # keypoints: (K, 17, 2) COCO-17 image-space pixels
        except Exception as e:
            print(f"  RTMPose error frame {frame_idx}: {e}")
            continue

        kpts = np.asarray(keypoints, dtype=np.float32)   # (K, 17, 2)
        if kpts.ndim == 2:   # single-person edge case
            kpts = kpts[None]

        kpts15 = coco17_to_our15(kpts)   # (K, 15, 2)
        for k, person_idx in enumerate(valid_idx):
            skel_2d_rtm[frame_idx, person_idx] = kpts15[k]

    cap.release()

    out_path = out_dir / f"{SEQ}_skel_2d_rtmpose_large.npy"
    np.save(out_path, skel_2d_rtm)
    print(f"Saved {out_path}  shape={skel_2d_rtm.shape}")
    return skel_2d_rtm


# ---------------------------------------------------------------------------
# Step 2 — GT 2D projections
# ---------------------------------------------------------------------------

def step2_gt_2d(cam, out_dir):
    """Project precomputed GT SMPL joints to 2D.

    Uses {SEQ}_gt_joints.npy (already produced by worldpose_eval --step 0)
    so no SMPL forward pass is needed here.

    Saves:
        {SEQ}_gt_2d_15.npy  shape (T, N, 15, 2)
    """
    gt_joints_path = out_dir / f"{SEQ}_gt_joints.npy"
    if not gt_joints_path.exists():
        print(f"GT joints not found: {gt_joints_path}\nRun worldpose_eval.py --step 0 first.")
        return None

    gt_joints_all = np.load(gt_joints_path)      # (N, T_full, 45, 3)
    N_persons, T_full = gt_joints_all.shape[:2]
    T = min(cam["R"].shape[0], T_full)

    # Select our 15 joints: (N, T, 15, 3)
    gt_joints_15 = gt_joints_all[:, :T, SMPL_TO_OUR15, :]

    gt_2d = np.full((T, N_persons, 15, 2), np.nan, dtype=np.float32)

    for frame_idx in trange(T, desc="GT 2D projection"):
        R      = cam["R"][frame_idx]
        t      = cam["t"][frame_idx]
        K      = cam["K"][frame_idx]
        k_dist = cam["k"][frame_idx]
        rvec, _ = cv2.Rodrigues(R)

        for person_idx in range(N_persons):
            joints = gt_joints_15[person_idx, frame_idx]   # (15, 3)
            if np.isnan(joints).any():
                continue

            pts, _ = cv2.projectPoints(
                joints.astype(np.float64), rvec,
                t.astype(np.float64), K.astype(np.float64), k_dist.astype(np.float64),
            )
            gt_2d[frame_idx, person_idx] = pts.reshape(15, 2).astype(np.float32)

    out_path = out_dir / f"{SEQ}_gt_2d_15.npy"
    np.save(out_path, gt_2d)
    print(f"Saved {out_path}  shape={gt_2d.shape}")
    return gt_2d


# ---------------------------------------------------------------------------
# Step scatter — 2D detection quality comparison
# ---------------------------------------------------------------------------

def step_scatter(seq, out_dir, person_indices):
    """Compare 2D skeleton detection quality: SAM3D vs SMPLestX vs RTMPose.

    Top panels: mean 2D error over valid joints vs frame, one panel per person.
    Bottom panel: per-joint mean 2D error bar chart (aggregated over all
                  persons & frames).

    Saves:
        {seq}_rtmpose_2d_scatter.png
    """
    import matplotlib.pyplot as plt

    paths = {
        "gt":    out_dir / f"{seq}_gt_2d_15.npy",
        "sam":   out_dir / f"{seq}_skel_2d.npy",
        "smplx": out_dir / f"{seq}_smplx_skel_2d_smpl_tracked.npy",
        "rtm":   out_dir / f"{seq}_skel_2d_rtmpose.npy",
    }
    for name, path in paths.items():
        if not path.exists():
            print(f"File not found ({name}): {path}")
            if name == "smplx":
                print("  → Run worldpose_eval.py --step smpl first.")
            elif name == "gt":
                print("  → Run this script --step 2 first.")
            elif name == "rtm":
                print("  → Run this script --step 1 first.")
            return

    gt_2d    = np.load(paths["gt"])                              # (T, N, 15, 2)
    sam_raw  = np.load(paths["sam"])                             # (T, N, 25, 2)
    smplx_2d = np.load(paths["smplx"])                          # (T, N, 15, 2)
    rtm_2d   = np.load(paths["rtm"])                            # (T, N, 15, 2)

    # Remap SAM3D Body25 → our 15 joints
    sam_2d = sam_raw[:, :, OPENPOSE_TO_OURS, :]                  # (T, N, 15, 2)

    T = min(gt_2d.shape[0], sam_2d.shape[0], smplx_2d.shape[0], rtm_2d.shape[0])
    N = gt_2d.shape[1]
    persons = [p for p in person_indices if p < N]

    COLORS = {
        "SAM3D":    "steelblue",
        "SMPLestX": "darkorange",
        "RTMPose":  "forestgreen",
    }

    # Per-joint per-frame errors: (T, N, 15)
    def _joint_errors(det: np.ndarray) -> np.ndarray:
        """L2 error per (frame, person, joint); NaN where either det or GT is NaN."""
        diff  = det[:T] - gt_2d[:T]               # (T, N, 15, 2)
        err   = np.linalg.norm(diff, axis=-1)      # (T, N, 15)
        mask  = np.isnan(det[:T]).any(-1) | np.isnan(gt_2d[:T]).any(-1)
        err[mask] = np.nan
        return err.astype(np.float32)

    err_sam   = _joint_errors(sam_2d)
    err_smplx = _joint_errors(smplx_2d)
    err_rtm   = _joint_errors(rtm_2d)

    # --- Summary ---
    print(f"\n{'='*55}")
    print(f"  2D detection error vs GT  ({seq})  persons={persons}")
    print(f"{'='*55}")
    print(f"  {'Method':<12}  {'Mean (px)':>9}  {'Median (px)':>11}  {'N valid':>8}")
    print(f"  {'-'*52}")
    for label, err in [("SAM3D", err_sam), ("SMPLestX", err_smplx), ("RTMPose", err_rtm)]:
        flat = err[:, persons, :].ravel()   # only selected persons
        flat = flat[~np.isnan(flat)]
        print(f"  {label:<12}  {np.mean(flat):>9.2f}  {np.median(flat):>11.2f}  "
              f"{np.percentile(flat, 95):>9.2f}  {len(flat):>8d}")
    print(f"{'='*55}\n")

    # Mean over valid joints per (frame, person): (T, N)
    mean_sam   = np.nanmean(err_sam,   axis=-1)
    mean_smplx = np.nanmean(err_smplx, axis=-1)
    mean_rtm   = np.nanmean(err_rtm,   axis=-1)

    # Per-joint grand mean (over all valid frames & persons): (15,)
    jmean_sam   = np.nanmean(err_sam.reshape(-1, 15),   axis=0)
    jmean_smplx = np.nanmean(err_smplx.reshape(-1, 15), axis=0)
    jmean_rtm   = np.nanmean(err_rtm.reshape(-1, 15),   axis=0)

    n_persons = len(persons)
    n_rows    = n_persons + 1
    height_ratios = [3] * n_persons + [4]
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(14, 3 * n_persons + 4),
        gridspec_kw={"height_ratios": height_ratios},
    )
    if n_rows == 1:
        axes = [axes]

    frames = np.arange(T)

    # --- Top panels: per-person mean error over time ---
    for row, p in enumerate(persons):
        ax = axes[row]
        es = mean_sam[:T, p]
        ex = mean_smplx[:T, p]
        er = mean_rtm[:T, p]

        for err_vals, label, color in [
            (es, f"SAM3D     mean={np.nanmean(es):.1f}px",    COLORS["SAM3D"]),
            (ex, f"SMPLestX  mean={np.nanmean(ex):.1f}px",    COLORS["SMPLestX"]),
            (er, f"RTMPose   mean={np.nanmean(er):.1f}px",    COLORS["RTMPose"]),
        ]:
            ax.plot(frames, err_vals, color=color, lw=0.7, alpha=0.8, label=label)
            ax.axhline(np.nanmean(err_vals), color=color, lw=1.2, ls="--", alpha=0.5)

        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean 2D error (px)", fontsize=8)
        ax.set_title(f"Person {p} — mean 2D joint error vs GT over time", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    axes[n_persons - 1].set_xlabel("Frame", fontsize=8)

    # --- Bottom panel: per-joint bar chart ---
    ax_bar = axes[-1]
    x     = np.arange(15)
    w     = 0.27
    ax_bar.bar(x - w, jmean_sam,   w, color=COLORS["SAM3D"],    alpha=0.82, label="SAM3D")
    ax_bar.bar(x,      jmean_smplx, w, color=COLORS["SMPLestX"], alpha=0.82, label="SMPLestX")
    ax_bar.bar(x + w, jmean_rtm,   w, color=COLORS["RTMPose"],  alpha=0.82, label="RTMPose")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(JOINT_NAMES, rotation=40, ha="right", fontsize=7)
    ax_bar.set_ylabel("Mean 2D error (px)", fontsize=8)
    ax_bar.set_title(
        "Per-joint mean 2D error vs GT  (all persons & frames)\n"
        "Note: Rfoot/Lfoot are NaN for RTMPose (COCO-17 has no toe joints)",
        fontsize=9,
    )
    ax_bar.legend(fontsize=8)
    ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"{seq} — 2D skeleton detection quality vs GT projected\n"
        f"SAM3D (blue)  |  SMPLestX (orange)  |  RTMPose (green)",
        fontsize=11,
    )
    plt.tight_layout()
    out_path = out_dir / f"{seq}_rtmpose_2d_scatter_large.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global SEQ

    parser = argparse.ArgumentParser(
        description="RTMPose 2D detection quality vs SAM3D and SMPLestX"
    )
    parser.add_argument(

        
        "--step",
        choices=["1", "2", "scatter", "all"],
        default="all",
        help=(
            "1=RTMPose extract  |  2=GT 2D projection  |  "
            "scatter=visualize  |  all=1+2+scatter (default)"
        ),
    )
    parser.add_argument(
        "--seq", default="ARG_CRO_220001",
        choices=ALL_SEQS,
        help="Sequence to process",
    )
    parser.add_argument(
        "--persons", type=int, nargs="+", default=[0, 1, 2],
        help="Person indices to include in scatter plot",
    )
    args = parser.parse_args()

    SEQ = args.seq
    out_dir = OUT_DIR
    out_dir.mkdir(exist_ok=True)

    cam  = dict(np.load(WP_ROOT / "camera" / f"{SEQ}.npz"))

    if args.step in ("1", "all"):
        boxes_out  = np.load(out_dir / f"{SEQ}_boxes.npy")   # (T, N, 4)
        video_path = WP_ROOT / "video" / f"{SEQ}.mp4"
        step1_rtmpose(cam, video_path, boxes_out, out_dir)

    if args.step in ("2", "all"):
        step2_gt_2d(cam, out_dir)

    if args.step in ("scatter", "all"):
        step_scatter(SEQ, out_dir, args.persons)


if __name__ == "__main__":
    main()
