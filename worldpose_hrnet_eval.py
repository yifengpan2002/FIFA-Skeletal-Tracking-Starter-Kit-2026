"""
worldpose_hrnet_eval.py

Adds HRNet as additional 2D estimators alongside SAM3DBody, SMPLestX, and RTMPose,
using the same per-frame bounding boxes produced by worldpose_eval --step 1.

Uses ACTUAL HRNet-w32 backbone (not RTMPose!) with two input resolutions:
  - HRNet-w32 256x192
  - HRNet-w32 384x288

The model config is defined inline (no config file dependencies) to avoid
Windows long-path issues with MMPose config files.

Steps
-----
  --step 1       Run HRNet on video frames using pre-computed boxes.
                 Saves  {seq}_skel_2d_hrnet_w32_256x192.npy  (T, N, 15, 2)
                 Saves  {seq}_skel_2d_hrnet_w32_384x288.npy  (T, N, 15, 2)
  --step 2       Project GT SMPL joints to 2D for all (frame, person).
                 Saves  {seq}_gt_2d_15.npy                   (T, N, 15, 2)
  --step scatter Compare 2D detection quality across all methods.
                 Saves  {seq}_HRNet_2d_scatter.png
  --step all     Run 1, 2, then scatter (default)

Dependencies
------------
  pip install mmpose mmengine mmcv (or mmcv-lite)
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
COCO17_TO_OUR15 = [0, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, -1, -1]

# SMPL 45-joint index → our 15
SMPL_TO_OUR15 = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]

# Body25 (OpenPose) → our 15
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]

# ---------------------------------------------------------------------------
# HRNet model configurations
# ---------------------------------------------------------------------------

HRNET_MODELS = {
    'hrnet_w32_256x192': {
        'input_size': (192, 256),       # (W, H)
        'heatmap_size': (48, 64),       # (W, H)
        'checkpoint': 'https://download.openmmlab.com/mmpose/top_down/hrnet/'
                      'hrnet_w32_coco_256x192-c78dce93_20200708.pth',
    },
    'hrnet_w32_384x288': {
        'input_size': (288, 384),       # (W, H)
        'heatmap_size': (72, 96),       # (W, H)
        'checkpoint': 'https://download.openmmlab.com/mmpose/top_down/hrnet/'
                      'hrnet_w32_coco_384x288-d9f0d786_20200708.pth',
    },
}

# COCO-17 keypoint metadata (needed by inference_topdown)
COCO17_KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
]

COCO17_DATASET_META = dict(
    dataset_name='coco',
    num_keypoints=17,
    keypoint_id2name={i: n for i, n in enumerate(COCO17_KEYPOINT_NAMES)},
    keypoint_name2id={n: i for i, n in enumerate(COCO17_KEYPOINT_NAMES)},
    upper_body_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    lower_body_ids=[11, 12, 13, 14, 15, 16],
    flip_indices=[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    flip_pairs=[[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16]],
    skeleton_links=[
        [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
        [5, 11], [6, 12], [5, 6], [5, 7], [6, 8],
        [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6],
    ],
    sigmas=[
        0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
        0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
    ],
)


# ---------------------------------------------------------------------------
# Build HRNet config programmatically (avoids config file path issues)
# ---------------------------------------------------------------------------

def build_hrnet_config(input_size, heatmap_size):
    """Build a complete HRNet-w32 Config object without needing any config files.

    This bypasses Windows long-path issues with MMPose's .mim/configs directory.

    Args:
        input_size:   (W, H) tuple, e.g. (192, 256) or (288, 384)
        heatmap_size: (W, H) tuple, e.g. (48, 64) or (72, 96)

    Returns:
        mmengine.config.Config object ready for init_model()
    """
    from mmengine.config import Config

    codec = dict(
        type='MSRAHeatmap',
        input_size=input_size,
        heatmap_size=heatmap_size,
        sigma=2,
    )

    cfg_dict = dict(
        default_scope='mmpose',

        model=dict(
            type='TopdownPoseEstimator',
            data_preprocessor=dict(
                type='PoseDataPreprocessor',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
            ),
            backbone=dict(
                type='HRNet',
                in_channels=3,
                extra=dict(
                    stage1=dict(
                        num_modules=1, num_branches=1, block='BOTTLENECK',
                        num_blocks=(4,), num_channels=(64,)),
                    stage2=dict(
                        num_modules=1, num_branches=2, block='BASIC',
                        num_blocks=(4, 4), num_channels=(32, 64)),
                    stage3=dict(
                        num_modules=4, num_branches=3, block='BASIC',
                        num_blocks=(4, 4, 4), num_channels=(32, 64, 128)),
                    stage4=dict(
                        num_modules=3, num_branches=4, block='BASIC',
                        num_blocks=(4, 4, 4, 4), num_channels=(32, 64, 128, 256)),
                ),
            ),
            head=dict(
                type='HeatmapHead',
                in_channels=32,
                out_channels=17,
                deconv_out_channels=None,
                loss=dict(type='KeypointMSELoss', use_target_weight=True),
                decoder=codec,
            ),
            test_cfg=dict(
                flip_test=True,
                flip_mode='heatmap',
                shift_heatmap=True,
            ),
        ),

        # Pipeline used by inference_topdown()
        test_dataloader=dict(
            dataset=dict(
                pipeline=[
                    dict(type='LoadImage'),
                    dict(type='GetBBoxCenterScale'),
                    dict(type='TopdownAffine', input_size=input_size),
                    dict(type='PackPoseInputs'),
                ],
            ),
        ),
    )

    return Config(cfg_dict)


def load_hrnet_model(tag, device='cpu'):
    """Build and return an actual HRNet-w32 model.

    Args:
        tag:    one of 'hrnet_w32_256x192' or 'hrnet_w32_384x288'
        device: 'cpu' or 'cuda:0'

    Returns:
        model ready for inference_topdown()
    """
    from mmpose.apis import init_model

    info = HRNET_MODELS[tag]
    cfg = build_hrnet_config(info['input_size'], info['heatmap_size'])
    model = init_model(cfg, info['checkpoint'], device=device)

    # Ensure dataset_meta is set (old checkpoints may not include it)
    if not hasattr(model, 'dataset_meta') or model.dataset_meta is None:
        model.dataset_meta = COCO17_DATASET_META

    print(f"Loaded ACTUAL HRNet-w32 ({tag}) on {device}")
    print(f"  Backbone : HRNet-w32")
    print(f"  Input    : {info['input_size'][0]}x{info['input_size'][1]}")
    print(f"  Keypoints: COCO-17")
    return model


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
# Step 1 — HRNet extraction
# ---------------------------------------------------------------------------

def step1_hrnet(video_path, boxes_out, out_dir, model, tag):
    """Run actual HRNet per frame using pre-computed bounding boxes.

    Args:
        video_path: path to the sequence .mp4
        boxes_out: (T, N, 4) XYXY float — NaN where person not visible
        out_dir:   directory to save outputs
        model:     HRNet model from load_hrnet_model()
        tag:       identifier for output filename

    Saves:
        {SEQ}_skel_2d_{tag}.npy  shape (T, N, 15, 2)
    """
    from mmpose.apis import inference_topdown

    T, N = boxes_out.shape[:2]
    skel_2d = np.full((T, N, 15, 2), np.nan, dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    for frame_idx in trange(T, desc=f"{tag} extract"):
        ret, frame = cap.read()
        if not ret:
            print(f"  Video ended at frame {frame_idx}; stopping.")
            break

        valid_idx = np.where(~np.isnan(boxes_out[frame_idx, :, 0]))[0]
        if len(valid_idx) == 0:
            continue

        valid_boxes = boxes_out[frame_idx, valid_idx]   # (K, 4) xyxy

        try:
            # inference_topdown accepts (N,4) xyxy bboxes
            results = inference_topdown(model, frame, valid_boxes, bbox_format='xyxy')

            for k, person_idx in enumerate(valid_idx):
                if k >= len(results):
                    break
                result = results[k]
                # Extract keypoints from PoseDataSample
                kpts = result.pred_instances.keypoints  # (1, 17, 2) or (17, 2)
                if isinstance(kpts, torch.Tensor):
                    kpts = kpts.cpu().numpy()
                kpts = np.asarray(kpts, dtype=np.float32)
                if kpts.ndim == 3:
                    kpts = kpts[0]     # (17, 2)

                kpts15 = coco17_to_our15(kpts[None])[0]   # (15, 2)
                skel_2d[frame_idx, person_idx] = kpts15

        except Exception as e:
            print(f"  HRNet error frame {frame_idx}: {e}")
            continue

    cap.release()

    out_path = out_dir / f"{SEQ}_skel_2d_{tag}.npy"
    np.save(out_path, skel_2d)
    print(f"Saved {out_path}  shape={skel_2d.shape}")
    return skel_2d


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

    gt_joints_15 = gt_joints_all[:, :T, SMPL_TO_OUR15, :]   # (N, T, 15, 3)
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
    """Compare 2D skeleton detection quality across all available methods.

    Plots SAM3D, SMPLestX, RTMPose, HRNet-w32 256x192, HRNet-w32 384x288.
    Only methods with available .npy files are included.

    Saves:
        {seq}_HRNet_2d_scatter.png
    """
    import matplotlib.pyplot as plt

    # All possible data files
    paths = {
        "gt":       out_dir / f"{seq}_gt_2d_15.npy",
        "sam":      out_dir / f"{seq}_skel_2d.npy",
        "smplx":    out_dir / f"{seq}_smplx_skel_2d_smpl_tracked.npy",
        "rtm":      out_dir / f"{seq}_skel_2d_rtmpose.npy",
        "hrnet256": out_dir / f"{seq}_skel_2d_hrnet_w32_256x192.npy",
    }

    # Check required files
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
    gt_2d    = np.load(available["gt"])         # (T, N, 15, 2)
    sam_raw  = np.load(available["sam"])        # (T, N, 25, 2)
    sam_2d   = sam_raw[:, :, OPENPOSE_TO_OURS, :]

    T = gt_2d.shape[0]
    N = gt_2d.shape[1]
    persons = [p for p in person_indices if p < N]

    # Method definitions: (label, color, data_key, needs_remap)
    METHODS = [
        ("SAM3D",     "steelblue",     "sam",      False),
        ("SMPLestX",  "darkorange",    "smplx",    False),
        ("RTMPose",   "forestgreen",   "rtm",      False),
        ("HRNet256",  "crimson",       "hrnet256", False),
    ]

    # Compute errors for available methods
    def _joint_errors(det: np.ndarray) -> np.ndarray:
        diff = det[:T] - gt_2d[:T]
        err = np.linalg.norm(diff, axis=-1)
        mask = np.isnan(det[:T]).any(-1) | np.isnan(gt_2d[:T]).any(-1)
        err[mask] = np.nan
        return err.astype(np.float32)

    # SAM3D is always available (already loaded & remapped)
    errors = {}
    colors = {}
    det_data = {"sam": sam_2d}

    for label, color, key, _ in METHODS:
        if key == "sam":
            data = sam_2d
        elif key in available:
            data = np.load(available[key])
        else:
            continue
        errors[label] = _joint_errors(data)
        colors[label] = color

    # --- Summary ---
    print(f"\n{'='*70}")
    print(f"  2D detection error vs GT  ({seq})  persons={persons}")
    print(f"{'='*70}")
    print(f"  {'Method':<12}  {'Mean (px)':>10}  {'Median (px)':>12}  {'P95 (px)':>10}  {'N valid':>9}")
    print(f"  {'-'*69}")
    for label, err in errors.items():
        flat = err[:, persons, :].ravel()
        flat = flat[~np.isnan(flat)]
        if len(flat) == 0:
            print(f"  {label:<12}  {'NaN':>10}  {'NaN':>12}  {'NaN':>10}  {0:>9d}")
        else:
            print(f"  {label:<12}  {np.mean(flat):>10.2f}  {np.median(flat):>12.2f}  "
                  f"{np.percentile(flat, 95):>10.2f}  {len(flat):>9d}")
    print(f"{'='*70}\n")

    # Mean over valid joints per (frame, person): (T, N)
    means = {k: np.nanmean(v, axis=-1) for k, v in errors.items()}

    # Per-joint grand mean: (15,)
    jmeans = {k: np.nanmean(v.reshape(-1, 15), axis=0) for k, v in errors.items()}

    n_persons = len(persons)
    n_rows = n_persons + 1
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
        for label, mean_arr in means.items():
            ev = mean_arr[:T, p]
            c = colors[label]
            ax.plot(frames, ev, color=c, lw=0.7, alpha=0.8,
                    label=f"{label:<9} mean={np.nanmean(ev):.1f}px")
            ax.axhline(np.nanmean(ev), color=c, lw=1.2, ls="--", alpha=0.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean 2D error (px)", fontsize=8)
        ax.set_title(f"Person {p} — mean 2D joint error vs GT over time", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    axes[n_persons - 1].set_xlabel("Frame", fontsize=8)

    # --- Bottom panel: per-joint bar chart ---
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
        "Note: Rfoot/Lfoot are NaN for HRNet & RTMPose (COCO-17 has no toe joints)",
        fontsize=9,
    )
    ax_bar.legend(fontsize=8, loc="upper right")
    ax_bar.grid(axis="y", alpha=0.3)

    method_labels = " | ".join(
        f"{l} ({c})" for l, c in colors.items()
    )
    fig.suptitle(
        f"{seq} — 2D skeleton detection quality vs GT projected\n{method_labels}",
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_path = out_dir / f"{seq}_HRNet_2d_scatter.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global SEQ

    parser = argparse.ArgumentParser(
        description="HRNet 2D detection quality vs SAM3D, SMPLestX, and RTMPose"
    )
    parser.add_argument(
        "--step",
        choices=["1", "2", "scatter", "all"],
        default="all",
        help=(
            "1=HRNet extract  |  2=GT 2D projection  |  "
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

    cam = dict(np.load(WP_ROOT / "camera" / f"{SEQ}.npz"))

    if args.step in ("1", "all"):
        boxes_out  = np.load(out_dir / f"{SEQ}_boxes.npy")
        video_path = WP_ROOT / "video" / f"{SEQ}.mp4"

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # --- HRNet-w32 256x192 ---
        model = load_hrnet_model('hrnet_w32_256x192', device=device)
        step1_hrnet(video_path, boxes_out, out_dir, model, tag='hrnet_w32_256x192')
        del model

    if args.step in ("2", "all"):
        step2_gt_2d(cam, out_dir)

    if args.step in ("scatter", "all"):
        step_scatter(SEQ, out_dir, args.persons)


if __name__ == "__main__":
    main()
