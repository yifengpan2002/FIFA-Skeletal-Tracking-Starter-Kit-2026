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

# REPO    = Path(__file__).parent
# WP_ROOT = REPO / "worldpose"
# OUT_DIR = WP_ROOT / "worldpose_eval_predictions"

# ALL_SEQS = sorted(
#     p.stem for p in (WP_ROOT / "poses").glob("*.npz")
#     if (WP_ROOT / "video" / f"{p.stem}.mp4").exists()
# )

REPO      = Path(__file__).parent
DATA_ROOT = REPO / "data"
OUT_DIR   = DATA_ROOT / "outputs"

ALL_SEQS = sorted(
    p.stem for p in (DATA_ROOT / "videos").glob("*.mp4")
)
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

# COCO-Wholebody 133 → our 15-joint format  
WHOLEBODY133_TO_OUR15 = [
    0,   # nose       ← WB nose (0)
    6,   # Rshoulder ← WB right_shoulder (6)
    5,   # Lshoulder ← WB left_shoulder (5)
    8,   # Relbow    ← WB right_elbow (8)
    7,   # Lelbow    ← WB left_elbow (7)
    10,  # Rwrist    ← WB right_wrist (10)
    9,   # Lwrist    ← WB left_wrist (9)
    12,  # Rhip      ← WB right_hip (12)
    11,  # Lhip      ← WB left_hip (11)
    14,  # Rknee     ← WB right_knee (14)
    13,  # Lknee     ← WB left_knee (13)
    16,  # Rankle    ← WB right_ankle (16)
    15,  # Lankle    ← WB left_ankle (15)
    20,  # Rfoot     ← WB right_big_toe (20)  ← TOES!
    17,  # Lfoot     ← WB left_big_toe (17)   ← TOES!
]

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
                      'hrnet_w32_coco_wholebody_256x192-853765cd_20200918.pth',
        'num_keypoints': 133, 
    },
    'hrnet_w32_384x288': {
        'input_size': (288, 384),       # (W, H)
        'heatmap_size': (72, 96),       # (W, H)
        'checkpoint': 'https://download.openmmlab.com/mmpose/top_down/hrnet/'
                      'hrnet_w32_coco_wholebody_384x288-78cacac3_20200922.pth',
        'num_keypoints': 133, 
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
# COCO-Wholebody 133 keypoint metadata (needed by flip_test in inference)
# ---------------------------------------------------------------------------
def _build_wholebody_flip_indices():
    body = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    foot = [20, 21, 22, 17, 18, 19]
    face_local = [
        16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        26,25,24,23,22,21,20,19,18,17,
        27,28,29,30,35,34,33,32,31,
        45,44,43,42,47,46,39,38,37,36,41,40,
        54,53,52,51,50,49,48,59,58,57,56,55,
        64,63,62,61,60,67,66,65,
    ]
    face = [i + 23 for i in face_local]
    lhand = list(range(112, 133))
    rhand = list(range(91, 112))
    return body + foot + face + lhand + rhand

WHOLEBODY133_FLIP_INDICES = _build_wholebody_flip_indices()

_BODY_SIGMAS = [0.026,0.025,0.025,0.035,0.035,0.079,0.079,0.072,0.072,
                0.062,0.062,0.107,0.107,0.087,0.087,0.089,0.089]
_FOOT_SIGMAS = [0.068,0.066,0.066,0.092,0.094,0.094]
_FACE_SIGMAS = [
    0.042,0.043,0.044,0.043,0.040,0.035,0.031,0.025,0.020,0.023,0.029,
    0.032,0.037,0.038,0.043,0.041,0.045,0.013,0.012,0.011,0.011,0.012,
    0.012,0.011,0.011,0.013,0.015,0.009,0.007,0.007,0.007,0.012,0.009,
    0.008,0.016,0.010,0.017,0.011,0.009,0.011,0.009,0.007,0.013,0.008,
    0.011,0.012,0.010,0.034,0.008,0.008,0.009,0.008,0.008,0.007,0.010,
    0.008,0.009,0.009,0.009,0.007,0.007,0.008,0.011,0.008,0.008,0.008,
    0.01,0.008]
_HAND_SIGMAS = [
    0.029,0.022,0.035,0.037,0.047,0.026,0.025,0.024,0.035,0.018,0.024,
    0.022,0.026,0.017,0.021,0.021,0.032,0.020,0.019,0.022,0.031] * 2

COCO_WHOLEBODY_DATASET_META = dict(
    dataset_name='coco_wholebody',
    num_keypoints=133,
    keypoint_id2name={i: f'kp_{i}' for i in range(133)},
    keypoint_name2id={f'kp_{i}': i for i in range(133)},
    upper_body_ids=[0,1,2,3,4,5,6,7,8,9,10] + list(range(23, 133)),
    lower_body_ids=[11,12,13,14,15,16,17,18,19,20,21,22],
    flip_indices=WHOLEBODY133_FLIP_INDICES,
    flip_pairs=[[i, j] for i, j in enumerate(WHOLEBODY133_FLIP_INDICES) if i < j],
    skeleton_links=[],
    sigmas=_BODY_SIGMAS + _FOOT_SIGMAS + _FACE_SIGMAS + _HAND_SIGMAS,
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
                out_channels=133,  # ← Change from 17 to 133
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

    model.dataset_meta = COCO_WHOLEBODY_DATASET_META


    print(f"Loaded ACTUAL HRNet-w32 ({tag}) on {device}")
    print(f"  Backbone : HRNet-w32")
    print(f"  Input    : {info['input_size'][0]}x{info['input_size'][1]}")
    print(f"  Keypoints: COCO-Wholebody 133")
    return model


# ---------------------------------------------------------------------------
# Helper: COCO-17 → our 15-joint format
# ---------------------------------------------------------------------------
# Lines 298-310: replace with
def wholebody133_to_our15(kpts: np.ndarray) -> np.ndarray:
    """Map COCO-Wholebody 133 keypoints to our 15-joint format.

    Args:
        kpts: (133, 2) single person, or (N, 133, 2) batched
    Returns:
        (15, 2) or (N, 15, 2)
    """
    if kpts.ndim == 2:
        return kpts[WHOLEBODY133_TO_OUR15]          # (133,2) → (15,2)
    else:
        return kpts[:, WHOLEBODY133_TO_OUR15]       # (N,133,2) → (N,15,2)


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

def step1_hrnet(video_path, boxes_out, out_dir, model, tag, bbox_scale=1):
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
        if bbox_scale != 1.0:
            valid_boxes = _scale_boxes(valid_boxes, bbox_scale)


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

                kpts15 = wholebody133_to_our15(kpts)   # (15, 2)
                skel_2d[frame_idx, person_idx] = kpts15

        except Exception as e:
            print(f"  HRNet error frame {frame_idx}: {e}")
            continue

    cap.release()

    out_path = out_dir / f"{SEQ}_skel_2d_{tag}_x{bbox_scale}.npy"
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
        "rtmw":      out_dir / f"{seq}_skel_2d_rtmw.npy",
        "hrnet256": out_dir / f"{seq}_skel_2d_hrnet_w32_256x192.npy",
        "hrnet256_lgbb": out_dir / f"{seq}_skel_2d_hrnet_w32_256x192_lgbb.npy",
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
    if gt_2d.shape[0] < gt_2d.shape[1]:
        gt_2d = gt_2d.transpose(1, 0, 2, 3)
    sam_raw  = np.load(available["sam"])        # (T, N, 25, 2)
    sam_2d   = sam_raw[:, :, OPENPOSE_TO_OURS, :]

    T = gt_2d.shape[0]
    N = gt_2d.shape[1]
    if person_indices is None:
        persons = list(range(N))
    else:
        persons = [p for p in person_indices if p < N]

    # Method definitions: (label, color, data_key, needs_remap)
    METHODS = [
        ("SAM3D",     "steelblue",     "sam",      False),
        ("SMPLestX",  "darkorange",    "smplx",    False),
        ("RTMPose",   "forestgreen",   "rtm",      False),
        ("RTMW",   "red",   "rtmw",      False),
        ("HRNet256",  "crimson",       "hrnet256", False),
        ("HRNet256_LGbb",  "yellow",       "hrnet256_lgbb", False),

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
    # print(f"\n{'='*70}")
    # print(f"  2D detection error vs GT  ({seq})  persons={persons}")
    # print(f"{'='*70}")
    # print(f"  {'Method':<12}  {'Mean (px)':>10}  {'Median (px)':>12}  {'P95 (px)':>10}  {'N valid':>9}")
    # print(f"  {'-'*69}")
    # for label, err in errors.items():
    #     flat = err[:, persons, :].ravel()
    #     flat = flat[~np.isnan(flat)]
    #     if len(flat) == 0:
    #         print(f"  {label:<12}  {'NaN':>10}  {'NaN':>12}  {'NaN':>10}  {0:>9d}")
    #     else:
    #         print(f"  {label:<12}  {np.mean(flat):>10.2f}  {np.median(flat):>12.2f}  "
    #               f"{np.percentile(flat, 95):>10.2f}  {len(flat):>9d}")
    # print(f"{'='*70}\n")

    #print version for lgbb 
    BODY_JOINTS = list(range(13))    # joints 0-12 (no toes)
    TOE_JOINTS  = [13, 14]           # Rfoot, Lfoot

    print(f"\n{'='*82}")
    print(f"  2D detection error vs GT  ({seq})  persons={persons}")
    print(f"{'='*82}")
    print(f"  {'Method':<16}  {'Mean':>8}  {'Median':>8}  {'P95':>8}  {'N valid':>8}"
          f"  | {'Body Mean':>10}  {'Toe Mean':>10}")
    print(f"  {'-'*81}")
    for label, err in errors.items():
        flat = err[:, persons, :].ravel()
        flat = flat[~np.isnan(flat)]
        # body-only (joints 0-12)
        flat_body = err[:, persons, :][:, :, BODY_JOINTS].ravel()
        flat_body = flat_body[~np.isnan(flat_body)]
        # toes only (joints 13-14)
        flat_toe = err[:, persons, :][:, :, TOE_JOINTS].ravel()
        flat_toe = flat_toe[~np.isnan(flat_toe)]
        if len(flat) == 0:
            print(f"  {label:<12}  {'NaN':>8}  {'NaN':>8}  {'NaN':>8}  {0:>8d}"
                    f"  | {'NaN':>10}  {'NaN':>10}")
        else:
            body_mean = f"{np.mean(flat_body):.2f}" if len(flat_body) else "NaN"
            toe_mean  = f"{np.mean(flat_toe):.2f}"  if len(flat_toe)  else "NaN"
            print(f"  {label:<12}  {np.mean(flat):>8.2f}  {np.median(flat):>8.2f}  "
                    f"{np.percentile(flat, 95):>8.2f}  {len(flat):>8d}"
                    f"  | {body_mean:>10}  {toe_mean:>10}")
    print(f"{'='*82}\n")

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

    out_path = out_dir / f"{seq}_HRNet_2d_scatter_wholebody_lgbb.png"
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
        "--seq", default="ARG_CRO_000737",
        choices=ALL_SEQS + ["all"],
        help="Sequence to process (or 'all' for every sequence)",
    )
    parser.add_argument(
        "--persons", type=int, nargs="*", default=None,
        help="Person indices to include in scatter plot (default: all)",
    )
    parser.add_argument(
        "--bbox-scale", type=float, default=1.25,
        help="Expand each bbox by this factor before HRNet inference. "
             "Wholebody models want ~1.25; try 1.0-1.5. (default: 1.25)",
    )
    args = parser.parse_args()

    if args.seq == "all":
        seqs = ALL_SEQS
    else:
        seqs = [args.seq]

    for seq in seqs:
        SEQ = seq
        out_dir = OUT_DIR / SEQ
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'#'*60}")
        print(f"  Processing sequence: {seq}")
        print(f"{'#'*60}\n")

        cam_path = DATA_ROOT  / "cameras" / f"{SEQ}.npz"
        if not cam_path.exists():
            print(f"Skipping {seq} — no camera file")
            continue
        cam = dict(np.load(cam_path))

        # Step 2 first — generate gt_2d from gt_joints + camera
        if args.step in ("2", "all"):
            gt_path = out_dir / f"{SEQ}_gt_joints.npy"
            if not gt_path.exists():
                print(f"Skipping {seq} step 2 — no gt_joints.npy")
                continue
            step2_gt_2d(cam, out_dir)

        # Step 1 — run HRNet on video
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

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = load_hrnet_model('hrnet_w32_384x288', device=device)
            step1_hrnet(video_path, boxes_out, out_dir, model, tag='hrnet_w32_384x288', bbox_scale=args.bbox_scale)
            del model

        # Scatter — needs both step 1 and step 2 outputs
        if args.step in ("scatter", "all"):
            gt2d_path = out_dir / f"{SEQ}_gt_2d_15.npy"
            if not gt2d_path.exists():
                print(f"Skipping {seq} scatter — no gt_2d_15.npy")
                continue
            step_scatter(SEQ, out_dir, args.persons)


if __name__ == "__main__":
    main()
