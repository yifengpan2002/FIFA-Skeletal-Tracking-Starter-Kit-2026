"""
depth_anything_preprocess_all_sequences.py
------------------------------------------
Standalone Depth Anything V3 preprocessing for the FIFA project.

Processes all sequence folders in:
    data/images/<SEQUENCE_NAME>/*.jpg|*.png|*.jpeg

Outputs one NPZ per sequence to:
    outputs/<SEQUENCE_NAME>/depth_maps.npz

METRIC SCALE FIX
----------------
DA3METRIC depth is metric only if scaled by the *correct* focal:
    metric_depth = focal * net_output / 300        (focal = avg of fx, fy from K)
This script now reads the real per-frame focal from data/cameras/<SEQ>.npz instead
of a single hardcoded value, so the scale is correct and tracks camera zoom.
The old --focal-length is kept only as a fallback when no camera file is found.

Example:
    python depth_anything_preprocess_all_sequences.py
    python depth_anything_preprocess_all_sequences.py --sequence ARG_FRA_183303
    python depth_anything_preprocess_all_sequences.py --overwrite

Models:
    - depth-anything/DA3METRIC-LARGE         (needs focal scaling -> uses K)
    - depth-anything/DA3NESTED-GIANT-LARGE-1.1  (already metric, focal ignored)
    - depth-anything/DA3MONO-LARGE           (relative, focal ignored)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


# ============================================================
# Default configuration
# ============================================================

def _find_root():
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "images").is_dir() or (d / "data" / "cameras").is_dir():
                return d
    return Path(__file__).resolve().parent


ROOT = _find_root()
DEFAULT_IMAGES_ROOT = ROOT / "data" / "images"
DEFAULT_CAMERAS_ROOT = ROOT / "data" / "cameras"      # provides per-frame K
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"

DEFAULT_MODEL_NAME = "depth-anything/DA3METRIC-LARGE"
DEFAULT_FOCAL_LENGTH = 1800.0                          # FALLBACK only (no camera file)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Depth Anything V3 import
# ============================================================

DA3_REPO = ROOT / "Depth-Anything-3"
if DA3_REPO.exists():
    sys.path.insert(0, str(DA3_REPO))
    sys.path.insert(0, str(DA3_REPO / "src"))

from depth_anything_3.api import DepthAnything3


# ============================================================
# Model loading
# ============================================================

def load_depth_model(model_name: str, device: torch.device):
    print(f"[Depth] Loading model: {model_name}")
    model = DepthAnything3.from_pretrained(model_name)
    model = model.to(device=device)
    model.eval()
    print(f"[Depth] Loaded successfully on {device}")
    return model


# ============================================================
# Intrinsics -> per-frame focal
# ============================================================

def load_intrinsics(cameras_root: Path, sequence_name: str):
    """Return the K array from data/cameras/<seq>.npz, or None if not found."""
    cam_path = cameras_root / f"{sequence_name}.npz"
    if not cam_path.exists():
        return None
    cam = np.load(cam_path)
    if "K" not in cam.files:
        return None
    return cam["K"]                       # (T, 3, 3) or (3, 3)


def focal_from_K(K_all, frame_idx: int, fallback: float) -> float:
    """Per-frame focal = mean(fx, fy). Handles (T,3,3) or constant (3,3); clamps index."""
    if K_all is None:
        return fallback
    if K_all.ndim == 2:                   # constant intrinsics
        Kf = K_all
    else:
        Kf = K_all[frame_idx] if frame_idx < len(K_all) else K_all[-1]
    return float((Kf[0, 0] + Kf[1, 1]) / 2.0)


# ============================================================
# Single-frame inference
# ============================================================

@torch.no_grad()
def get_depth_map(bgr_image, model, model_name: str, focal_length: float | None) -> np.ndarray:
    """Run DA3 on one BGR image and return a float32 depth map (metric for DA3METRIC)."""
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)

    prediction = model.inference([pil_image])
    depth_raw = prediction.depth[0]

    # DA3METRIC needs focal scaling; NESTED is already metric; MONO is relative.
    if "METRIC" in model_name.upper() and "NESTED" not in model_name.upper():
        if focal_length is None:
            raise ValueError("focal_length must be provided for DA3METRIC models")
        depth = focal_length * depth_raw / 300.0
    else:
        depth = depth_raw

    if hasattr(depth, "cpu"):
        depth = depth.cpu().numpy()

    return depth.astype(np.float32)


# ============================================================
# Visualization helper
# ============================================================

def colorize_depth(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    dmin = np.percentile(depth[valid], 2)
    dmax = np.percentile(depth[valid], 98)
    if dmax <= dmin:
        dmax = dmin + 1.0
    normalized = np.clip((depth - dmin) / (dmax - dmin), 0, 1)
    normalized = (normalized * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)


# ============================================================
# Sequence utilities
# ============================================================

def find_sequence_dirs(images_root: Path, selected_sequences: list[str] | None = None) -> list[Path]:
    if not images_root.exists():
        raise FileNotFoundError(f"Images root not found: {images_root}")
    if selected_sequences:
        dirs = [images_root / seq for seq in selected_sequences]
    else:
        dirs = [p for p in images_root.iterdir() if p.is_dir()]
        dirs = [p for p in dirs if not p.name.lower().startswith("a_depth_test")]
    missing = [p for p in dirs if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing sequence folders:\n" + "\n".join(str(p) for p in missing))
    return sorted(dirs, key=lambda p: p.name)


def find_frame_files(sequence_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        files.extend(sequence_dir.glob(pattern))
    return sorted(files, key=lambda p: p.name)


# ============================================================
# Processing
# ============================================================

def process_sequence(sequence_dir, output_root, cameras_root, model, model_name,
                     fallback_focal, save_visualizations, overwrite, limit_frames) -> None:
    sequence_name = sequence_dir.name
    output_dir = output_root / sequence_name
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = output_dir / "depth_maps.npz"
    vis_dir = output_dir / "depth_vis"
    if save_visualizations:
        vis_dir.mkdir(parents=True, exist_ok=True)

    if npz_path.exists() and not overwrite:
        print(f"[Skip] {sequence_name}: {npz_path} already exists. Use --overwrite to regenerate.")
        return

    frame_files = find_frame_files(sequence_dir)
    if limit_frames is not None:
        frame_files = frame_files[:limit_frames]
    if not frame_files:
        print(f"[WARN] {sequence_name}: no image frames found in {sequence_dir}")
        return

    # --- per-frame focal from the provided intrinsics ---
    K_all = load_intrinsics(cameras_root, sequence_name)
    is_metric = "METRIC" in model_name.upper() and "NESTED" not in model_name.upper()

    print("=" * 80)
    print(f"[Sequence] {sequence_name}")
    print(f"  Frames : {len(frame_files)}")
    if is_metric:
        if K_all is None:
            print(f"  Focal  : NO camera file at {cameras_root / (sequence_name + '.npz')} "
                  f"-> FALLBACK constant {fallback_focal} (scale may be wrong!)")
        else:
            if K_all.ndim == 3:
                f_all = (K_all[:, 0, 0] + K_all[:, 1, 1]) / 2.0
            else:
                f_all = np.array([(K_all[0, 0] + K_all[1, 1]) / 2.0])
            print(f"  Focal  : from K  mean={f_all.mean():.1f}  "
                  f"(min {f_all.min():.1f}, max {f_all.max():.1f}) px   "
                  f"[old hardcoded value was {fallback_focal}]")
    else:
        print(f"  Focal  : not used (model is not DA3METRIC)")
    print("=" * 80)

    depth_maps: dict[str, np.ndarray] = {}

    for i, frame_path in enumerate(tqdm(frame_files, desc=f"Depth {sequence_name}")):
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            print(f"\n[WARN] Could not read: {frame_path}")
            continue

        # frame stem ("00012") is the true frame index into K; fall back to enum order
        frame_idx = int(frame_path.stem) if frame_path.stem.isdigit() else i
        focal = focal_from_K(K_all, frame_idx, fallback_focal)

        depth = get_depth_map(bgr, model, model_name, focal_length=focal)
        depth_maps[frame_path.stem] = depth

        if save_visualizations:
            colored = colorize_depth(depth)
            cv2.imwrite(str(vis_dir / f"{frame_path.stem}_depth.jpg"), colored)

    print(f"[Save] {sequence_name}: saving {len(depth_maps)} depth maps to {npz_path}")
    np.savez_compressed(npz_path, **depth_maps)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Run Depth Anything V3 for all FIFA data/images sequences.")
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--cameras-root", type=Path, default=DEFAULT_CAMERAS_ROOT,
                        help="Folder with per-sequence camera npz (provides K for the focal). "
                             "Default: data/cameras")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sequence", action="append", default=None,
                        help="Process only this sequence. Can be used multiple times.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--focal-length", type=float, default=DEFAULT_FOCAL_LENGTH,
                        help="FALLBACK focal, used only when a sequence has no camera file.")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-frames", type=int, default=None)
    args = parser.parse_args()

    print("=" * 80)
    print("Depth Anything V3 preprocessing for FIFA sequences")
    print("=" * 80)
    print(f"Images root  : {args.images_root}")
    print(f"Cameras root : {args.cameras_root}")
    print(f"Output root  : {args.output_root}")
    print(f"Model        : {args.model}")
    print(f"Device       : {DEVICE}")
    print(f"Fallback foc : {args.focal_length} (used only if a camera file is missing)")
    print("=" * 80)

    sequence_dirs = find_sequence_dirs(args.images_root, args.sequence)
    print(f"[Info] Found {len(sequence_dirs)} sequence folder(s)")

    model = load_depth_model(args.model, DEVICE)

    for sequence_dir in sequence_dirs:
        process_sequence(
            sequence_dir=sequence_dir,
            output_root=args.output_root,
            cameras_root=args.cameras_root,
            model=model,
            model_name=args.model,
            fallback_focal=args.focal_length,
            save_visualizations=not args.no_vis,
            overwrite=args.overwrite,
            limit_frames=args.limit_frames,
        )

    print("\n[Done] All requested sequences processed.")


if __name__ == "__main__":
    main()