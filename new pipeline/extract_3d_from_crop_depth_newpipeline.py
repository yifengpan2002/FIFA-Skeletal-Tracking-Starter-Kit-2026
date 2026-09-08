"""
extract_3d_from_crop_depth.py

Run DA3 on each PLAYER CROP instead of the whole frame, then sample per-joint depth.

Why: at full-frame resolution a distant player covers ~30x15 cells of the 504x280
depth map, so all 15 joints read nearly the same depth (this is the flatness). On a
crop the player fills the whole processing resolution, so the model has room to
express within-body depth structure.

Scale handling: cropping does not change focal length, but RESIZING does. A crop of
width w rendered at W_d has effective focal f_eff = f_full * W_d / w. That is applied
per crop for the DA3METRIC conversion (metric = f_eff * raw / 300).

Because per-crop metric depth loses scene context, absolute scale is unreliable.
--anchor full  (default) fixes this: take the ROOT depth from the full-frame depth map
(data/depth/{seq}.npz, which you already have) and use the crop only for the
within-body offsets. --anchor crop trusts the crop's own metric scale instead.

Output matches the rest of the pipeline:
  data/outputs/{seq}/{seq}_skel_3d_<variant>_crop.npz   (T, N, 15, 3) [x_px, y_px, z]

  python extract_3d_from_crop_depth.py --seq ARG_CRO_220001
  python extract_3d_from_crop_depth.py --seq ARG_CRO_220001 --limit-frames 50   # quick test
  python extract_3d_from_crop_depth.py --seq ARG_CRO_220001 --reduce median --anchor crop
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import shutil
from PIL import Image
from tqdm import tqdm


def _find_root():
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "outputs").is_dir() or (d / "data" / "depth").is_dir():
                return d
    return Path(__file__).resolve().parent


REPO       = _find_root()
DATA_ROOT  = REPO / "data"
OUTPUTS    = DATA_ROOT / "outputs"
DEPTH_DIR  = DATA_ROOT / "depth"
BOX_DIR    = DATA_ROOT / "boxes"
IMAGE_DIR  = DATA_ROOT / "images"
VIDEO_DIR  = DATA_ROOT / "videos"
CAMERA_DIR = DATA_ROOT / "cameras"
DEFAULT_PIPELINE_ROOT = REPO / "new pipeline"

DA3_REPO = REPO / "Depth-Anything-3"
if DA3_REPO.exists():
    sys.path.insert(0, str(DA3_REPO))
    sys.path.insert(0, str(DA3_REPO / "src"))

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]
RHIP, LHIP = 7, 8


# ---------------------------------------------------------------------------
def load_boxes(seq):
    for name in (f"{seq}_boxes.npy", f"{seq}.npy"):
        p = BOX_DIR / name
        if p.exists():
            return np.load(p)
    return None


def load_K(seq):
    p = CAMERA_DIR / f"{seq}.npz"
    if not p.exists():
        return None
    c = np.load(p)
    return c["K"] if "K" in c.files else None


def focal_at(K_all, t):
    if K_all is None:
        return None
    Kf = K_all if K_all.ndim == 2 else K_all[min(t, len(K_all) - 1)]
    return float(Kf[0, 0]), float(Kf[1, 1])


class FrameSource:
    """Serve frame t from data/images/{seq}/ or data/videos/{seq}.mp4."""
    def __init__(self, seq):
        self.files = None
        self.cap = None
        d = IMAGE_DIR / seq
        if d.is_dir():
            self.files = sorted(p for p in d.iterdir()
                                if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self.files:
            v = VIDEO_DIR / f"{seq}.mp4"
            if v.exists():
                self.cap = cv2.VideoCapture(str(v))
        if self.files is None and self.cap is None:
            raise SystemExit(f"no frames for {seq} (need data/images/{seq}/ or data/videos/{seq}.mp4)")
        self._t = -1

    def __len__(self):
        if self.files: return len(self.files)
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frame(self, t):
        if self.files:
            return cv2.imread(str(self.files[t]))
        if t != self._t + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, img = self.cap.read()
        self._t = t
        return img if ok else None


class FullDepth:
    """Optional full-frame depth (data/depth/{seq}.npz) used to anchor the root depth."""
    def __init__(self, path):
        self.z = np.load(path)
        files = list(self.z.files)
        if len(files) == 1 and self.z[files[0]].ndim == 3:
            self.stack, self.keys = self.z[files[0]], None
            self.T = self.stack.shape[0]
        else:
            self.keys = sorted(files, key=lambda s: (0, int(s)) if s.isdigit() else (1, s))
            self.stack = None
            self.T = len(self.keys)
        f0 = self.frame(0)
        self.H, self.W = f0.shape[:2]

    def frame(self, t):
        a = self.stack[t] if self.stack is not None else self.z[self.keys[min(t, self.T - 1)]]
        a = np.asarray(a)
        return a[..., 0] if a.ndim == 3 else a


def reduce_patch(dmap, x, y, r, how):
    """Sample depth around (x,y) in depth-map pixels."""
    H, W = dmap.shape
    cx, cy = int(round(x)), int(round(y))
    if how == "point":
        if not (0 <= cx < W and 0 <= cy < H):
            return np.nan
        v = float(dmap[cy, cx])
        return v if np.isfinite(v) and v > 0 else np.nan
    x0, x1 = max(0, cx - r), min(W, cx + r + 1)
    y0, y1 = max(0, cy - r), min(H, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return np.nan
    v = dmap[y0:y1, x0:x1].ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return np.nan
    return float(np.median(v) if how == "median" else np.mean(v))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Per-player-crop DA3 depth -> 3D skeletons.")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--variant", default=None,
                    help="which 2D file to lift (default: every {seq}_skel_2d_*.npy)")
    ap.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--reduce", choices=["median", "mean", "point"], default="median")
    ap.add_argument("--patch-radius", type=int, default=6,
                    help="window half-size IN CROP depth pixels (crops are high-res, so "
                         "a bigger window than the full-frame default makes sense)")
    ap.add_argument("--pad", type=float, default=0.15, help="fractional padding around each box")
    ap.add_argument("--anchor", choices=["full", "crop"], default="full",
                    help="'full': root depth from the full-frame depth map, crop supplies only "
                         "within-body offsets (robust). 'crop': trust the crop's own metric scale.")
    ap.add_argument("--limit-frames", type=int, default=None)
    ap.add_argument("--pipeline-root", type=Path, default=DEFAULT_PIPELINE_ROOT,
                    help="Where to save new pipeline outputs. Default: <repo>/new pipeline")
    ap.add_argument("--mirror-data-outputs", action="store_true",
                    help="Also copy the generated crop npz back to data/outputs/<seq>/ for compatibility with before_submission. Off by default.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing files inside the new pipeline folder. Default: skip existing outputs.")
    args = ap.parse_args()

    seq = args.seq
    seq_dir = OUTPUTS / seq
    boxes = load_boxes(seq)
    if boxes is None:
        raise SystemExit(f"no boxes for {seq} in {BOX_DIR}")
    K_all = load_K(seq)
    if K_all is None:
        raise SystemExit(f"no camera K for {seq} in {CAMERA_DIR}")

    pattern = f"{seq}_skel_2d_{args.variant}.npy" if args.variant else f"{seq}_skel_2d_*.npy"
    skel_files = sorted(seq_dir.glob(pattern))
    if not skel_files:
        raise SystemExit(f"no 2D files matching {pattern} in {seq_dir}")

    full_depth = None
    if args.anchor == "full":
        p = DEPTH_DIR / f"{seq}.npz"
        if not p.exists():
            raise SystemExit(f"--anchor full needs {p} (use --anchor crop to skip)")
        full_depth = FullDepth(p)

    from depth_anything_3.api import DepthAnything3
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DA3] loading {args.model} on {device}")
    model = DepthAnything3.from_pretrained(args.model).to(device).eval()
    is_metric = "METRIC" in args.model.upper() and "NESTED" not in args.model.upper()

    src = FrameSource(seq)
    T_all, N = boxes.shape[:2]
    T = min(T_all, len(src))
    if args.limit_frames:
        T = min(T, args.limit_frames)

    for skel_path in skel_files:
        skel_2d = np.load(skel_path)                       # (T,N,15,2) full-frame px
        Tu = min(T, skel_2d.shape[0])
        out = np.full((skel_2d.shape[0], N, 15, 3), np.nan, np.float32)
        n_crops = 0

        for t in tqdm(range(Tu), desc=f"{seq} {skel_path.stem[-24:]}"):
            img = src.frame(t)
            if img is None:
                continue
            Hf, Wf = img.shape[:2]
            fx, fy = focal_at(K_all, t)
            dfull = full_depth.frame(t) if full_depth is not None else None

            for n in range(N):
                b = boxes[t, n]
                if not np.isfinite(b).all():
                    continue
                kp = skel_2d[t, n]                          # (15,2) full-frame px
                if not np.isfinite(kp).any():
                    continue

                # --- crop box with padding, clipped to the frame ---
                x0, y0, x1, y1 = b
                dx, dy = (x1 - x0) * args.pad, (y1 - y0) * args.pad
                x0 = int(max(0, np.floor(x0 - dx))); y0 = int(max(0, np.floor(y0 - dy)))
                x1 = int(min(Wf, np.ceil(x1 + dx)));  y1 = int(min(Hf, np.ceil(y1 + dy)))
                w, h = x1 - x0, y1 - y0
                if w < 8 or h < 8:
                    continue
                crop = img[y0:y1, x0:x1]

                # --- DA3 on the crop ---
                pred = model.inference([Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))])
                d = pred.depth[0]
                if hasattr(d, "cpu"):
                    d = d.cpu().numpy()
                d = np.asarray(d, np.float32)
                Hd, Wd = d.shape[:2]

                if is_metric:
                    # crop does not change focal; RESIZING to (Wd,Hd) does.
                    f_eff = 0.5 * (fx * Wd / w + fy * Hd / h)
                    d = f_eff * d / 300.0

                # --- keypoints -> crop-depth pixels ---
                sx, sy = Wd / w, Hd / h
                z_crop = np.full(15, np.nan, np.float32)
                for j in range(15):
                    x, y = kp[j]
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    z_crop[j] = reduce_patch(d, (x - x0) * sx, (y - y0) * sy,
                                             args.patch_radius, args.reduce)

                if not np.isfinite(z_crop).any():
                    continue

                # --- absolute scale ---
                if args.anchor == "full" and dfull is not None:
                    # root depth from the full-frame map; crop gives only the offsets
                    fsx, fsy = full_depth.W / Wf, full_depth.H / Hf
                    hips = [j for j in (RHIP, LHIP) if np.isfinite(kp[j]).all()]
                    if not hips:
                        continue
                    zr = [reduce_patch(dfull, kp[j][0] * fsx, kp[j][1] * fsy, 2, "median")
                          for j in hips]
                    zr = [v for v in zr if np.isfinite(v)]
                    if not zr:
                        continue
                    root_full = float(np.mean(zr))
                    root_crop = np.nanmean(z_crop[[RHIP, LHIP]])
                    if not np.isfinite(root_crop):
                        root_crop = np.nanmedian(z_crop)
                    z_final = root_full + (z_crop - root_crop)
                else:
                    z_final = z_crop

                for j in range(15):
                    if np.isfinite(kp[j]).all() and np.isfinite(z_final[j]):
                        out[t, n, j] = (kp[j][0], kp[j][1], z_final[j])
                n_crops += 1

        tag = skel_path.stem.replace("skel_2d", "skel_3d")

        pipeline_root = args.pipeline_root
        if not pipeline_root.is_absolute():
            pipeline_root = REPO / pipeline_root
        crop_npz_dir = pipeline_root / "01_crop_depth" / seq / "npz"
        summary_dir = pipeline_root / "01_crop_depth" / seq / "summary"
        crop_npz_dir.mkdir(parents=True, exist_ok=True)
        summary_dir.mkdir(parents=True, exist_ok=True)

        out_path = crop_npz_dir / f"{tag}_crop.npz"
        if out_path.exists() and not args.overwrite:
            print(f"  -> SKIP existing {out_path}  (use --overwrite to replace)")
            continue

        np.savez_compressed(out_path, skel_3d=out, joint_names=np.array(JOINT_NAMES))
        spread = []
        for t in range(Tu):
            for n in range(N):
                z = out[t, n, :, 2]
                z = z[np.isfinite(z)]
                if z.size > 5:
                    spread.append(z.max() - z.min())

        summary_path = summary_dir / f"{tag}_crop_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"sequence={seq}\n")
            f.write(f"input_2d={skel_path}\n")
            f.write(f"output_npz={out_path}\n")
            f.write(f"model={args.model}\n")
            f.write(f"reduce={args.reduce}\n")
            f.write(f"anchor={args.anchor}\n")
            f.write(f"patch_radius={args.patch_radius}\n")
            f.write(f"pad={args.pad}\n")
            f.write(f"limit_frames={args.limit_frames}\n")
            f.write(f"n_crops={n_crops}\n")
            if spread:
                f.write(f"median_within_body_depth_spread_m={np.median(spread):.6f}\n")

        if args.mirror_data_outputs:
            mirror_path = seq_dir / f"{tag}_crop.npz"
            if mirror_path.exists() and not args.overwrite:
                print(f"  -> mirror exists, not overwriting: {mirror_path}")
            else:
                shutil.copy2(out_path, mirror_path)
                print(f"  -> mirrored for before_submission: {mirror_path}")

        print(f"  -> {out_path}   {n_crops} crops   "
              f"median within-body depth spread = {np.median(spread):.3f} m"
              if spread else f"  -> {out_path}   {n_crops} crops")
        print(f"     summary: {summary_path}")


if __name__ == "__main__":
    main()
