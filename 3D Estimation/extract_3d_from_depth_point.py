"""
extract_3d_from_depth_point.py  (EXACT-PIXEL variant of extract_3d_from_depth.py)

Same as the median version, but z = the depth at EXACTLY the keypoint pixel
(nearest integer, no window). Falls back to the whole-box median only if that one
pixel is invalid. --patch-radius is ignored here. Outputs are tagged
..._skel_3d_<variant>_point.npz  (select downstream with --variant rtmw_x1.25_point).

(Equivalent to the median script run with --patch-radius 0, but kept as its own file.)

----

For every sequence, take each 2D skeleton file in its output folder and add a z
coordinate sampled from that sequence's Depth Anything V3 depth map, producing a
3D skeleton. Each 2D file (2x HRNet + 2x RTMW) yields its own 3D output, written
back into the same sequence output folder.

Handles two real-world quirks of the depth files:
  * The depth .npz stores ONE array per frame (keys '00000', '00001', ...), not a
    single (T, H, W) stack. Both layouts are supported.
  * The depth maps are at DA3's own resolution (e.g. 504x280), smaller than the
    video frame. Keypoints (full-frame pixels) are scaled into depth resolution
    before sampling; the x, y written out stay in original full-frame pixels.

Per joint, z = median depth in a small window (in depth pixels) around the scaled
(x, y), with the window clipped to that player's box. Falls back to the whole-box
median if the window has no usable depth.

Layout (relative to this script):
  data/outputs/{seq}/{seq}_skel_2d_*.npy     (T, N, 15, 2)  full-frame pixels
  data/depth/{seq}.npz                        per-frame (H, W) or a (T, H, W) stack
  data/boxes/{seq}_boxes.npy                  (T, N, 4) XYXY (optional)
  data/images/{seq}/00000.jpg  or  data/videos/{seq}.mp4   (for frame size)
  ->  data/outputs/{seq}/{seq}_skel_3d_*.npz  (T, N, 15, 3)  [x, y, z]

Run:
  python extract_3d_from_depth.py
  python extract_3d_from_depth.py --seq ENG_FRA_223104
  python extract_3d_from_depth.py --patch-radius 2 --no-boxes

Depth convention: DA3 outputs depth (larger = farther). If your maps are
disparity-style (larger = closer), pass --invert-depth.
"""

import argparse
from pathlib import Path

import numpy as np
import cv2
from tqdm import tqdm

def _find_root():
    """Project root = the dir containing data/outputs (or data/depth). Search upward
    from this script and from the current working directory, so the script works no
    matter which subfolder it lives in or where you run it from."""
    from pathlib import Path as _P
    for start in (_P(__file__).resolve().parent, _P.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "outputs").is_dir() or (d / "data" / "depth").is_dir():
                return d
    return _P(__file__).resolve().parent


REPO      = _find_root()
DATA_ROOT = REPO / "data"
OUTPUTS   = DATA_ROOT / "outputs"      # data/outputs/{seq}/{seq}_skel_2d_*.npy (your hrnet/rtmw 2D + this script's 3D output)
DEPTH_DIR = DATA_ROOT / "depth"
BOX_DIR   = DATA_ROOT / "boxes"
IMAGE_DIR = DATA_ROOT / "images"
VIDEO_DIR = DATA_ROOT / "videos"

ALL_SEQS = sorted(p.name for p in OUTPUTS.iterdir() if p.is_dir()) if OUTPUTS.exists() else []

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]


# ---------------------------------------------------------------------------
# Depth volume: serves frame t whether the npz is a stack or per-frame keys
# ---------------------------------------------------------------------------
class DepthVolume:
    def __init__(self, path, key=None):
        self.z = np.load(path)
        files = list(self.z.files)

        stack_key = None
        if key and key in files:
            stack_key = key
        elif "depth" in files and self.z["depth"].ndim == 3:
            stack_key = "depth"
        elif len(files) == 1 and self.z[files[0]].ndim == 3:
            stack_key = files[0]

        if stack_key is not None:                       # single (T, H, W) stack
            self.stack = self.z[stack_key]
            self.keys = None
            self.T = self.stack.shape[0]
            self.layout = f"stack '{stack_key}'"
        else:                                           # one (H, W) array per frame
            def _order(s):
                return (0, int(s)) if s.isdigit() else (1, s)
            self.keys = sorted(files, key=_order)
            self.stack = None
            self.T = len(self.keys)
            self.layout = f"{self.T} per-frame keys"

        f0 = self.frame(0)
        self.H, self.W = f0.shape[:2]

    def frame(self, t):
        arr = self.stack[t] if self.stack is not None else self.z[self.keys[t]]
        arr = np.asarray(arr)
        if arr.ndim == 3:           # (H, W, C) -> first channel
            arr = arr[..., 0]
        return arr

    def __len__(self):
        return self.T


def load_boxes(seq):
    for name in (f"{seq}_boxes.npy", f"{seq}.npy"):
        p = BOX_DIR / name
        if p.exists():
            return np.load(p)
    return None


def frame_size(seq):
    """Return (W, H) of the source frames, or None if it can't be determined."""
    img_dir = IMAGE_DIR / seq
    if img_dir.is_dir():
        imgs = sorted(p for p in img_dir.iterdir()
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if imgs:
            im = cv2.imread(str(imgs[0]))
            if im is not None:
                return im.shape[1], im.shape[0]
    vid = VIDEO_DIR / f"{seq}.mp4"
    if vid.exists():
        cap = cv2.VideoCapture(str(vid))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w and h:
            return w, h
    return None


# ---------------------------------------------------------------------------
# Depth sampling (in depth-pixel space)
# ---------------------------------------------------------------------------
def box_to_px(box, H, W):
    """XYXY float box (already in depth coords) -> int pixel bounds clipped to map."""
    if box is None or not np.isfinite(box[0]):
        return None
    x0 = max(0, int(np.floor(box[0]))); y0 = max(0, int(np.floor(box[1])))
    x1 = min(W, int(np.ceil(box[2])));  y1 = min(H, int(np.ceil(box[3])))
    return (x0, y0, x1, y1) if (x1 > x0 and y1 > y0) else None


def _median_finite(vals, drop_nonpos):
    vals = vals[np.isfinite(vals)]
    if drop_nonpos:
        vals = vals[vals > 0]
    return float(np.median(vals)) if vals.size else np.nan


def sample_z(dmap, xd, yd, box_px, r, drop_nonpos):
    """Median depth in a (2r+1) window around depth-space (xd, yd), clipped to box."""
    H, W = dmap.shape
    cx, cy = int(round(xd)), int(round(yd))
    if box_px is None:
        bx0, by0, bx1, by1 = 0, 0, W, H
    else:
        bx0, by0, bx1, by1 = box_px
    x0 = max(bx0, cx - r); x1 = min(bx1, cx + r + 1)
    y0 = max(by0, cy - r); y1 = min(by1, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return np.nan
    return _median_finite(dmap[y0:y1, x0:x1].ravel(), drop_nonpos)


def sample_point(dmap, xd, yd, drop_nonpos):
    """Depth at exactly the keypoint pixel (nearest integer); no window, no box clip."""
    H, W = dmap.shape
    cx, cy = int(round(xd)), int(round(yd))
    if not (0 <= cx < W and 0 <= cy < H):
        return np.nan
    v = float(dmap[cy, cx])
    if not np.isfinite(v):
        return np.nan
    if drop_nonpos and v <= 0:
        return np.nan
    return v


def lift(skel_2d, boxes, dv, scale, r, drop_nonpos, invert):
    """skel_2d (T, N, 15, 2) -> (T, N, 15, 3) [x, y, z]; x,y kept in frame pixels."""
    sx, sy = scale
    T, N = skel_2d.shape[:2]
    Tu = min(T, len(dv))
    if T != len(dv):
        print(f"      note: {T} skeleton frames vs {len(dv)} depth frames -> using {Tu}")
    out = np.full((T, N, 15, 3), np.nan, dtype=np.float32)
    oob = total = 0

    for t in range(Tu):
        dmap = dv.frame(t)
        H, W = dmap.shape
        for n in range(N):
            box_px, fallback = None, np.nan
            if boxes is not None:
                b = boxes[t, n]
                if np.isfinite(b[0]):
                    bd = (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
                    box_px = box_to_px(bd, H, W)
                    if box_px:
                        fallback = _median_finite(
                            dmap[box_px[1]:box_px[3], box_px[0]:box_px[2]].ravel(),
                            drop_nonpos)
            for j in range(15):
                x, y = skel_2d[t, n, j]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                total += 1
                xd, yd = x * sx, y * sy
                if not (0 <= xd < W and 0 <= yd < H):
                    oob += 1
                z = sample_point(dmap, xd, yd, drop_nonpos)
                if not np.isfinite(z):
                    z = fallback
                if invert and np.isfinite(z):
                    z = -z
                out[t, n, j] = (x, y, z)        # original full-frame x, y

    return out, oob, total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Add per-joint depth z to 2D skeletons.")
    ap.add_argument("--seq", default="all", choices=ALL_SEQS + ["all"])
    ap.add_argument("--depth-key", default=None,
                    help="Force a stack key inside the depth .npz (default: auto-detect).")
    ap.add_argument("--patch-radius", type=int, default=2,
                    help="Half-size of the depth-sampling window per joint (depth px).")
    ap.add_argument("--invert-depth", action="store_true",
                    help="Set if depth maps are disparity-style (larger = closer).")
    ap.add_argument("--keep-nonpositive", action="store_true",
                    help="Keep zero/negative depth values instead of discarding them.")
    ap.add_argument("--no-boxes", action="store_true",
                    help="Sample at the keypoint only, without clipping to the player box.")
    args = ap.parse_args()

    seqs = ALL_SEQS if args.seq == "all" else [args.seq]
    drop_nonpos = not args.keep_nonpositive

    n_done = n_skip = 0
    for seq in tqdm(seqs, desc="sequences"):
        seq_dir = OUTPUTS / seq
        depth_path = DEPTH_DIR / f"{seq}.npz"
        if not depth_path.exists():
            print(f"[{seq}] no depth at {depth_path.name} — skipping")
            n_skip += 1
            continue

        skel_files = sorted(seq_dir.glob(f"{seq}_skel_2d_*.npy"))
        if not skel_files:
            print(f"[{seq}] no 2D skeleton files in {seq_dir} — skipping")
            n_skip += 1
            continue

        dv = DepthVolume(depth_path, args.depth_key)
        fs = frame_size(seq)
        if fs is None:
            print(f"[{seq}] cannot determine frame size (no images/ or video) — skipping")
            n_skip += 1
            continue
        W_f, H_f = fs
        scale = (dv.W / W_f, dv.H / H_f)
        boxes = None if args.no_boxes else load_boxes(seq)

        print(f"\n[{seq}] depth {dv.layout} {dv.H}x{dv.W}  frame {H_f}x{W_f}  "
              f"scale=({scale[0]:.3f},{scale[1]:.3f})  "
              f"{'with' if boxes is not None else 'no'} boxes  {len(skel_files)} 2D files")

        for skel_path in skel_files:
            skel_2d = np.load(skel_path)                         # (T, N, 15, 2)
            skel_3d, oob, total = lift(
                skel_2d, boxes, dv, scale,
                args.patch_radius, drop_nonpos, args.invert_depth,
            )

            out_path = seq_dir / (skel_path.stem.replace("skel_2d", "skel_3d") + "_point.npz")
            np.savez_compressed(out_path, skel_3d=skel_3d,
                                joint_names=np.array(JOINT_NAMES))

            oob_pct = (100.0 * oob / total) if total else 0.0
            flag = "  <-- check scaling!" if oob_pct > 20 else ""
            print(f"    {skel_path.name} -> {out_path.name}  "
                  f"({oob_pct:.1f}% joints out of depth bounds){flag}")
            n_done += 1

    print(f"\nDone. {n_done} files written, {n_skip} sequences skipped.")


if __name__ == "__main__":
    main()