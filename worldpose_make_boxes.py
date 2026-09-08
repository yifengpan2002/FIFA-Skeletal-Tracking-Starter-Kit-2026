"""
worldpose_make_boxes.py — WorldPose has no bounding boxes, so derive them by
projecting the GT 3D joints to 2D with the cameras. Writes data/boxes/{seq}_boxes.npy
in the (T, N, 4) XYXY format your pipeline expects (NaN where a player is absent).
Player order is preserved, so it also fixes GT<->prediction correspondence.

  python worldpose_make_boxes.py \
      --gt WorldPose_Dataset/worldpose_joints/ARG_CRO_220001_gt_joints.npy \
      --cameras WorldPose_Dataset/cameras/ARG_CRO_220001.npz \
      --seq ARG_CRO_220001 --img 1920 1080 --pad 0.15
"""
import argparse, pickle
from pathlib import Path
import numpy as np


def load_cameras(path):
    path = Path(path)
    if path.suffix in (".pkl", ".pickle"):
        with open(path, "rb") as fh:
            c = pickle.load(fh)
    else:
        c = np.load(path, allow_pickle=True)
        if hasattr(c, "files"):
            c = {k: c[k] for k in c.files}
    return np.asarray(c["K"]), np.asarray(c["R"]), np.asarray(c["t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="{seq}_gt_joints.npy  (N,T,J,3) world")
    ap.add_argument("--cameras", required=True, help="camera file with K,R,t")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--img", type=int, nargs=2, metavar=("W", "H"), default=[1920, 1080])
    ap.add_argument("--pad", type=float, default=0.15, help="fractional padding around the joints")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gt = np.load(args.gt)                       # (N, T, J, 3)
    if gt.ndim != 4:
        raise SystemExit(f"expected (N,T,J,3), got {gt.shape}")
    N, T, J, _ = gt.shape
    K, R, t = load_cameras(args.cameras)        # (T,3,3),(T,3,3),(T,3)
    W, H = args.img

    boxes = np.full((T, N, 4), np.nan, np.float32)
    for f in range(T):
        Kf, Rf, tf = K[f], R[f], t[f]
        for n in range(N):
            P = gt[n, f]                        # (J,3) world
            if not np.isfinite(P).all():
                continue
            Xc = P @ Rf.T + tf                  # world -> camera
            z = Xc[:, 2]
            if np.any(z <= 1e-6):
                continue
            uv = (Xc @ Kf.T)
            u = uv[:, 0] / uv[:, 2]
            v = uv[:, 1] / uv[:, 2]
            x0, x1 = u.min(), u.max()
            y0, y1 = v.min(), v.max()
            dx, dy = (x1 - x0) * args.pad, (y1 - y0) * args.pad
            x0, x1 = max(0, x0 - dx), min(W, x1 + dx)
            y0, y1 = max(0, y0 - dy), min(H, y1 + dy)
            if x1 > x0 and y1 > y0:
                boxes[f, n] = (x0, y0, x1, y1)

    out = Path(args.out) if args.out else Path("data/boxes") / f"{args.seq}_boxes.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, boxes)
    valid = np.isfinite(boxes[..., 0]).sum()
    print(f"wrote {out}  shape {boxes.shape}  ({valid}/{T*N} player-frames visible)")


if __name__ == "__main__":
    main()
