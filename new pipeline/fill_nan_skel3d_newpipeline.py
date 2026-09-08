"""
fill_nan_skel3d_newpipeline.py

Create a new non-overwriting 3D skeleton variant by filling NaN values in a new-pipeline
skel_3d file with a fallback skel_3d file from data/outputs.

Designed for:
  new pipeline/02_rfoot_anchor/<SEQ>/npz/<SEQ>_skel_3d_<variant>.npz
falling back to:
  data/outputs/<SEQ>/<SEQ>_skel_3d_<fallback_variant>.npz

Example:
  python fill_nan_skel3d_newpipeline.py ^
    --seq ARG_CRO_220001 ^
    --stage 02_rfoot_anchor ^
    --variant hrnet_w32_384x288_x1.25_crop_rfootz ^
    --fallback-variant hrnet_w32_384x288_x1.25_mean ^
    --pipeline-root "new pipeline"

Creates:
  new pipeline/02_rfoot_anchor/<SEQ>/npz/<SEQ>_skel_3d_<variant>_filled.npz
"""

import argparse
from pathlib import Path
import numpy as np

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]


def find_root() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "outputs").is_dir():
                return d
    return Path.cwd()


ROOT = find_root()


def load_skel(path: Path) -> np.ndarray:
    z = np.load(path)
    key = "skel_3d" if "skel_3d" in z.files else z.files[0]
    return np.asarray(z[key], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--stage", default="02_rfoot_anchor")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--fallback-variant", required=True)
    ap.add_argument("--pipeline-root", default="new pipeline")
    ap.add_argument("--suffix", default="filled")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    pipeline_root = Path(args.pipeline_root)
    if not pipeline_root.is_absolute():
        pipeline_root = ROOT / pipeline_root

    in_path = pipeline_root / args.stage / args.seq / "npz" / f"{args.seq}_skel_3d_{args.variant}.npz"
    fallback_path = ROOT / "data" / "outputs" / args.seq / f"{args.seq}_skel_3d_{args.fallback_variant}.npz"

    out_variant = f"{args.variant}_{args.suffix}"
    out_path = pipeline_root / args.stage / args.seq / "npz" / f"{args.seq}_skel_3d_{out_variant}.npz"

    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")
    if not fallback_path.exists():
        raise FileNotFoundError(f"Fallback not found: {fallback_path}")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, not overwriting: {out_path}")

    a = load_skel(in_path)
    b = load_skel(fallback_path)

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: input {a.shape}, fallback {b.shape}")

    before_nan = int(np.isnan(a).sum())
    out = a.copy()

    mask = ~np.isfinite(out)
    out[mask] = b[mask]

    after_fallback_nan = int(np.isnan(out).sum())

    T, N = out.shape[:2]
    for t in range(T):
        for n in range(N):
            P = out[t, n]
            if np.isfinite(P).all():
                continue
            if np.isfinite(b[t, n]).all():
                out[t, n] = b[t, n]
                continue
            z = P[:, 2]
            finite_z = z[np.isfinite(z)]
            if finite_z.size:
                zfill = float(np.nanmedian(finite_z))
                P[~np.isfinite(P[:, 2]), 2] = zfill
            out[t, n] = P

    final_nan = int(np.isnan(out).sum())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, skel_3d=out, joint_names=np.array(JOINT_NAMES))

    midhip_bad_before = int((~np.isfinite(a[..., [7, 8], :]).all(axis=(2, 3))).sum())
    midhip_bad_after = int((~np.isfinite(out[..., [7, 8], :]).all(axis=(2, 3))).sum())

    print("[OK] wrote:", out_path)
    print("input       :", in_path)
    print("fallback    :", fallback_path)
    print("variant out :", out_variant)
    print("NaN count before          :", before_nan)
    print("NaN count after fallback  :", after_fallback_nan)
    print("NaN count final           :", final_nan)
    print("bad Rhip/Lhip slots before:", midhip_bad_before)
    print("bad Rhip/Lhip slots after :", midhip_bad_after)


if __name__ == "__main__":
    main()
