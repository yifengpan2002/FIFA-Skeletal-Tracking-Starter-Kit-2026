"""
make_root_depth_variant.py

Create a new 3D skeleton variant by replacing every joint's DA3 z with one
player-level root depth. This avoids the "flattened on pitch" problem caused by
per-joint DA3 depth following the background/ground plane.

Input:
  data/outputs/<SEQ>/<SEQ>_skel_3d_<variant>.npz
    shape (T,N,15,3), stored as [x_pixel, y_pixel, z_depth]

Output:
  data/outputs/<SEQ>/<SEQ>_skel_3d_<variant>_rootz.npz
    same x,y, but all joints of one player/frame share a robust root z.

Usage:
  python make_root_depth_variant.py --seq ARG_CRO_225412 --variant hrnet_w32_384x288_x1.25_mean
  python make_root_depth_variant.py --sequences data/sequences_val.txt --variant hrnet_w32_384x288_x1.25_mean
"""

import argparse
from pathlib import Path
import numpy as np

RHIP, LHIP = 7, 8
ANKLES_FEET = [11, 12, 13, 14]


def find_root() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "outputs").is_dir():
                return d
    return Path.cwd()


ROOT = find_root()
DATA = ROOT / "data"


def read_sequences(path: str | None, seq: str | None) -> list[str]:
    if seq:
        return [seq]
    if not path:
        raise SystemExit("Provide either --seq or --sequences")
    p = Path(path)
    if not p.exists():
        p = ROOT / path
    with open(p) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def robust_root_depth(skel: np.ndarray, mode: str) -> np.ndarray:
    """Return root depth per frame/player: (T,N)."""
    z = skel[..., 2]  # (T,N,15)

    if mode == "hip":
        root = np.nanmedian(z[..., [RHIP, LHIP]], axis=-1)
    elif mode == "feet":
        root = np.nanmedian(z[..., ANKLES_FEET], axis=-1)
    elif mode == "all":
        root = np.nanmedian(z, axis=-1)
    else:
        raise SystemExit(f"Unknown mode {mode}")

    # Fill missing root depths with median over all available joints.
    fallback = np.nanmedian(z, axis=-1)
    root = np.where(np.isfinite(root), root, fallback)
    return root


def process_sequence(seq: str, variant: str, mode: str, suffix: str, overwrite: bool) -> None:
    seq_dir = DATA / "outputs" / seq
    in_path = seq_dir / f"{seq}_skel_3d_{variant}.npz"
    out_variant = f"{variant}_{suffix}"
    out_path = seq_dir / f"{seq}_skel_3d_{out_variant}.npz"

    if not in_path.exists():
        print(f"[MISS] {in_path}")
        return

    if out_path.exists() and not overwrite:
        print(f"[SKIP] {out_path} exists. Use --overwrite to replace.")
        return

    zfile = np.load(in_path)
    skel = np.asarray(zfile["skel_3d"]).astype(np.float32)

    root_z = robust_root_depth(skel, mode)  # (T,N)

    out = skel.copy()
    out[..., 2] = root_z[..., None]

    before_range = np.nanmedian(np.nanmax(skel[..., 2], axis=-1) - np.nanmin(skel[..., 2], axis=-1))
    after_range = np.nanmedian(np.nanmax(out[..., 2], axis=-1) - np.nanmin(out[..., 2], axis=-1))

    payload = {"skel_3d": out}
    if "joint_names" in zfile.files:
        payload["joint_names"] = zfile["joint_names"]

    np.savez_compressed(out_path, **payload)
    print(f"[OK] {seq}")
    print(f"     in : {in_path.name}")
    print(f"     out: {out_path.name}")
    print(f"     median per-player z range before={before_range:.3f}, after={after_range:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=None)
    ap.add_argument("--sequences", default=None)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--mode", choices=["hip", "feet", "all"], default="hip",
                    help="Which joints define the player-level depth. Default: hip.")
    ap.add_argument("--suffix", default="rootz")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    seqs = read_sequences(args.sequences, args.seq)
    for seq in seqs:
        process_sequence(seq, args.variant, args.mode, args.suffix, args.overwrite)


if __name__ == "__main__":
    main()
