"""
make_crop_rfoot_anchor_variant.py

Use crop-DA3 depth as the within-body depth STRUCTURE, but anchor the whole player
to a reliable full-frame foot depth, e.g. Rfoot from an earlier whole-image depth
variant.

Main idea per frame/player:
    z_final[j] = z_anchor_full[Rfoot] + (z_crop[j] - z_crop[Rfoot])

So:
  - crop-DA3 decides relative body shape/depth offsets
  - full-frame Rfoot decides the absolute player distance
  - original x,y pixels stay unchanged
  - no input files are overwritten

Example:
  python make_crop_rfoot_anchor_variant.py ^
    --sequences data/sequences_val.txt ^
    --crop-variant hrnet_w32_384x288_x1.25_crop ^
    --anchor-variant hrnet_w32_384x288_x1.25_mean ^
    --joint Rfoot

Creates:
  data/outputs/<SEQ>/<SEQ>_skel_3d_hrnet_w32_384x288_x1.25_crop_rfootz.npz
"""

import argparse
from pathlib import Path
import numpy as np

JOINT_NAMES = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]
JOINT_ID = {name.lower(): i for i, name in enumerate(JOINT_NAMES)}
FALLBACK_GROUPS = {
    "feet": [13, 14],
    "hip": [7, 8],
    "median": list(range(15)),
    "none": [],
}


def find_root() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "outputs").is_dir():
                return d
    return Path.cwd()


ROOT = find_root()
DATA = ROOT / "data"
DEFAULT_PIPELINE_ROOT = ROOT / "new pipeline"


def read_sequences(seq: str | None, sequences: str | None) -> list[str]:
    if seq:
        return [seq]
    if not sequences:
        raise SystemExit("Provide either --seq or --sequences")
    p = Path(sequences)
    if not p.exists():
        p = ROOT / sequences
    with open(p, "r", encoding="utf-8") as f:
        return [s.strip() for s in f if s.strip() and not s.strip().startswith("#")]


def load_skel3d(path: Path) -> np.ndarray:
    z = np.load(path)
    key = "skel_3d" if "skel_3d" in z.files else z.files[0]
    return np.asarray(z[key], dtype=np.float32)


def choose_anchor_value(arr_z: np.ndarray, joint: int, fallback: str) -> float:
    """Return scalar z for one frame/player from z vector shape (15,)."""
    v = arr_z[joint]
    if np.isfinite(v):
        return float(v)

    ids = FALLBACK_GROUPS[fallback]
    if not ids:
        return np.nan
    vals = arr_z[ids]
    vals = vals[np.isfinite(vals)]
    return float(np.nanmedian(vals)) if vals.size else np.nan


def process_sequence(seq: str, crop_variant: str, anchor_variant: str,
                     joint: int, joint_name: str, fallback: str,
                     suffix: str, overwrite: bool, pipeline_root: Path,
                     crop_stage: str, anchor_stage: str) -> None:
    seq_dir = DATA / "outputs" / seq

    if not pipeline_root.is_absolute():
        pipeline_root = ROOT / pipeline_root

    # crop depth structure should come from new pipeline by default
    crop_path = pipeline_root / crop_stage / seq / "npz" / f"{seq}_skel_3d_{crop_variant}.npz"
    if not crop_path.exists():
        # fallback: allow old data/outputs location if user already generated it there
        fallback_crop = seq_dir / f"{seq}_skel_3d_{crop_variant}.npz"
        if fallback_crop.exists():
            crop_path = fallback_crop

    # anchor depth can come from original whole-image file in data/outputs
    anchor_path = seq_dir / f"{seq}_skel_3d_{anchor_variant}.npz"

    out_variant = f"{crop_variant}_{suffix}"
    out_dir = pipeline_root / anchor_stage / seq / "npz"
    summary_dir = pipeline_root / anchor_stage / seq / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{seq}_skel_3d_{out_variant}.npz"
    summary_path = summary_dir / f"{seq}_skel_3d_{out_variant}_summary.txt"

    if not crop_path.exists():
        print(f"[MISS crop] {crop_path}")
        return
    if not anchor_path.exists():
        print(f"[MISS anchor] {anchor_path}")
        return
    if out_path.exists() and not overwrite:
        print(f"[SKIP] exists, not overwriting: {out_path}")
        return

    crop = load_skel3d(crop_path)
    anchor = load_skel3d(anchor_path)

    if crop.shape != anchor.shape:
        raise SystemExit(f"Shape mismatch for {seq}: crop {crop.shape}, anchor {anchor.shape}")

    out = crop.copy()
    T, N = crop.shape[:2]
    missing_crop_anchor = 0
    missing_full_anchor = 0
    written_players = 0
    spreads_before = []
    spreads_after = []

    for t in range(T):
        for n in range(N):
            zc = crop[t, n, :, 2]
            za = anchor[t, n, :, 2]

            crop_ref = choose_anchor_value(zc, joint, fallback)
            full_ref = choose_anchor_value(za, joint, fallback)

            if not np.isfinite(crop_ref):
                missing_crop_anchor += 1
                out[t, n, :, 2] = np.nan
                continue
            if not np.isfinite(full_ref):
                missing_full_anchor += 1
                out[t, n, :, 2] = np.nan
                continue

            new_z = full_ref + (zc - crop_ref)
            out[t, n, :, 2] = new_z

            good_old = zc[np.isfinite(zc)]
            good_new = new_z[np.isfinite(new_z)]
            if good_old.size > 5:
                spreads_before.append(float(good_old.max() - good_old.min()))
            if good_new.size > 5:
                spreads_after.append(float(good_new.max() - good_new.min()))
            written_players += 1

    np.savez_compressed(out_path, skel_3d=out, joint_names=np.array(JOINT_NAMES))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"sequence={seq}\n")
        f.write(f"crop_input={crop_path}\n")
        f.write(f"anchor_input={anchor_path}\n")
        f.write(f"output_npz={out_path}\n")
        f.write(f"anchor_joint={joint_name}\n")
        f.write(f"anchor_index={joint}\n")
        f.write(f"fallback={fallback}\n")
        f.write(f"written_frame_player_slots={written_players}\n")
        f.write(f"missing_crop_anchor={missing_crop_anchor}\n")
        f.write(f"missing_full_anchor={missing_full_anchor}\n")
        if spreads_before:
            f.write(f"median_crop_depth_spread_before_m={np.nanmedian(spreads_before):.6f}\n")
        if spreads_after:
            f.write(f"median_crop_depth_spread_after_m={np.nanmedian(spreads_after):.6f}\n")

    print(f"[OK] {seq}")
    print(f"     crop   : {crop_path}")
    print(f"     anchor : {anchor_path}")
    print(f"     out    : {out_path}")
    print(f"     summary: {summary_path}")
    print(f"     anchor joint: {joint_name} index={joint}")
    print(f"     written frame/player slots: {written_players}")
    print(f"     missing crop anchor: {missing_crop_anchor}, missing full anchor: {missing_full_anchor}")
    if spreads_before:
        print(f"     median crop depth spread before: {np.nanmedian(spreads_before):.3f} m")
    if spreads_after:
        print(f"     median crop depth spread after : {np.nanmedian(spreads_after):.3f} m")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=None)
    ap.add_argument("--sequences", default=None)
    ap.add_argument("--crop-variant", required=True,
                    help="Variant from crop DA3, e.g. hrnet_w32_384x288_x1.25_crop")
    ap.add_argument("--anchor-variant", required=True,
                    help="Whole-frame variant used for absolute foot z, e.g. hrnet_w32_384x288_x1.25_mean")
    ap.add_argument("--joint", default="Rfoot",
                    help="Anchor joint name or index. Examples: Rfoot, Lfoot, 13, 14")
    ap.add_argument("--fallback", choices=list(FALLBACK_GROUPS.keys()), default="feet",
                    help="Fallback if the chosen anchor joint is NaN. Default: feet median.")
    ap.add_argument("--suffix", default=None,
                    help="Output suffix. Default: rfootz/lfootz/<joint>z")
    ap.add_argument("--pipeline-root", type=Path, default=DEFAULT_PIPELINE_ROOT,
                    help="Root output folder. Default: <repo>/new pipeline")
    ap.add_argument("--crop-stage", default="01_crop_depth",
                    help="Stage folder containing crop npz files")
    ap.add_argument("--anchor-stage", default="02_rfoot_anchor",
                    help="Stage folder to save anchored variants")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.joint.isdigit():
        joint = int(args.joint)
        if not 0 <= joint < len(JOINT_NAMES):
            raise SystemExit(f"Bad joint index: {joint}")
        joint_name = JOINT_NAMES[joint]
    else:
        key = args.joint.lower()
        if key not in JOINT_ID:
            raise SystemExit(f"Bad joint name: {args.joint}. Valid: {', '.join(JOINT_NAMES)}")
        joint = JOINT_ID[key]
        joint_name = JOINT_NAMES[joint]

    suffix = args.suffix
    if suffix is None:
        suffix = f"{joint_name.lower()}z"

    seqs = read_sequences(args.seq, args.sequences)
    for seq in seqs:
        process_sequence(
            seq=seq,
            crop_variant=args.crop_variant,
            anchor_variant=args.anchor_variant,
            joint=joint,
            joint_name=joint_name,
            fallback=args.fallback,
            suffix=suffix,
            overwrite=args.overwrite,
            pipeline_root=args.pipeline_root,
            crop_stage=args.crop_stage,
            anchor_stage=args.anchor_stage,
        )


if __name__ == "__main__":
    main()
