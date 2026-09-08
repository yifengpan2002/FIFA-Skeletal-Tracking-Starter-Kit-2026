"""
inspect_l515.py — check an L515 capture BEFORE extracting frames or annotating.

Verifies the things that silently corrupt a depth comparison:
  * colour video resolution vs depth array resolution (alignment)
  * frame count in the AVI vs number of depth files
  * depth dtype and raw value range -> which depth scale is actually correct
  * whether you are about to sample the colorised _depth_viz video by mistake

  python inspect_l515.py --session 20260801-123416
  python inspect_l515.py --color 20260801-123416_color.avi --depth 20260801-123416_depth
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    raise SystemExit("pip install opencv-python")

# L515 hardware facts
L515_DEPTH_UNITS = 0.00025      # fixed in firmware, not configurable
L515_MIN_M, L515_MAX_M = 0.25, 9.0
L515_RGB_HFOV_DEG = 70.0
L515_DEPTH_NATIVE = (1024, 768)


def load_depth(path):
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p)
    if p.suffix.lower() in (".png", ".tif", ".tiff"):
        return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if p.suffix.lower() == ".npz":
        z = np.load(p)
        return z[z.files[0]]
    return None


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    info = {
        "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None,
                    help="session stem, e.g. 20260801-123416 (finds _color.avi and _depth/)")
    ap.add_argument("--color", default=None)
    ap.add_argument("--depth", default=None)
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root)
    if args.session:
        color = root / f"{args.session}_color.avi"
        depth = root / f"{args.session}_depth"
    else:
        color = Path(args.color) if args.color else None
        depth = Path(args.depth) if args.depth else None

    if not color or not color.exists():
        raise SystemExit(f"colour video not found: {color}")
    if not depth or not depth.is_dir():
        raise SystemExit(f"depth folder not found: {depth}")

    print("=" * 68)
    print(f"session: {color.stem.replace('_color', '')}")
    print("=" * 68)

    # ---- colour video ----
    vi = probe_video(color)
    if vi is None:
        raise SystemExit(f"could not open {color}")
    print(f"\ncolour video : {color.name}")
    print(f"  resolution : {vi['w']} x {vi['h']}")
    print(f"  fps        : {vi['fps']:.2f}")
    print(f"  frames     : {vi['n']}")

    viz = color.with_name(color.name.replace("_color", "_depth_viz"))
    if viz.exists():
        print(f"\n  note: {viz.name} also exists. That is a COLORISED PREVIEW,")
        print("        8-bit and lossy. Never sample depth from it.")

    # ---- depth folder ----
    files = sorted(
        glob.glob(str(depth / "*.npy"))
        + glob.glob(str(depth / "*.png"))
        + glob.glob(str(depth / "*.npz"))
    )
    print(f"\ndepth folder : {depth.name}")
    print(f"  files      : {len(files)}")
    if not files:
        raise SystemExit("  no depth files found (looked for .npy/.png/.npz)")
    print(f"  first/last : {Path(files[0]).name} ... {Path(files[-1]).name}")

    d = load_depth(files[0])
    if d is None:
        raise SystemExit(f"  could not read {files[0]}")
    dh, dw = d.shape[:2]
    print(f"  shape      : {dw} x {dh}")
    print(f"  dtype      : {d.dtype}")

    valid = d[d > 0].astype(np.float64)
    if valid.size == 0:
        print("  !! frame 0 has no non-zero depth at all")
    else:
        pct = np.percentile(valid, [1, 50, 99])
        print(f"  raw values : min {valid.min():.0f}  p1 {pct[0]:.0f}  "
              f"median {pct[1]:.0f}  p99 {pct[2]:.0f}  max {valid.max():.0f}")
        print(f"  coverage   : {100*valid.size/d.size:.1f}% of pixels have a reading")

    # ---- which depth scale is right ----
    print("\ndepth scale check")
    if valid.size:
        for scale, label in [(0.00025, "0.00025 (L515 firmware default)"),
                             (0.001, "0.001   (D400 default)")]:
            lo, hi = valid.min() * scale, np.percentile(valid, 99) * scale
            plausible = (lo >= L515_MIN_M * 0.5) and (hi <= L515_MAX_M * 1.2)
            mark = "PLAUSIBLE" if plausible else "implausible"
            print(f"  x {label:<32} -> {lo:6.2f} - {hi:6.2f} m   [{mark}]")
        print(f"  L515 valid range is {L515_MIN_M}-{L515_MAX_M} m, so anything outside")
        print("  that is the wrong scale. Pass the plausible one as --depth-scale.")

    # ---- alignment ----
    print("\nalignment check")
    if (dw, dh) == (vi["w"], vi["h"]):
        print(f"  OK: depth {dw}x{dh} matches colour {vi['w']}x{vi['h']}")
        print("  -> depth was aligned to colour at capture time.")
        print("  -> annotated (x,y) index the depth array directly. Good.")
    else:
        print(f"  !! MISMATCH: depth is {dw}x{dh}, colour is {vi['w']}x{vi['h']}")
        if (dw, dh) == L515_DEPTH_NATIVE:
            print("     depth is at the L515's NATIVE 1024x768, which means")
            print("     rs.align(rs.stream.color) was NOT applied at capture.")
        print("     Rescaling will NOT fix this: the colour and depth lenses sit")
        print("     at different positions, so the parallax between them varies")
        print("     with distance. You need the real alignment, which requires")
        print("     re-running capture with rs.align, or the original .bag.")
        print("     Annotating before fixing this will waste the annotation.")

    # ---- frame count ----
    print("\nframe count check")
    if len(files) == vi["n"]:
        print(f"  OK: {len(files)} depth files = {vi['n']} video frames")
    else:
        print(f"  !! {len(files)} depth files vs {vi['n']} video frames "
              f"(diff {abs(len(files)-vi['n'])})")
        print("     Frame i in the video may not be depth file i. Check whether")
        print("     the depth filenames carry their own index and match on that,")
        print("     not on position.")

    # ---- focal hint ----
    import math
    fx = (vi["w"] / 2) / math.tan(math.radians(L515_RGB_HFOV_DEG / 2))
    print(f"\nfocal estimate (nominal, from {L515_RGB_HFOV_DEG:.0f} deg RGB HFOV)")
    print(f"  at {vi['w']} px wide -> fx ~= {fx:.0f}")
    print("  this is a spec average; read the real value off the camera if you can.")

    print("\n" + "=" * 68)


if __name__ == "__main__":
    main()
