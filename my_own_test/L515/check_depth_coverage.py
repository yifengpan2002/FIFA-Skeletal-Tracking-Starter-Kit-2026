"""
check_depth_coverage.py — scan every depth frame in a session and report how much
valid data each one actually contains.

inspect_l515.py only looks at frame 0, which is misleading: the L515's MEMS mirror
needs a moment to spin up, so early frames are often empty. This walks the whole
folder so you can see the real picture and pick annotation frames that have depth
where the subject is.

  python check_depth_coverage.py --depth 20260801-123416_depth
  python check_depth_coverage.py --depth 20260801-123416_depth --scale 0.00025 --suggest 8
"""

import argparse
import glob
from pathlib import Path

import numpy as np

L515_MIN_M, L515_MAX_M = 0.25, 9.0


def load_depth(p):
    p = Path(p)
    if p.suffix.lower() == ".npy":
        return np.load(p)
    import cv2
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


def bar(frac, width=24):
    n = int(round(frac * width))
    return "#" * n + "." * (width - n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", required=True)
    ap.add_argument("--scale", type=float, default=0.00025)
    ap.add_argument("--suggest", type=int, default=0,
                    help="recommend N frames with the best central coverage")
    ap.add_argument("--center-frac", type=float, default=0.4,
                    help="size of the central box used to judge subject coverage")
    ap.add_argument("--list-all", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.depth) / "*.npy"))
                   + glob.glob(str(Path(args.depth) / "*.png")))
    if not files:
        raise SystemExit(f"no depth files in {args.depth}")

    print(f"scanning {len(files)} frames in {Path(args.depth).name}\n")

    rows = []
    for f in files:
        d = load_depth(f)
        if d is None:
            continue
        h, w = d.shape[:2]
        cf = args.center_frac
        y0, y1 = int(h * (0.5 - cf / 2)), int(h * (0.5 + cf / 2))
        x0, x1 = int(w * (0.5 - cf / 2)), int(w * (0.5 + cf / 2))
        c = d[y0:y1, x0:x1]

        full = float((d > 0).mean())
        cen = float((c > 0).mean())
        v = d[d > 0].astype(np.float64)
        med = float(np.median(v)) * args.scale if v.size else float("nan")
        rows.append((Path(f).stem, full, cen, med, v.size))

    fulls = np.array([r[1] for r in rows])
    cens = np.array([r[2] for r in rows])

    print(f"{'frame':<16}{'whole':>8}{'centre':>9}{'med_m':>8}  coverage")
    step = 1 if (args.list_all or len(rows) <= 40) else max(1, len(rows) // 40)
    for i in range(0, len(rows), step):
        name, full, cen, med, n = rows[i]
        m = f"{med:6.2f}" if np.isfinite(med) else "   n/a"
        print(f"{name:<16}{full*100:7.1f}%{cen*100:8.1f}%{m}  {bar(full)}")
    if step > 1:
        print(f"({len(rows)} frames total, showing every {step})")

    print(f"\nwhole-frame coverage : min {fulls.min()*100:.1f}%  "
          f"median {np.median(fulls)*100:.1f}%  max {fulls.max()*100:.1f}%")
    print(f"centre-box coverage  : min {cens.min()*100:.1f}%  "
          f"median {np.median(cens)*100:.1f}%  max {cens.max()*100:.1f}%")

    dead = int((fulls < 0.01).sum())
    if dead:
        first_alive = next((i for i, r in enumerate(rows) if r[1] >= 0.01), None)
        print(f"\n{dead} frames are effectively empty (<1% coverage).")
        if first_alive is not None and first_alive > 0:
            print(f"  first usable frame is index {first_alive} ({rows[first_alive][0]}).")
            print("  -> looks like sensor warm-up; skip the leading frames.")
        else:
            print("  -> empty frames are scattered, not just at the start.")

    if np.median(fulls) < 0.05:
        print("\n!! Median coverage is very low across the whole session.")
        print("   Likely causes, in order:")
        print("   - scene is mostly beyond the L515's 9 m range (a long corridor does this)")
        print("   - dark, matte, or specular surfaces returning no signal")
        print("   - depth saved before the laser stabilised")
        print("   Whatever the cause, check that depth exists ON THE PERSON specifically;")
        print("   global coverage can be low while the subject is still measured fine.")

    if args.suggest:
        best = sorted(rows, key=lambda r: -r[2])[:args.suggest]
        best = sorted(best, key=lambda r: r[0])
        print(f"\nbest {len(best)} frames by centre coverage (annotate these):")
        for name, full, cen, med, n in best:
            m = f"{med:.2f} m" if np.isfinite(med) else "n/a"
            print(f"  {name}   centre {cen*100:5.1f}%   median {m}")
        idx = [int("".join(ch for ch in n[0] if ch.isdigit()) or 0) for n in best]
        print(f"\n  --frames {','.join(str(i) for i in idx)}")


if __name__ == "__main__":
    main()
