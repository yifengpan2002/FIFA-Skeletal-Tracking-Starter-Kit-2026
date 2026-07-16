"""
dump_skel3d.py — print per-joint X, Y, Z from a skel_3d npz, for a few players.

By default it prints the RAW npz values: x = pixel, y = pixel, z = depth (metres).
Add --metric to back-project to metric camera (X, Y, Z) in metres using K.

  python dump_skel3d.py --seq ARG_CRO_000737 --variant rtmw_x1.25
  python dump_skel3d.py --seq ARG_CRO_000737 --variant rtmw_x1.25 --players 4 --frame 100
  python dump_skel3d.py --seq ARG_CRO_000737 --variant rtmw_x1.25 --metric
"""
import argparse
from pathlib import Path
import numpy as np

def find_root():
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "cameras").is_dir():
                return d
    return Path(__file__).resolve().parent


ROOT = find_root()
DATA = ROOT / "data"
JOINTS = ["nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
          "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot"]


def resolve_joints(names):
    """Map joint names (case-insensitive) to indices; default = all 15."""
    if not names:
        return list(range(15))
    lut = {j.lower(): i for i, j in enumerate(JOINTS)}
    idx = []
    for n in names:
        if n.lower() not in lut:
            raise SystemExit(f"Unknown joint '{n}'. Choose from: {', '.join(JOINTS)}")
        idx.append(lut[n.lower()])
    return idx


def main():
    ap = argparse.ArgumentParser(description="Dump per-joint X,Y,Z from a skel_3d npz.")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--variant", default="rtmw_x1.25")
    ap.add_argument("--frame", type=int, default=None,
                    help="Frame index (default: first frame with >= --players valid players).")
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--player", type=int, default=None, help="dump ONLY this player index")
    ap.add_argument("--joints", nargs="+", default=None,
                    help="only print these joints, e.g. --joints Rhip Lhip (default: all 15)")
    ap.add_argument("--metric", action="store_true",
                    help="Back-project [x_px, y_px, z] to metric camera (X, Y, Z) with K.")
    args = ap.parse_args()

    p = DATA / "outputs" / args.seq / f"{args.seq}_skel_3d_{args.variant}.npz"
    if not p.exists():
        raise SystemExit(f"Not found: {p}")
    skel = np.load(p)["skel_3d"]                 # (T, N, 15, 3) = [x_px, y_px, z_depth]
    T, N = skel.shape[:2]

    K_all = None
    if args.metric:
        K_all = np.load(DATA / "cameras" / f"{args.seq}.npz")["K"]

    sel = resolve_joints(args.joints)

    def valid(t):
        return [n for n in range(N) if np.isfinite(skel[t, n][sel]).all()]

    if args.frame is not None:
        t = args.frame
    elif args.player is not None:
        t = next((tt for tt in range(T) if args.player in valid(tt)), 0)
    else:
        t = next((tt for tt in range(T) if len(valid(tt)) >= args.players), 0)

    if args.player is not None:
        if args.player not in valid(t):
            raise SystemExit(f"player {args.player} not valid in frame {t}")
        players = [args.player]
    else:
        players = valid(t)[:args.players]
    mode = "metric camera (X,Y,Z) m" if args.metric else "raw: x=pixel y=pixel z=depth(m)"
    print(f"{p.name}   shape {skel.shape}")
    print(f"frame {t}   players {players}   [{mode}]\n")

    if not players:
        print(f"(no players with all-finite joints in frame {t} — try another --frame)")
        return

    for n in players:
        pts = skel[t, n].astype(float)           # (15, 3)
        if args.metric:
            K = K_all[t] if K_all.ndim == 3 else K_all
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            pts = np.stack([(x - cx) * z / fx, (y - cy) * z / fy, z], axis=1)
        h1, h2, h3 = ("X", "Y", "Z") if args.metric else ("x_px", "y_px", "z_m")
        print(f"===== player {n} =====")
        print(f"{'joint':10s} {h1:>10s} {h2:>10s} {h3:>10s}")
        for j in sel:
            print(f"{JOINTS[j]:10s} {pts[j,0]:10.3f} {pts[j,1]:10.3f} {pts[j,2]:10.3f}")
        print()


if __name__ == "__main__":
    main()
