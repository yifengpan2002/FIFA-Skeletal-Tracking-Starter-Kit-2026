"""
compare_two_skel.py — print the SAME players' joints from a baseline file and a
variant file, side by side, EACH next to its own 2D pixel location.

  baseline 3D : SAM3D-style (data/skel_3d/<seq>.npy) — metric camera, OpenPose joints
  baseline 2D : provided 2D, fixed at data/skel_2d/<seq>.npy — OpenPose joints (remapped)
  variant  3D : your depth-based 3D (data/outputs/<seq>/<seq>_skel_3d_<v>.npz) [x_px,y_px,z]
  variant  2D : the variant's own x,y (stored in the npz; == your skel_2d for that variant)

Default: variant 3D is back-projected to metric camera (X,Y,Z) with K so both 3D columns
are comparable (with per-joint distance). --raw prints stored 3D values untouched.

  python compare_two_skel.py \
      --baseline data/skel_3d/ARG_CRO_000737.npy \
      --variant  data/outputs/ARG_CRO_000737/ARG_CRO_000737_skel_3d_rtmw_x1.25.npz \
      --joints Rhip Lhip
"""
import argparse
from pathlib import Path
import numpy as np

def find_root():
    """Project root = the dir containing data/cameras. Search upward from this
    script and from the current working directory, so the script works no matter
    which subfolder it lives in or where you run it from."""
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "data" / "cameras").is_dir():
                return d
    return Path(__file__).resolve().parent


def resolve_path(p):
    """Accept a path relative to the current dir OR to the project root."""
    q = Path(p)
    if q.exists():
        return q
    alt = ROOT / p
    if alt.exists():
        return alt
    raise SystemExit(f"File not found: {p}\n  (also tried: {alt})")


ROOT = find_root()
DATA = ROOT / "data"

OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]
JOINTS = ["nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
          "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot"]


def resolve_joints(names):
    if not names:
        return list(range(15))
    lut = {j.lower(): i for i, j in enumerate(JOINTS)}
    idx = []
    for n in names:
        if n.lower() not in lut:
            raise SystemExit(f"Unknown joint '{n}'. Choose from: {', '.join(JOINTS)}")
        idx.append(lut[n.lower()])
    return idx


def load_arr(path):
    path = Path(path)
    if path.suffix == ".npy":
        a = np.load(path)
    else:
        z = np.load(path)
        a = z["skel_3d"] if "skel_3d" in z.files else z[z.files[0]]
    return np.asarray(a)


def load_submission(path, seq):
    """Load one sequence (T,N,15-or-more,3) from a multi-sequence submission npz."""
    path = Path(path)
    z = np.load(path)
    if seq not in z.files:
        avail = ", ".join(z.files[:20])
        raise SystemExit(f"Sequence '{seq}' not found in {path}.\nAvailable keys: {avail}"
                         + (" ..." if len(z.files) > 20 else ""))
    a = np.asarray(z[seq])
    if a.ndim != 4 or a.shape[-1] != 3:
        raise SystemExit(f"Unexpected submission array shape for {seq}: {a.shape}")
    if a.shape[0] < a.shape[1]:          # (N,T,J,3) -> (T,N,J,3)
        a = a.transpose(1, 0, 2, 3)
    return a


def compare_submissions(args):
    """Print two submission files' joints side by side (both already metric world XYZ)."""
    if not args.seq:
        raise SystemExit("--submission/--submission2 need --seq <SEQUENCE_NAME>")
    A = to15(load_submission(resolve_path(args.submission), args.seq))
    B = to15(load_submission(resolve_path(args.submission2), args.seq))
    sel = resolve_joints(args.joints)
    T = min(A.shape[0], B.shape[0]); N = min(A.shape[1], B.shape[1])

    def valid(t):
        return [n for n in range(N)
                if np.isfinite(A[t, n][sel]).all() and np.isfinite(B[t, n][sel]).all()]

    if args.frame is not None:
        t = args.frame
    elif args.player is not None:
        t = next((tt for tt in range(T) if args.player in valid(tt)), 0)
    else:
        t = next((tt for tt in range(T) if len(valid(tt)) >= args.players), 0)
    if args.player is not None:
        if args.player not in valid(t):
            raise SystemExit(f"player {args.player} not valid in both at frame {t}")
        players = [args.player]
    else:
        players = valid(t)[:args.players]

    ha = ("A " + Path(args.submission).stem)[:24]
    hb = ("B " + Path(args.submission2).stem)[:24]
    print(f"A: {Path(args.submission).name}    B: {Path(args.submission2).name}")
    print(f"seq {args.seq}    frame {t}    players {players}    "
          f"[metric world (X,Y,Z) m, no back-projection]\n")
    if not players:
        print(f"(no player finite in both at frame {t} — try another --frame)")
        return

    for n in players:
        a = A[t, n].astype(float); b = B[t, n].astype(float)
        print(f"===== player {n} =====")
        print(f"{'joint':10s} {ha:>26s} {hb:>26s}   {'dist':>6s}")
        for j in sel:
            da = f"({a[j,0]:7.2f},{a[j,1]:7.2f},{a[j,2]:7.2f})"
            db = f"({b[j,0]:7.2f},{b[j,1]:7.2f},{b[j,2]:7.2f})"
            print(f"{JOINTS[j]:10s} {da:>26s} {db:>26s}   {np.linalg.norm(a[j]-b[j]):6.2f}")
        d = np.linalg.norm(a[sel] - b[sel], axis=1)
        print(f"{'':10s} {'':>26s} {'mean per-joint dist:':>26s}   {d.mean():6.2f}")
        print()


def to15(a):
    """(T,N,J,C) -> (T,N,15,C): remap OpenPose if >15 joints, pass through if 15."""
    J = a.shape[2]
    if J == 15:
        return a
    if J > max(OPENPOSE_TO_OURS):
        return a[:, :, OPENPOSE_TO_OURS, :]
    raise SystemExit(f"Unexpected joint count {J}; cannot map to 15.")


def fmt_xy(arr, t, n, j):
    """Format a 2D pixel (x,y) for one joint, or '-' if unavailable."""
    if arr is None or t >= arr.shape[0]:
        return "-"
    u, v = arr[t, n, j]
    return f"({u:6.0f},{v:6.0f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None, help="SAM3D-style 3D file (.npy/.npz), metric")
    ap.add_argument("--variant", default=None, help="your depth 3D file (.npz), [x_px,y_px,z]")
    ap.add_argument("--submission", default=None,
                    help="post-pipeline submission .npz (per-sequence) — compare two of these")
    ap.add_argument("--submission2", default=None,
                    help="second submission .npz to compare against --submission")
    ap.add_argument("--seq", default=None, help="sequence for K + baseline 2D (default: from --variant path)")
    ap.add_argument("--frame", type=int, default=None,
                    help="frame index (default: first frame with >= --players valid in both)")
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--player", type=int, default=None, help="show ONLY this player index")
    ap.add_argument("--joints", nargs="+", default=None,
                    help="only print these joints, e.g. --joints Rhip Lhip (default: all 15)")
    ap.add_argument("--raw", action="store_true",
                    help="print stored 3D values (variant stays x_px,y_px,z); no back-projection, no distance")
    args = ap.parse_args()

    if args.submission and args.submission2:
        compare_submissions(args)
        return
    if not (args.baseline and args.variant):
        raise SystemExit("Provide either --baseline + --variant, or --submission + --submission2")

    base = to15(load_arr(resolve_path(args.baseline)))   # (T,N,15,3) metric camera
    var_path = resolve_path(args.variant)
    var = to15(load_arr(var_path))                       # (T,N,15,3) [x_px,y_px,z]
    sel = resolve_joints(args.joints)

    seq = args.seq or var_path.parent.name

    # baseline 2D — fixed at data/skel_2d/<seq>.npy (OpenPose order -> our 15)
    base2d = None
    b2d_path = DATA / "skel_2d" / f"{seq}.npy"
    if b2d_path.exists():
        base2d = to15(np.asarray(np.load(b2d_path)))
    else:
        print(f"[note] baseline 2D not found at {b2d_path} — its column will show '-'")

    K_all = None
    if not args.raw:
        K_all = np.load(DATA / "cameras" / f"{seq}.npz")["K"]

    T = min(base.shape[0], var.shape[0])
    N = min(base.shape[1], var.shape[1])

    def valid(t):
        return [n for n in range(N)
                if np.isfinite(base[t, n][sel]).all() and np.isfinite(var[t, n][sel]).all()]

    if args.frame is not None:
        t = args.frame
    elif args.player is not None:
        t = next((tt for tt in range(T) if args.player in valid(tt)), 0)
    else:
        t = next((tt for tt in range(T) if len(valid(tt)) >= args.players), 0)

    if args.player is not None:
        if args.player not in valid(t):
            raise SystemExit(f"player {args.player} not valid in both at frame {t}")
        players = [args.player]
    else:
        players = valid(t)[:args.players]
    vhdr = "variant (X,Y,Z)" if not args.raw else "variant (x_px,y_px,z)"
    space = ("metric camera (X,Y,Z) m — variant back-projected with K"
             if not args.raw else "stored values (baseline metric; variant x_px,y_px,z)")
    print(f"baseline: {Path(args.baseline).name}  (+2D {b2d_path.name})    variant: {Path(args.variant).name}")
    print(f"frame {t}    players {players}    [{space}]\n")
    if not players:
        print(f"(no player finite in both at frame {t} — try another --frame)")
        return

    for n in players:
        b = base[t, n].astype(float)
        v = var[t, n].astype(float)
        vxy = v[:, :2].copy()                       # variant's own 2D pixels (== its skel_2d)
        if not args.raw:
            K = K_all[t] if K_all.ndim == 3 else K_all
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            v = np.stack([(x - cx) * z / fx, (y - cy) * z / fy, z], axis=1)

        print(f"===== player {n} =====")
        header = (f"{'joint':10s} {'baseline (X,Y,Z)':>26s} {'base 2D(x,y)':>15s}   "
                  f"{vhdr:>26s} {'var 2D(x,y)':>15s}")
        if not args.raw:
            header += f"   {'dist':>6s}"
        print(header)
        for j in sel:
            db = f"({b[j,0]:7.2f},{b[j,1]:7.2f},{b[j,2]:7.2f})"
            dv = f"({v[j,0]:7.2f},{v[j,1]:7.2f},{v[j,2]:7.2f})"
            b2 = fmt_xy(base2d, t, n, j)
            v2 = f"({vxy[j,0]:6.0f},{vxy[j,1]:6.0f})"
            line = f"{JOINTS[j]:10s} {db:>26s} {b2:>15s}   {dv:>26s} {v2:>15s}"
            if not args.raw:
                line += f"   {np.linalg.norm(b[j]-v[j]):6.2f}"
            print(line)
        if not args.raw:
            d = np.linalg.norm(b[sel] - v[sel], axis=1)
            print(f"{'':10s} {'':>26s} {'':>15s}   {'mean per-joint dist:':>26s} {'':>15s}   {d.mean():6.2f}")
        print()


if __name__ == "__main__":
    main()