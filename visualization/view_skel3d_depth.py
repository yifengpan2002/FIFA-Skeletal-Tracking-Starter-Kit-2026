"""
view_skel3d.py — interactive 3D view of the lifted skeletons for one frame.

Draws each player's 3D pose (back-projected from your depth npz with K) in a window
you can rotate with the mouse, so you can check whether each pose makes sense — NOT
reprojected onto the image, just the raw 3D.

By default players are root-centered and spread along X so they don't overlap (best
for inspecting pose SHAPE — rotate to a side view to see depth / flatness). Use
--absolute to draw them at their true camera-space positions instead. Optionally
overlay the SAM3D baseline with --baseline.

  python view_skel3d.py --variant data/outputs/<seq>/<seq>_skel_3d_rtmw_x1.25.npz
  python view_skel3d.py --variant ... --baseline data/skel_3d/<seq>.npy
  python view_skel3d.py --variant ... --frame 0 --players 4
  python view_skel3d.py --variant ... --absolute
  python view_skel3d.py --variant ... --save view.png    # save PNG instead of a window
  python view_skel3d.py --submission output/submission_full.npz --seq ARG_CRO_000737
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
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
         (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (11, 13), (8, 10), (10, 12), (12, 14)]
RHIP, LHIP = 7, 8


def load_submission(path, seq):
    """Load one sequence from a multi-sequence submission NPZ.

    Challenge submissions store each sequence under its sequence name and usually
    use shape (N, T, J, 3). This viewer uses (T, N, J, 3), so transpose here.
    """
    path = Path(path)
    z = np.load(path)
    if seq not in z.files:
        available = ", ".join(z.files[:20])
        raise SystemExit(
            f"Sequence '{seq}' not found in {path}.\n"
            f"Available keys: {available}" + (" ..." if len(z.files) > 20 else "")
        )
    a = np.asarray(z[seq])
    if a.ndim != 4 or a.shape[-1] != 3:
        raise SystemExit(f"Unexpected submission array shape for {seq}: {a.shape}")

    # before_submission.py writes (N, T, J, 3). Detect this from the first two axes.
    # In football data, frames are normally far more numerous than players.
    if a.shape[0] < a.shape[1]:
        a = a.transpose(1, 0, 2, 3)
    return a


def load_arr(path):
    path = Path(path)
    if path.suffix == ".npy":
        a = np.load(path)
    else:
        z = np.load(path)
        a = z["skel_3d"] if "skel_3d" in z.files else z[z.files[0]]
    return np.asarray(a)


def to15(a):
    J = a.shape[2]
    if J == 15:
        return a
    if J > max(OPENPOSE_TO_OURS):
        return a[:, :, OPENPOSE_TO_OURS, :]
    raise SystemExit(f"Unexpected joint count {J}; cannot map to 15.")


def backproject(skel, K):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x, y, z = skel[..., 0], skel[..., 1], skel[..., 2]
    return np.stack([(x - cx) * z / fx, (y - cy) * z / fy, z], axis=-1)


def draw_skel(ax, P, color, label=None, lw=1.6):
    for a, b in EDGES:
        ax.plot([P[a, 0], P[b, 0]], [P[a, 1], P[b, 1]], [P[a, 2], P[b, 2]], c=color, lw=lw)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=color, s=18, label=label)


def set_equal_xy(ax):
    """Equal scale on X and Y only (keeps the pixel skeleton undistorted); Z left as-is."""
    xs, ys = ax.get_xlim3d(), ax.get_ylim3d()
    r = max(xs[1] - xs[0], ys[1] - ys[0]) / 2
    cx, cy = np.mean(xs), np.mean(ys)
    ax.set_xlim3d(cx - r, cx + r); ax.set_ylim3d(cy - r, cy + r)


def set_equal(ax):
    xs, ys, zs = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    r = max(xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]) / 2
    cx, cy, cz = np.mean(xs), np.mean(ys), np.mean(zs)
    ax.set_xlim3d(cx - r, cx + r); ax.set_ylim3d(cy - r, cy + r); ax.set_zlim3d(cz - r, cz + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--submission", default=None, help="multi-sequence submission .npz")
    ap.add_argument("--submission2", default=None,
                    help="second submission .npz to overlay in the same window "
                         "(e.g. original pipeline vs your variant), same --seq")
    ap.add_argument("--baseline", default=None, help="optional SAM3D file (.npy/.npz) to overlay")
    ap.add_argument("--seq", default=None, help="sequence for K (default: from --variant path)")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--players", type=int, default=1, help="how many players to draw (default 1)")
    ap.add_argument("--player", type=int, default=None, help="draw ONLY this player index")
    ap.add_argument("--baseline-only", dest="baseline_only", action="store_true",
                    help="draw ONLY the baseline 3D (SAM3D); --variant not needed")
    ap.add_argument("--no-backproject", dest="no_backproject", action="store_true",
                    help="treat --variant as already-metric (X,Y,Z); skip back-projection")
    ap.add_argument("--image-space", dest="image_space", action="store_true",
                    help="draw the stored x_px,y_px,z directly (NO back-projection) so the "
                         "skeleton shape is visible; x,y are pixels, z is depth")
    ap.add_argument("--exact", action="store_true",
                    help="draw the EXACT stored coordinates (no root-centering, no axis flip) "
                         "so the plot matches the printed numbers 1:1; axes labeled X/Y/Z (world)")
    ap.add_argument("--absolute", action="store_true",
                    help="draw at true camera-space positions instead of root-centered side-by-side")
    ap.add_argument("--elev", type=float, default=None,
                    help="camera elevation (deg). Pass the same value to two windows to lock the same angle.")
    ap.add_argument("--azim", type=float, default=None,
                    help="camera azimuth (deg).")
    ap.add_argument("--roll", type=float, default=None,
                    help="camera roll (deg). Requires matplotlib >= 3.6.")
    ap.add_argument("--xlim", type=float, nargs=2, metavar=("MIN","MAX"), default=None,
                    help="lock the X axis range (metres). Pass the same to two windows to match framing.")
    ap.add_argument("--ylim", type=float, nargs=2, metavar=("MIN","MAX"), default=None)
    ap.add_argument("--zlim", type=float, nargs=2, metavar=("MIN","MAX"), default=None)
    ap.add_argument("--save", default=None, help="save PNG instead of opening a window")
    args = ap.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    base_label = "SAM3D"
    if args.baseline_only:
        if not args.baseline:
            raise SystemExit("--baseline-only needs --baseline <SAM3D file>")
        bpath = resolve_path(args.baseline)
        var = to15(load_arr(bpath))          # draw the baseline as the (already-metric) skeleton
        seq = args.seq or bpath.parent.name
        metric_var = True                    # SAM3D is already metric -> no back-projection
        base = None
        var_color, var_label = "tab:blue", "SAM3D"
    elif args.submission:
        if not args.seq:
            raise SystemExit("--submission requires --seq <SEQUENCE_NAME>")
        sub_path = resolve_path(args.submission)
        seq = args.seq
        var = to15(load_submission(sub_path, seq))
        if args.submission2:
            base = to15(load_submission(resolve_path(args.submission2), seq))
            var_label = Path(args.submission).stem
            base_label = Path(args.submission2).stem
        else:
            base = to15(load_arr(resolve_path(args.baseline))) if args.baseline else None
            var_label = "submission"
        metric_var = True                    # submission is already world-space XYZ
        var_color = "tab:red"
    else:
        if not args.variant:
            raise SystemExit("Provide --variant, --submission, or --baseline-only")
        var_path = resolve_path(args.variant)
        var = to15(load_arr(var_path))
        seq = args.seq or var_path.parent.name
        base = to15(load_arr(resolve_path(args.baseline))) if args.baseline else None
        metric_var = args.no_backproject     # variant is pixels+depth unless told otherwise
        var_color, var_label = "tab:red", "variant"

    K_all = np.load(DATA / "cameras" / f"{seq}.npz")["K"]

    t = args.frame
    K = K_all[t] if K_all.ndim == 3 else K_all
    N = var.shape[1]
    if args.player is not None:
        if args.player >= N or not np.isfinite(var[t, args.player]).all():
            raise SystemExit(f"Player {args.player} is not valid in frame {t}. Try another --frame or --player.")
        players = [args.player]
    else:
        players = [n for n in range(N) if np.isfinite(var[t, n]).all()][:args.players]
    if not players:
        raise SystemExit(f"No valid players in frame {t}. Try another --frame.")

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    gap = 130 if args.image_space else 1.6  # spacing between players (px or m)

    def disp(P, k):
        P = P.copy()
        if args.exact:
            return P                       # exact stored values: no centering, no flip
        if not args.absolute:
            P = P - (P[RHIP] + P[LHIP]) / 2.0
            P[:, 0] += k * gap
        P[:, 1] = -P[:, 1]   # Y up for viewing
        return P

    for k, n in enumerate(players):
        raw = var[t, n]
        if args.image_space:
            cam = np.asarray(raw, float)          # [x_px, y_px, z] drawn directly
        else:
            cam = raw if metric_var else backproject(raw, K)
        vP = disp(cam, k)
        draw_skel(ax, vP, var_color, label=var_label if k == 0 else None)
        if (base is not None and t < base.shape[0] and n < base.shape[1]
                and np.isfinite(base[t, n]).all()):
            draw_skel(ax, disp(base[t, n], k), "tab:blue", label=base_label if k == 0 else None)
        ax.text(vP[0, 0], vP[0, 1], vP[0, 2], f" p{n}", color="k", fontsize=8)

    if args.image_space:
        ax.set_xlabel("x (px)"); ax.set_ylabel("y up (px)"); ax.set_zlabel("z depth (m)")
    elif args.exact:
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    mode = ("image-space x,y,z (no back-projection)" if args.image_space
            else "EXACT stored world XYZ (matches printout)" if args.exact
            else "absolute camera positions" if args.absolute
            else "root-centered, spread along X")
    ax.set_title(f"{seq}  frame {t}  ({len(players)} players, {mode})  "
                 f"{var_label}=" + ("blue" if args.baseline_only else "red")
                 + (f"  blue={base_label}" if base is not None else ""))
    ax.legend()
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    if args.image_space:
        set_equal_xy(ax)     # keep the pixel skeleton shape; let z (depth) auto-scale
    else:
        set_equal(ax)

    if args.xlim is not None: ax.set_xlim3d(*args.xlim)
    if args.ylim is not None: ax.set_ylim3d(*args.ylim)
    if args.zlim is not None: ax.set_zlim3d(*args.zlim)
    if any(v is not None for v in (args.elev, args.azim, args.roll)):
        kw = {}
        if args.elev is not None: kw["elev"] = args.elev
        if args.azim is not None: kw["azim"] = args.azim
        if args.roll is not None: kw["roll"] = args.roll     # matplotlib >= 3.6
        try:
            ax.view_init(**kw)
        except TypeError:
            kw.pop("roll", None)
            ax.view_init(**kw)
            print("[note] matplotlib < 3.6 — --roll ignored.")
        roll_str = f", roll={getattr(ax, 'roll', 0):.1f}" if hasattr(ax, "roll") else ""
        print(f"view_init set to elev={ax.elev:.1f}, azim={ax.azim:.1f}{roll_str}")

    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved {args.save}")
    else:
        print("Opening interactive 3D window — drag to rotate, scroll to zoom. Close to exit.")
        xl, yl, zl = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
        print(f"axis limits (copy for the other window): "
              f"--xlim {xl[0]:.2f} {xl[1]:.2f} --ylim {yl[0]:.2f} {yl[1]:.2f} --zlim {zl[0]:.2f} {zl[1]:.2f}")
        print("tip: rotate to the angle you like, read elevation/azimuth/roll from the bottom-right of the window, "
              "then re-run both viewers with --elev/--azim/--roll to lock the same view.")
        plt.show()


if __name__ == "__main__":
    main()