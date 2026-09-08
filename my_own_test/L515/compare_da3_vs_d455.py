"""
compare_da3_vs_d455.py — at each MANUALLY ANNOTATED joint, compare DA3 depth vs D455 sensor depth.

Input keypoints now come from CVAT (keypoints.csv produced by cvat_skeleton_to_xy.py),
so there is no detector confidence — instead each joint carries a COCO visibility flag:
    2 = visible, 1 = occluded, 0 = not labelled (coords are 0,0 and always dropped)

D455 depth is uint16 millimetres with 0 = no measurement (masked out).
DA3 depth is metric metres (or raw). Reports raw metric error AND affine-aligned
error/correlation (scale-free), pooled over all joints and frames, plus a per-joint
breakdown and an implied-focal diagnostic.

Assumes RGB and depth are pixel-aligned. Reads DA3 at the joint pixel scaled into DA3's
map resolution; reads D455 at the joint pixel directly.

  python compare_da3_vs_d455.py \
      --keypoints my_own_test/D455/keypoints.csv \
      --da3       my_own_test/D455/da3_depth/da3_depth.npz \
      --d455      my_own_test/D455/Depth_Frames \
      --min-vis 2 --win 1 --reduce p25 --max-spread 0.30
"""
import argparse
import csv
import os
from collections import defaultdict, OrderedDict
from pathlib import Path

import numpy as np

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# COCO-WholeBody foot keypoints, indices 17-22
FEET6 = [
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]

COCO23 = COCO17 + FEET6

# SMPL-15 (WorldPose evaluation set). Order matches the eval table so that
# joint_idx here == joint index in the 3D evaluation output.
SMPL15 = [
    "nose",
    "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
    "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]


# ---------------------------------------------------------------- keypoint I/O

def load_keypoints(path, names_fallback=COCO23):
    """
    Return (frames, joint_names) where
        frames : OrderedDict  frame_stem -> list of (person_id, (J,3) array of x,y,flag)
    'flag' is CVAT visibility (0/1/2) for CSV input, or detector confidence for legacy npz.
    Frame keys are stems (no extension) so they match DA3's npz keys.
    """
    ext = Path(path).suffix.lower()

    if ext == ".csv":
        rows = defaultdict(lambda: defaultdict(dict))   # stem -> pid -> idx -> (x,y,v,name)
        names = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                stem = Path(r["image"]).stem            # color_00240.png -> color_00240
                pid = int(r["person_id"])
                idx = int(r["joint_idx"])
                rows[stem][pid][idx] = (float(r["x"]), float(r["y"]), int(r["v"]))
                names[idx] = r["joint_name"]
        joint_names = [names[i] for i in sorted(names)] if names else list(names_fallback)
        frames = OrderedDict()
        for stem in sorted(rows):
            people = []
            for pid in sorted(rows[stem]):
                jn = len(joint_names)
                arr = np.zeros((jn, 3), np.float64)
                for i in range(jn):
                    arr[i] = rows[stem][pid].get(i, (0.0, 0.0, 0))
                people.append((pid, arr))
            frames[stem] = people
        return frames, joint_names

    if ext == ".npz":
        # legacy HRNet joints2d.npz : stem -> (J,3) x,y,conf
        z = np.load(path)
        frames = OrderedDict()
        for k in sorted(z.files):
            frames[Path(k).stem] = [(0, np.asarray(z[k], np.float64))]
        jn = len(next(iter(frames.values()))[0][1])
        return frames, list(names_fallback)[:jn]

    if ext == ".npy":
        raise SystemExit(
            "keypoints.npy has no frame names, so it cannot be matched to depth files.\n"
            "Use keypoints.csv instead (it carries the 'image' column)."
        )

    raise SystemExit(f"unsupported keypoints file: {ext}")


# ---------------------------------------------------------------- depth sampling

def sample(dmap, x, y, W, H, win, positive_only, reduce="median", max_spread=None):
    """
    Sample a depth map around (x,y). Returns (value, spread) or (nan, nan).

    reduce:
      median - middle of the valid window
      min    - nearest surface in the window
      p25    - 25th percentile; biased toward the FOREGROUND, which is what you
               want on a thin limb where part of the window lands on the wall behind.
    max_spread:
      if the valid depths in the window span more than this (same units as the map),
      the window straddles a depth discontinuity and the sample is rejected.
    """
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = max(0, cx - win), min(W, cx + win + 1)
    y0, y1 = max(0, cy - win), min(H, cy + win + 1)
    if x1 <= x0 or y1 <= y0:
        return np.nan, np.nan

    v = dmap[y0:y1, x0:x1].ravel().astype(np.float64)
    v = v[np.isfinite(v)]
    if positive_only:
        v = v[v > 0]
    if v.size == 0:
        return np.nan, np.nan

    spread = float(v.max() - v.min())
    if max_spread is not None and spread > max_spread:
        return np.nan, spread

    if reduce == "min":
        val = float(v.min())
    elif reduce == "p25":
        val = float(np.percentile(v, 25))
    else:
        val = float(np.median(v))
    return val, spread


def affine(pred, gt):
    m = np.isfinite(pred) & np.isfinite(gt)
    if m.sum() < 3:
        return None
    A = np.stack([pred[m], np.ones(m.sum())], 1)
    a, b = np.linalg.lstsq(A, gt[m], rcond=None)[0]
    return float(a), float(b)


def safe_corr(a, b):
    """Pearson r, but nan instead of a divide-by-zero warning when either side is flat."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def find_depth_file(folder, stem):
    """color_00240 -> depth_00240.npy, with a few fallbacks."""
    folder = Path(folder)
    cands = [
        folder / f"{stem.replace('color', 'depth')}.npy",
        folder / f"depth_{stem.split('_')[-1]}.npy",
        folder / f"{stem}.npy",
        folder / f"{stem.replace('color', 'depth')}.png",
        folder / f"depth_{stem.split('_')[-1]}.png",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def read_depth(path):
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float64)
    import cv2
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise SystemExit(f"could not read {path}")
    return d.astype(np.float64)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True,
                    help="keypoints.csv from cvat_skeleton_to_xy.py (or legacy joints2d.npz)")
    ap.add_argument("--da3", required=True, help="da3_depth.npz")
    ap.add_argument("--d455", required=True, help="folder of depth_*.npy (uint16 mm)")
    ap.add_argument("--min-vis", type=int, default=1,
                    help="minimum visibility flag to use a joint. 1 = include occluded, "
                         "2 = clearly-visible only. Occluded joints sit behind another "
                         "body part, so the sensor measures the OCCLUDER, not the joint.")
    ap.add_argument("--win", type=int, default=1, help="sampling half-window in px")
    ap.add_argument("--reduce", choices=["median", "min", "p25"], default="p25",
                    help="how to collapse the window (p25 favours foreground)")
    ap.add_argument("--max-spread", type=float, default=0.30,
                    help="reject a sample if D455 depths in the window span more than this "
                         "many metres (i.e. the window crosses a depth edge). 0 disables.")
    ap.add_argument("--depth-scale", type=float, default=0.001,
                    help="D455 units -> metres (mm = 0.001)")
    ap.add_argument("--per-joint", action="store_true", help="print per-joint breakdown")
    ap.add_argument("--dump", default=None, help="optional CSV of every paired sample")
    args = ap.parse_args()

    frames, joint_names = load_keypoints(args.keypoints)
    DA = np.load(args.da3)
    max_spread = None if args.max_spread <= 0 else args.max_spread

    zp_all, zg_all, jname_all, frame_all = [], [], [], []
    per_frame = []
    n_dropped_vis = n_dropped_spread = n_dropped_hole = 0

    for stem, people in frames.items():
        if stem not in DA.files:
            print(f"  [skip] no DA3 map for {stem}")
            continue
        dp = DA[stem]
        Hd, Wd = dp.shape[:2]

        d455_path = find_depth_file(args.d455, stem)
        if d455_path is None:
            print(f"  [skip] no D455 depth for {stem}")
            continue
        dg = read_depth(d455_path)
        Hf, Wf = dg.shape[:2]
        sx, sy = Wd / Wf, Hd / Hf

        zp, zg = [], []
        for pid, kp in people:
            for j in range(len(kp)):
                x, y, flag = kp[j]
                if flag < args.min_vis:
                    n_dropped_vis += 1
                    continue

                # D455 first: reject on sensor holes / depth edges
                zdg, spread_g = sample(
                    dg, x, y, Wf, Hf, args.win, positive_only=True,
                    reduce=args.reduce,
                    max_spread=(max_spread / args.depth_scale) if max_spread else None,
                )
                if not np.isfinite(zdg):
                    if np.isfinite(spread_g):
                        n_dropped_spread += 1
                    else:
                        n_dropped_hole += 1
                    continue

                zdp, _ = sample(dp, x * sx, y * sy, Wd, Hd, args.win,
                                positive_only=False, reduce=args.reduce)
                if not np.isfinite(zdp):
                    continue

                zp.append(zdp)
                zg.append(zdg * args.depth_scale)
                jname_all.append(joint_names[j] if j < len(joint_names) else f"kp_{j}")
                frame_all.append(stem)

        if len(zp) >= 3:
            a_zp, a_zg = np.array(zp), np.array(zg)
            fit = affine(a_zp, a_zg)
            if fit:
                a, b = fit
                res = a * a_zp + b - a_zg
                rr = safe_corr(a_zp, a_zg)
                per_frame.append((stem, len(zp), rr,
                                  float(np.sqrt(np.mean(res ** 2))),
                                  float(a_zg.max() - a_zg.min())))
        zp_all += zp
        zg_all += zg

    zp = np.array(zp_all)
    zg = np.array(zg_all)

    print(f"\ndropped: {n_dropped_vis} below --min-vis, {n_dropped_hole} D455 holes, "
          f"{n_dropped_spread} depth-edge windows")
    if zp.size < 3:
        print("not enough paired samples — check alignment / visibility / paths")
        return

    print(f"paired joint samples: {zp.size} over {len(per_frame)} frames")
    print(f"D455 range: {zg.min():.2f}-{zg.max():.2f} m   DA3 range: {zp.min():.3f}-{zp.max():.3f}")

    raw = zp - zg
    print(f"\nRAW error (DA3 - D455): mean {raw.mean():+.3f}, "
          f"MAE {np.abs(raw).mean():.3f}, RMSE {np.sqrt((raw ** 2).mean()):.3f}  "
          f"(metres, only meaningful if DA3 was saved metric)")

    a, b = affine(zp, zg)
    res = a * zp + b - zg
    r = safe_corr(zp, zg)
    print(f"AFFINE-aligned (a={a:.4f}, b={b:+.4f}): RMSE {np.sqrt((res ** 2).mean()):.3f} m, "
          f"Pearson r {r:.3f}")

    # ---- within-frame structure -------------------------------------------
    # The pooled r above is inflated by the subject walking toward the camera:
    # it mostly measures "DA3 noticed he got closer". Removing each frame's mean
    # depth from both sides leaves ONLY the body's internal depth structure --
    # which joint is nearer than which -- and that is what a 3D lifting pipeline
    # actually depends on.
    fa = np.array(frame_all)
    cp, cg = [], []
    for stem in np.unique(fa):
        m = fa == stem
        if m.sum() < 3:
            continue
        cp.append(a * zp[m] + b - (a * zp[m] + b).mean())
        cg.append(zg[m] - zg[m].mean())
    if cp:
        cp = np.concatenate(cp)
        cg = np.concatenate(cg)
        r_in = safe_corr(cp, cg)
        rmse_in = float(np.sqrt(((cp - cg) ** 2).mean()))
        print(f"\nWITHIN-FRAME structure (per-frame mean removed):")
        print(f"  centred RMSE {rmse_in:.3f} m, Pearson r {r_in:.3f}   "
              f"[GT body depth spread {np.abs(cg).max()*2:.2f} m]")
        if not np.isnan(r_in):
            print("  -> " + (
                "DA3 recovers relative joint depth within the body." if r_in > 0.6 else
                "DA3 gets the subject's distance roughly right but NOT the body's internal "
                "depth structure. Pooled r above is mostly the walk toward the camera."
                if r_in < 0.3 else
                "DA3 partially recovers within-body depth ordering."))

    print("\nreading:")
    print(f"  r={r:.2f} -> " + (
        "DA3 depth ordering matches the sensor well." if r > 0.7 else
        "DA3 depth only weakly tracks the sensor." if r > 0.3 else
        "DA3 depth barely correlates with real depth."))
    if abs(a - 1.0) > 0.05:
        print(f"  scale a={a:.3f} -> DA3 is off by {1/a:.3f}x. If you passed --focal F to "
              f"d455_da3.py, the focal that would have made it metric is F*{a:.3f}.")
    if abs(b) > 0.10:
        print(f"  offset b={b:+.3f} m is large; a pure scale error should give b~0. "
              f"Non-zero b hints at affine (disparity-like) rather than metric depth.")

    if args.per_joint and jname_all:
        print("\nper-joint (affine-aligned residual):")
        jn = np.array(jname_all)
        order = [n for n in joint_names if n in set(jn)]
        print(f"  {'joint':<16}{'n':>4}{'rmse_m':>9}{'bias_m':>9}")
        for name in order:
            m = jn == name
            if m.sum() == 0:
                continue
            rr = res[m]
            print(f"  {name:<16}{m.sum():>4}{np.sqrt((rr**2).mean()):>9.3f}{rr.mean():>+9.3f}")

    if per_frame:
        rs = np.array([p[2] for p in per_frame], float)
        good = rs[np.isfinite(rs)]
        if good.size:
            print(f"\nper-frame r: mean {good.mean():.3f}, min {good.min():.3f}, "
                  f"max {good.max():.3f}  ({rs.size - good.size} undefined)")
        else:
            print("\nper-frame r: all undefined (no depth variation within a frame)")
        print(f"  {'frame':<20}{'n':>4}{'r':>8}{'rmse_m':>9}{'gt_spread':>11}")
        for name, n, rr, rm, sp in per_frame:
            rtxt = "  n/a " if np.isnan(rr) else f"{rr:>8.3f}"
            print(f"  {name:<20}{n:>4}{rtxt}{rm:>9.3f}{sp:>11.2f}")
        spreads = np.array([p[4] for p in per_frame])
        if spreads.mean() < 0.5:
            print(f"  note: mean within-frame GT depth spread is only {spreads.mean():.2f} m, "
                  f"so per-frame r is dominated by noise. Trust the WITHIN-FRAME block above.")

    if args.dump:
        with open(args.dump, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "joint", "da3", "d455_m", "aligned_residual_m"])
            for i in range(zp.size):
                w.writerow([frame_all[i], jname_all[i], f"{zp[i]:.6f}",
                            f"{zg[i]:.6f}", f"{res[i]:.6f}"])
        print(f"\nwrote {args.dump}")


if __name__ == "__main__":
    main()