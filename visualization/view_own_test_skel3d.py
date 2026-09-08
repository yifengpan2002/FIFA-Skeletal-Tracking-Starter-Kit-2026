"""
Interactive 3D overlay for the manually annotated D455/L515 test captures.

It back-projects the annotated 2D joints twice:
  * GT:  sensor depth sampled at the joint pixel
  * DA3: Depth-Anything-3 depth sampled at the same image ray

The two skeletons are drawn in one Matplotlib 3D window. Drag to rotate, scroll to
zoom, or pass --elev/--azim/--roll to lock a repeatable view.

Examples:
  python visualization/view_own_test_skel3d.py --camera D455 --frame color_00153
  python visualization/view_own_test_skel3d.py --camera L515 --session 20260801-123538 --frame color_00087
  python visualization/view_own_test_skel3d.py --camera D455 --index 0 --align-da3 affine --absolute
  python visualization/view_own_test_skel3d.py --list
"""

import argparse
import csv
import math
from collections import defaultdict, OrderedDict
from pathlib import Path

import numpy as np


SMPL15 = [
    "nose",
    "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
    "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]

EDGES = [
    (0, 1), (0, 2), (1, 2),
    (1, 3), (3, 5),
    (2, 4), (4, 6),
    (1, 7), (2, 8), (7, 8),
    (7, 9), (9, 11), (11, 13),
    (8, 10), (10, 12), (12, 14),
]

RHIP, LHIP = 7, 8

CAMERA_DEFAULTS = {
    # Nominal RGB intrinsics estimated from the factory field-of-view specs.
    # Prefer measured RealSense intrinsics if you have them: pass --fx/--fy/--cx/--cy.
    "D455": {
        "depth_scale": 0.001,
        "hfov": 69.4,
        "vfov": 42.5,
        "label": "D455 sensor depth",
    },
    "L515": {
        "depth_scale": 0.00025,
        "hfov": 70.0,
        "vfov": 43.0,
        "label": "L515 sensor depth",
    },
}


def find_root():
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "my_own_test").is_dir():
                return d
    return Path(__file__).resolve().parents[1]


ROOT = find_root()
OWN_TEST = ROOT / "my_own_test"


def resolve_path(path_like):
    p = Path(path_like)
    if p.exists():
        return p
    alt = ROOT / p
    if alt.exists():
        return alt
    raise SystemExit(f"File not found: {path_like}\n  also tried: {alt}")


def discover_l515_sessions():
    base = OWN_TEST / "L515"
    sessions = []
    if base.is_dir():
        for p in sorted(base.glob("*_keypoints.csv")):
            sessions.append(p.name[: -len("_keypoints.csv")])
    return sessions


def list_available():
    d455 = OWN_TEST / "D455" / "keypoints.csv"
    print("Available annotated captures:\n")
    if d455.exists():
        frames, _ = load_keypoints(d455)
        print(f"  D455: {len(frames)} frames")
        print("    " + ", ".join(frames.keys()))
    else:
        print("  D455: no keypoints.csv found")

    sessions = discover_l515_sessions()
    if not sessions:
        print("  L515: no *_keypoints.csv files found")
        return
    print("  L515:")
    for session in sessions:
        kp = OWN_TEST / "L515" / f"{session}_keypoints.csv"
        frames, _ = load_keypoints(kp)
        print(f"    {session}: {len(frames)} frames")
        print("      " + ", ".join(frames.keys()))


def infer_paths(args):
    camera = args.camera.upper()
    if camera not in CAMERA_DEFAULTS:
        raise SystemExit(f"Unsupported camera: {args.camera}")

    if camera == "D455":
        base = OWN_TEST / "D455"
        defaults = {
            "keypoints": base / "keypoints.csv",
            "sensor_depth": base / "Depth_Frames",
            "da3": base / "da3_depth" / "da3_depth.npz",
            "session": None,
        }
    else:
        base = OWN_TEST / "L515"
        session = args.session
        if session is None and not (args.keypoints and args.sensor_depth and args.da3):
            sessions = discover_l515_sessions()
            if len(sessions) != 1:
                msg = "L515 has multiple annotated sessions. Pick one with --session:\n"
                msg += "\n".join(f"  {s}" for s in sessions)
                raise SystemExit(msg)
            session = sessions[0]
        defaults = {
            "keypoints": base / f"{session}_keypoints.csv" if session else None,
            "sensor_depth": base / f"{session}_depth" if session else None,
            "da3": base / f"{session}_da3" / "da3_depth.npz" if session else None,
            "session": session,
        }

    keypoints = resolve_path(args.keypoints) if args.keypoints else defaults["keypoints"]
    sensor_depth = resolve_path(args.sensor_depth) if args.sensor_depth else defaults["sensor_depth"]
    da3 = resolve_path(args.da3) if args.da3 else defaults["da3"]

    missing = [
        ("keypoints", keypoints),
        ("sensor depth", sensor_depth),
        ("DA3 depth", da3),
    ]
    for label, path in missing:
        if path is None or not Path(path).exists():
            raise SystemExit(f"Missing {label}: {path}")

    return Path(keypoints), Path(sensor_depth), Path(da3), defaults["session"]


def load_keypoints(path):
    rows = defaultdict(lambda: defaultdict(dict))
    names = {}
    frame_order = []
    seen_frames = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = Path(r["image"]).stem
            if stem not in seen_frames:
                seen_frames.add(stem)
                frame_order.append(stem)
            pid = int(r["person_id"])
            idx = int(r["joint_idx"])
            rows[stem][pid][idx] = (float(r["x"]), float(r["y"]), int(r["v"]))
            names[idx] = r.get("joint_name") or f"kp_{idx}"

    if not rows:
        raise SystemExit(f"No keypoints found in {path}")

    joint_count = max(names) + 1
    joint_names = [names.get(i, f"kp_{i}") for i in range(joint_count)]
    frames = OrderedDict()
    for stem in frame_order:
        people = []
        for pid in sorted(rows[stem]):
            arr = np.zeros((joint_count, 3), dtype=np.float64)
            arr[:, :2] = np.nan
            for j in range(joint_count):
                arr[j] = rows[stem][pid].get(j, (np.nan, np.nan, 0))
            people.append((pid, arr))
        frames[stem] = people
    return frames, joint_names


def find_depth_file(folder, stem):
    folder = Path(folder)
    idx = stem.split("_")[-1]
    candidates = [
        folder / f"{stem.replace('color', 'depth')}.npy",
        folder / f"depth_{idx}.npy",
        folder / f"{stem}.npy",
        folder / f"{stem.replace('color', 'depth')}.png",
        folder / f"depth_{idx}.png",
        folder / f"{stem}.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def read_depth(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path).astype(np.float64)
    if ext == ".npz":
        z = np.load(path)
        return np.asarray(z[z.files[0]], dtype=np.float64)

    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Reading PNG/TIFF depth needs opencv-python installed.") from exc
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise SystemExit(f"Could not read depth image: {path}")
    return d.astype(np.float64)


def sample_depth(dmap, x, y, win, positive_only, reduce, max_spread=None):
    if not (np.isfinite(x) and np.isfinite(y)):
        return np.nan, np.nan, "bad_xy"

    h, w = dmap.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = max(0, cx - win), min(w, cx + win + 1)
    y0, y1 = max(0, cy - win), min(h, cy + win + 1)
    if x1 <= x0 or y1 <= y0:
        return np.nan, np.nan, "outside"

    vals = dmap[y0:y1, x0:x1].ravel().astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if positive_only:
        vals = vals[vals > 0]
    if vals.size == 0:
        return np.nan, np.nan, "hole"

    spread = float(vals.max() - vals.min())
    if max_spread is not None and spread > max_spread:
        return np.nan, spread, "spread"

    if reduce == "min":
        val = float(vals.min())
    elif reduce == "p25":
        val = float(np.percentile(vals, 25))
    else:
        val = float(np.median(vals))
    return val, spread, "ok"


def affine_fit(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    m = np.isfinite(pred) & np.isfinite(gt)
    if m.sum() < 3:
        return None
    a = np.stack([pred[m], np.ones(m.sum())], axis=1)
    scale, offset = np.linalg.lstsq(a, gt[m], rcond=None)[0]
    return float(scale), float(offset)


def scale_fit(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    m = np.isfinite(pred) & np.isfinite(gt)
    denom = float(np.dot(pred[m], pred[m]))
    if m.sum() < 2 or denom <= 1e-12:
        return None
    return float(np.dot(pred[m], gt[m]) / denom), 0.0


def safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def camera_intrinsics(camera, width, height, args):
    defaults = CAMERA_DEFAULTS[camera]
    hfov = args.hfov if args.hfov is not None else defaults["hfov"]
    vfov = args.vfov if args.vfov is not None else defaults["vfov"]

    fx = args.fx
    fy = args.fy
    if fx is None:
        fx = (width / 2.0) / math.tan(math.radians(hfov / 2.0))
    if fy is None:
        fy = (height / 2.0) / math.tan(math.radians(vfov / 2.0))
    cx = args.cx if args.cx is not None else width / 2.0
    cy = args.cy if args.cy is not None else height / 2.0
    return fx, fy, cx, cy, hfov, vfov


def backproject_xy_z(xy, z, intrinsics):
    fx, fy, cx, cy = intrinsics[:4]
    xy = np.asarray(xy, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    out = np.full((xy.shape[0], 3), np.nan, dtype=np.float64)
    valid = (
        np.isfinite(xy[:, 0])
        & np.isfinite(xy[:, 1])
        & np.isfinite(z)
        & (z > 0)
    )
    out[valid, 0] = (xy[valid, 0] - cx) * z[valid] / fx
    out[valid, 1] = (xy[valid, 1] - cy) * z[valid] / fy
    out[valid, 2] = z[valid]
    return out


def collect_pairs(frames, da3_npz, sensor_depth_dir, args, depth_scale):
    pairs = []
    dropped = defaultdict(int)
    image_shape = None
    sensor_spread_limit = None
    if args.max_spread and args.max_spread > 0:
        sensor_spread_limit = args.max_spread / depth_scale

    for stem, people in frames.items():
        if stem not in da3_npz.files:
            dropped["missing_da3_frame"] += sum(len(kp) for _, kp in people)
            continue
        sensor_path = find_depth_file(sensor_depth_dir, stem)
        if sensor_path is None:
            dropped["missing_sensor_frame"] += sum(len(kp) for _, kp in people)
            continue

        sensor = read_depth(sensor_path)
        da3 = np.asarray(da3_npz[stem], dtype=np.float64)
        image_shape = sensor.shape[:2]
        sh, sw = sensor.shape[:2]
        dh, dw = da3.shape[:2]
        sx, sy = dw / sw, dh / sh

        for pid, kp in people:
            for j, (x, y, vis) in enumerate(kp):
                if vis < args.min_vis:
                    dropped["visibility"] += 1
                    continue
                z_gt_raw, _, gt_status = sample_depth(
                    sensor, x, y, args.win, True, args.reduce, sensor_spread_limit
                )
                if not np.isfinite(z_gt_raw):
                    dropped[f"sensor_{gt_status}"] += 1
                    continue
                z_da3, _, da3_status = sample_depth(
                    da3, x * sx, y * sy, args.win, False, args.reduce
                )
                if not np.isfinite(z_da3):
                    dropped[f"da3_{da3_status}"] += 1
                    continue

                pairs.append({
                    "stem": stem,
                    "pid": pid,
                    "joint": j,
                    "x": float(x),
                    "y": float(y),
                    "vis": int(vis),
                    "gt_z": float(z_gt_raw * depth_scale),
                    "da3_z": float(z_da3),
                })
    return pairs, dropped, image_shape


def fit_da3_transform(pairs, mode):
    if mode == "none":
        return 1.0, 0.0
    pred = np.array([p["da3_z"] for p in pairs], dtype=np.float64)
    gt = np.array([p["gt_z"] for p in pairs], dtype=np.float64)
    fit = affine_fit(pred, gt) if mode == "affine" else scale_fit(pred, gt)
    if fit is None:
        raise SystemExit(f"Not enough paired depth samples for --align-da3 {mode}")
    return fit


def choose_frame(frames, args):
    keys = list(frames.keys())
    if args.frame:
        stem = Path(args.frame).stem
        if stem not in frames:
            preview = ", ".join(keys[:12])
            raise SystemExit(f"Frame {stem} not found. Available: {preview}")
        return stem

    if args.index < 0 or args.index >= len(keys):
        raise SystemExit(f"--index {args.index} outside available range 0..{len(keys) - 1}")
    return keys[args.index]


def choose_person(frames, stem, person_id):
    people = frames[stem]
    if person_id is None:
        return people[0]
    for pid, kp in people:
        if pid == person_id:
            return pid, kp
    available = ", ".join(str(pid) for pid, _ in people)
    raise SystemExit(f"Person {person_id} not found in {stem}. Available: {available}")


def sample_frame_pose(stem, pid, kp, da3_npz, sensor_depth_dir, args, depth_scale, da3_a, da3_b):
    sensor_path = find_depth_file(sensor_depth_dir, stem)
    if sensor_path is None:
        raise SystemExit(f"No sensor depth file for frame {stem}")
    if stem not in da3_npz.files:
        raise SystemExit(f"No DA3 depth map for frame {stem}")

    sensor = read_depth(sensor_path)
    da3 = np.asarray(da3_npz[stem], dtype=np.float64)
    sh, sw = sensor.shape[:2]
    dh, dw = da3.shape[:2]
    sx, sy = dw / sw, dh / sh
    sensor_spread_limit = None
    if args.max_spread and args.max_spread > 0:
        sensor_spread_limit = args.max_spread / depth_scale

    xy = kp[:, :2]
    gt_z = np.full(kp.shape[0], np.nan, dtype=np.float64)
    da3_raw_z = np.full(kp.shape[0], np.nan, dtype=np.float64)
    da3_used_z = np.full(kp.shape[0], np.nan, dtype=np.float64)
    rows = []

    for j, (x, y, vis) in enumerate(kp):
        row = {
            "joint": j,
            "x": float(x) if np.isfinite(x) else np.nan,
            "y": float(y) if np.isfinite(y) else np.nan,
            "vis": int(vis),
            "gt_z": np.nan,
            "da3_raw_z": np.nan,
            "da3_used_z": np.nan,
            "gt_status": "skip_vis" if vis < args.min_vis else "",
            "da3_status": "skip_vis" if vis < args.min_vis else "",
            "err3d": np.nan,
        }
        if vis >= args.min_vis:
            z_gt_raw, _, gt_status = sample_depth(
                sensor, x, y, args.win, True, args.reduce, sensor_spread_limit
            )
            row["gt_status"] = gt_status
            if np.isfinite(z_gt_raw):
                gt_z[j] = z_gt_raw * depth_scale
                row["gt_z"] = gt_z[j]

            z_da3, _, da3_status = sample_depth(
                da3, x * sx, y * sy, args.win, False, args.reduce
            )
            row["da3_status"] = da3_status
            if np.isfinite(z_da3):
                da3_raw_z[j] = z_da3
                da3_used_z[j] = da3_a * z_da3 + da3_b
                row["da3_raw_z"] = da3_raw_z[j]
                row["da3_used_z"] = da3_used_z[j]
        rows.append(row)

    return xy, gt_z, da3_raw_z, da3_used_z, rows, sensor.shape[:2], da3.shape[:2], sensor_path


def pose_center(points):
    pelvis = points[[RHIP, LHIP]]
    valid_pelvis = np.isfinite(pelvis).all(axis=1)
    if valid_pelvis.any():
        return pelvis[valid_pelvis].mean(axis=0)
    valid = np.isfinite(points).all(axis=1)
    if valid.any():
        return points[valid].mean(axis=0)
    return np.zeros(3, dtype=np.float64)


def display_points(gt_points, da3_points, args):
    if args.absolute:
        gt_center = np.zeros(3, dtype=np.float64)
        da3_center = np.zeros(3, dtype=np.float64)
    elif args.center == "each":
        gt_center = pose_center(gt_points)
        da3_center = pose_center(da3_points)
    else:
        gt_has_points = np.isfinite(gt_points).all(axis=1).any()
        gt_center = pose_center(gt_points if gt_has_points else da3_points)
        da3_center = gt_center

    gt_disp = gt_points - gt_center
    da3_disp = da3_points - da3_center
    gt_disp[:, 1] = -gt_disp[:, 1]
    da3_disp[:, 1] = -da3_disp[:, 1]
    return gt_disp, da3_disp


def draw_skel(ax, points, color, label, lw=1.8, alpha=1.0):
    valid = np.isfinite(points).all(axis=1)
    for a, b in EDGES:
        if valid[a] and valid[b]:
            ax.plot(
                [points[a, 0], points[b, 0]],
                [points[a, 1], points[b, 1]],
                [points[a, 2], points[b, 2]],
                color=color,
                lw=lw,
                alpha=alpha,
            )
    if valid.any():
        ax.scatter(
            points[valid, 0],
            points[valid, 1],
            points[valid, 2],
            color=color,
            s=24,
            label=label,
            alpha=alpha,
        )


def set_equal_from_points(ax, *point_sets):
    pts = []
    for p in point_sets:
        valid = np.isfinite(p).all(axis=1)
        if valid.any():
            pts.append(p[valid])
    if not pts:
        raise SystemExit("No finite 3D joints to draw. Try a different frame or a larger --win.")

    all_pts = np.concatenate(pts, axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float((hi - lo).max()) / 2.0, 0.1)
    radius *= 1.15
    ax.set_xlim3d(center[0] - radius, center[0] + radius)
    ax.set_ylim3d(center[1] - radius, center[1] + radius)
    ax.set_zlim3d(center[2] - radius, center[2] + radius)


def fmt_num(x, width=8, digits=3):
    if not np.isfinite(x):
        return " " * (width - 3) + "nan"
    return f"{x:{width}.{digits}f}"


def print_summary(camera, session, keypoints, sensor_depth, da3_path, pairs, dropped,
                  depth_scale, align_mode, da3_a, da3_b):
    print("=" * 86)
    name = camera if session is None else f"{camera} {session}"
    print(f"{name}  GT vs DA3 3D overlay")
    print("=" * 86)
    print(f"keypoints   : {keypoints}")
    print(f"sensor depth: {sensor_depth}   scale={depth_scale:g} m/unit")
    print(f"DA3 depth   : {da3_path}")

    if dropped:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(dropped.items()) if v)
        if detail:
            print(f"dropped     : {detail}")

    if not pairs:
        print("paired valid joints: 0")
        return

    gt = np.array([p["gt_z"] for p in pairs], dtype=np.float64)
    da3 = np.array([p["da3_z"] for p in pairs], dtype=np.float64)
    used = da3_a * da3 + da3_b
    raw = da3 - gt
    drawn = used - gt
    stems = sorted({p["stem"] for p in pairs})
    print(f"paired valid joints: {len(pairs)} over {len(stems)} frames")
    print(f"GT depth range     : {gt.min():.3f}-{gt.max():.3f} m")
    print(f"DA3 raw range      : {da3.min():.3f}-{da3.max():.3f}")
    print(
        "RAW z error       : "
        f"mean {raw.mean():+.3f}  MAE {np.abs(raw).mean():.3f}  "
        f"RMSE {np.sqrt(np.mean(raw ** 2)):.3f}"
    )
    print(
        f"DRAW z error ({align_mode}): "
        f"a={da3_a:.6f}  b={da3_b:+.6f}  "
        f"MAE {np.abs(drawn).mean():.3f} m  "
        f"RMSE {np.sqrt(np.mean(drawn ** 2)):.3f} m  "
        f"Pearson r {safe_corr(used, gt):.3f}"
    )
    affine = affine_fit(da3, gt)
    if affine is not None and align_mode != "affine":
        ref_a, ref_b = affine
        ref = ref_a * da3 + ref_b - gt
        print(
            "AFFINE reference : "
            f"a={ref_a:.6f}  b={ref_b:+.6f}  "
            f"MAE {np.abs(ref).mean():.3f} m  "
            f"RMSE {np.sqrt(np.mean(ref ** 2)):.3f} m"
        )

    centered_da3 = []
    centered_gt = []
    frame_names = np.array([p["stem"] for p in pairs])
    for stem in np.unique(frame_names):
        m = frame_names == stem
        if m.sum() < 3:
            continue
        centered_da3.append(used[m] - used[m].mean())
        centered_gt.append(gt[m] - gt[m].mean())
    if centered_da3:
        cd = np.concatenate(centered_da3)
        cg = np.concatenate(centered_gt)
        print(
            "within-frame z  : "
            f"RMSE {np.sqrt(np.mean((cd - cg) ** 2)):.3f} m  "
            f"Pearson r {safe_corr(cd, cg):.3f}"
        )


def print_frame_table(joint_names, rows):
    print("\nSelected-frame joint comparison:")
    print(f"  {'joint':<12}{'gt_z':>8}{'da3raw':>8}{'da3use':>8}{'diff_cm':>9}")
    diffs_cm = []
    for row in rows:
        j = row["joint"]
        gt_z = row["gt_z"]
        da3_z = row["da3_used_z"]
        diff_cm = np.nan
        if np.isfinite(gt_z) and np.isfinite(da3_z):
            diff_cm = (da3_z - gt_z) * 100.0
            diffs_cm.append(diff_cm)
        print(
            f"  {joint_names[j]:<12}"
            f"{fmt_num(gt_z)}{fmt_num(row['da3_raw_z'])}{fmt_num(da3_z)}"
            f"{fmt_num(diff_cm, width=9, digits=1)}"
        )
    if diffs_cm:
        diffs_cm = np.asarray(diffs_cm, dtype=np.float64)
        print(
            f"\nAverage depth difference (DA3 - GT) over {diffs_cm.size} valid joints: "
            f"{diffs_cm.mean():+.1f} cm"
        )
        print(f"Average absolute depth difference: {np.abs(diffs_cm).mean():.1f} cm")
    else:
        print("\nAverage depth difference: nan (no joints have both GT and DA3 depth)")


def apply_view(ax, args):
    if args.xlim is not None:
        ax.set_xlim3d(*args.xlim)
    if args.ylim is not None:
        ax.set_ylim3d(*args.ylim)
    if args.zlim is not None:
        ax.set_zlim3d(*args.zlim)

    if any(v is not None for v in (args.elev, args.azim, args.roll)):
        kw = {}
        if args.elev is not None:
            kw["elev"] = args.elev
        if args.azim is not None:
            kw["azim"] = args.azim
        if args.roll is not None:
            kw["roll"] = args.roll
        try:
            ax.view_init(**kw)
        except TypeError:
            kw.pop("roll", None)
            ax.view_init(**kw)
            print("[note] matplotlib < 3.6: --roll ignored")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["D455", "L515", "d455", "l515"], default="D455")
    ap.add_argument("--session", default=None, help="L515 session stem, e.g. 20260801-123538")
    ap.add_argument("--keypoints", default=None, help="keypoints.csv")
    ap.add_argument("--sensor-depth", default=None, help="folder containing depth_*.npy/.png")
    ap.add_argument("--da3", default=None, help="da3_depth.npz")
    ap.add_argument("--list", action="store_true", help="list available annotated frames and exit")

    ap.add_argument("--frame", default=None, help="frame stem/name, e.g. color_00153")
    ap.add_argument("--index", type=int, default=0, help="frame index if --frame is omitted")
    ap.add_argument("--person", type=int, default=None, help="person_id; default is first in frame")
    ap.add_argument("--min-vis", type=int, default=1, help="minimum CVAT visibility flag")
    ap.add_argument("--win", type=int, default=1, help="depth sampling half-window in pixels")
    ap.add_argument("--reduce", choices=["median", "min", "p25"], default="p25")
    ap.add_argument("--max-spread", type=float, default=0.30,
                    help="reject sensor windows with depth spread above this many metres; 0 disables")
    ap.add_argument("--depth-scale", type=float, default=None,
                    help="sensor depth units to metres; defaults to D455=0.001, L515=0.00025")
    ap.add_argument("--align-da3", choices=["affine", "scale", "none"], default="none",
                    help="transform DA3 z before drawing. Use affine for scale-free shape comparison.")

    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--hfov", type=float, default=None, help="nominal horizontal FOV used if --fx is omitted")
    ap.add_argument("--vfov", type=float, default=None, help="nominal vertical FOV used if --fy is omitted")

    ap.add_argument("--absolute", action="store_true",
                    help="draw true camera-space coordinates instead of root-centered overlay")
    ap.add_argument("--center", choices=["gt", "each"], default="gt",
                    help="when not --absolute, subtract GT pelvis from both, or each skeleton's own pelvis")
    ap.add_argument("--error-lines", action="store_true",
                    help="draw grey connector lines between matching GT and DA3 joints")
    ap.add_argument("--label-joints", action="store_true")

    ap.add_argument("--elev", type=float, default=None)
    ap.add_argument("--azim", type=float, default=None)
    ap.add_argument("--roll", type=float, default=None)
    ap.add_argument("--xlim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None)
    ap.add_argument("--ylim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None)
    ap.add_argument("--zlim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None)
    ap.add_argument("--save", default=None, help="save PNG instead of opening an interactive window")
    ap.add_argument("--no-plot", action="store_true", help="print comparison only; do not import Matplotlib")
    args = ap.parse_args()

    args.camera = args.camera.upper()
    if args.list:
        list_available()
        return

    keypoints_path, sensor_depth_dir, da3_path, session = infer_paths(args)
    depth_scale = args.depth_scale or CAMERA_DEFAULTS[args.camera]["depth_scale"]

    frames, joint_names = load_keypoints(keypoints_path)
    da3_npz = np.load(da3_path)
    pairs, dropped, image_shape = collect_pairs(frames, da3_npz, sensor_depth_dir, args, depth_scale)
    da3_a, da3_b = fit_da3_transform(pairs, args.align_da3)
    print_summary(
        args.camera, session, keypoints_path, sensor_depth_dir, da3_path,
        pairs, dropped, depth_scale, args.align_da3, da3_a, da3_b
    )

    stem = choose_frame(frames, args)
    pid, kp = choose_person(frames, stem, args.person)
    xy, gt_z, da3_raw_z, da3_used_z, rows, sensor_shape, da3_shape, sensor_path = sample_frame_pose(
        stem, pid, kp, da3_npz, sensor_depth_dir, args, depth_scale, da3_a, da3_b
    )
    height, width = sensor_shape
    intrinsics = camera_intrinsics(args.camera, width, height, args)
    gt_points = backproject_xy_z(xy, gt_z, intrinsics)
    da3_points = backproject_xy_z(xy, da3_used_z, intrinsics)
    print(
        f"\nselected frame: {stem}  person_id={pid}  "
        f"sensor={Path(sensor_path).name} {width}x{height}  DA3={da3_shape[1]}x{da3_shape[0]}"
    )
    print(
        f"intrinsics used: fx={intrinsics[0]:.2f} fy={intrinsics[1]:.2f} "
        f"cx={intrinsics[2]:.2f} cy={intrinsics[3]:.2f} "
        f"(nominal FOV {intrinsics[4]:.1f}x{intrinsics[5]:.1f} deg)"
    )
    print_frame_table(joint_names, rows)

    if args.no_plot:
        return

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    gt_disp, da3_disp = display_points(gt_points, da3_points, args)
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    draw_skel(ax, gt_disp, "tab:blue", "GT sensor")
    draw_skel(ax, da3_disp, "tab:red", f"DA3 {args.align_da3}")

    if args.error_lines:
        valid = np.isfinite(gt_disp).all(axis=1) & np.isfinite(da3_disp).all(axis=1)
        for j in np.where(valid)[0]:
            ax.plot(
                [gt_disp[j, 0], da3_disp[j, 0]],
                [gt_disp[j, 1], da3_disp[j, 1]],
                [gt_disp[j, 2], da3_disp[j, 2]],
                color="0.45",
                lw=0.8,
                alpha=0.45,
            )

    if args.label_joints:
        for j, name in enumerate(joint_names):
            if np.isfinite(gt_disp[j]).all():
                ax.text(gt_disp[j, 0], gt_disp[j, 1], gt_disp[j, 2], name, fontsize=7, color="tab:blue")

    set_equal_from_points(ax, gt_disp, da3_disp)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y up (m)")
    ax.set_zlabel("Z depth (m)")
    mode = "absolute camera-space" if args.absolute else f"root-centered ({args.center})"
    session_label = "" if session is None else f" {session}"
    ax.set_title(
        f"{args.camera}{session_label} {stem} p{pid}: GT sensor (blue) vs DA3 (red), "
        f"{args.align_da3}, {mode}"
    )
    ax.legend()
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    apply_view(ax, args)

    xl, yl, zl = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    print(
        "\naxis limits (copy to lock another view): "
        f"--xlim {xl[0]:.2f} {xl[1]:.2f} "
        f"--ylim {yl[0]:.2f} {yl[1]:.2f} "
        f"--zlim {zl[0]:.2f} {zl[1]:.2f}"
    )
    if any(v is not None for v in (args.elev, args.azim, args.roll)):
        roll_txt = f", roll={getattr(ax, 'roll', 0):.1f}" if hasattr(ax, "roll") else ""
        print(f"view_init set to elev={ax.elev:.1f}, azim={ax.azim:.1f}{roll_txt}")

    if args.save:
        fig.savefig(args.save, dpi=140)
        print(f"saved {args.save}")
    else:
        print("Opening interactive 3D window. Drag to rotate, scroll to zoom. Close to exit.")
        plt.show()


if __name__ == "__main__":
    main()
