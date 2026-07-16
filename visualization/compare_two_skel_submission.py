"""
Compare the final 3D skeleton from a multi-sequence submission NPZ against the
original SAM3D baseline, while preserving the original compare_two_skel.py 2D logic:

  baseline 2D:
      data/skel_2d/<SEQ>.npy

  submission-side 2D:
      x,y stored in the PRE-reprojection depth skeleton NPZ, for example:
      data/outputs/<SEQ>/<SEQ>_skel_3d_rtmw_x1.25.npz

The final submission NPZ itself contains only final XYZ coordinates. It does not
contain the original detector x,y, so --variant is required to recover those x,y.

Example
-------
python compare_submission_skel.py ^
  --baseline data/skel_3d/ARG_CRO_000737.npy ^
  --variant data/outputs/ARG_CRO_000737/ARG_CRO_000737_skel_3d_rtmw_x1.25.npz ^
  --submission output/submission_full_new_DA3_v2.npz ^
  --seq ARG_CRO_000737 ^
  --frame 100 ^
  --player 4 ^
  --joints Rhip Lhip
"""

import argparse
from pathlib import Path
import numpy as np


OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]
JOINTS = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]
RHIP, LHIP = 7, 8


def find_root():
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for directory in (start, *start.parents):
            if (directory / "data" / "cameras").is_dir():
                return directory
    return Path(__file__).resolve().parent


ROOT = find_root()
DATA = ROOT / "data"


def resolve_path(value):
    path = Path(value)
    if path.exists():
        return path

    alternate = ROOT / path
    if alternate.exists():
        return alternate

    raise SystemExit(
        f"File not found: {value}\n"
        f"Also tried: {alternate}"
    )


def load_arr(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path))

    archive = np.load(path)
    if "skel_3d" in archive.files:
        return np.asarray(archive["skel_3d"])
    return np.asarray(archive[archive.files[0]])


def to15(array):
    """Map (T,N,J,C) to (T,N,15,C)."""
    array = np.asarray(array)

    if array.ndim != 4:
        raise SystemExit(f"Expected a 4D skeleton array, got {array.shape}")

    joint_count = array.shape[2]
    if joint_count == 15:
        return array
    if joint_count > max(OPENPOSE_TO_OURS):
        return array[:, :, OPENPOSE_TO_OURS, :]

    raise SystemExit(f"Unexpected joint count {joint_count}; cannot map to 15.")


def load_submission(path, sequence, expected_frames=None):
    archive = np.load(path)

    if sequence not in archive.files:
        available = ", ".join(archive.files[:20])
        raise SystemExit(
            f"Sequence '{sequence}' not found in {path.name}.\n"
            f"Available keys include: {available}"
        )

    array = np.asarray(archive[sequence])

    if array.ndim != 4 or array.shape[-1] != 3:
        raise SystemExit(
            f"Submission sequence has unexpected shape {array.shape}; "
            "expected (N,T,15,3) or (T,N,15,3)."
        )

    # FIFA submissions are normally stored as (N,T,15,3).
    if expected_frames is not None:
        if array.shape[0] == expected_frames:
            pass
        elif array.shape[1] == expected_frames:
            array = array.transpose(1, 0, 2, 3)
        elif array.shape[0] < array.shape[1]:
            array = array.transpose(1, 0, 2, 3)
    elif array.shape[0] < array.shape[1]:
        array = array.transpose(1, 0, 2, 3)

    return to15(array)


def resolve_joints(names):
    if not names:
        return list(range(15))

    lookup = {name.lower(): index for index, name in enumerate(JOINTS)}
    indices = []

    for name in names:
        key = name.lower()
        if key not in lookup:
            raise SystemExit(
                f"Unknown joint '{name}'. Choose from: {', '.join(JOINTS)}"
            )
        indices.append(lookup[key])

    return indices


def root_center(pose):
    root = (pose[RHIP] + pose[LHIP]) / 2.0
    return pose - root


def fmt_xy(array, frame, player, joint):
    if (
        array is None
        or frame >= array.shape[0]
        or player >= array.shape[1]
    ):
        return "-"

    point = array[frame, player, joint]
    if not np.isfinite(point).all():
        return "-"

    return f"({point[0]:7.1f},{point[1]:7.1f})"


def fmt_xyz(point):
    if not np.isfinite(point).all():
        return "-"
    return f"({point[0]:8.3f},{point[1]:8.3f},{point[2]:8.3f})"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline 3D with final submission 3D, while printing "
            "baseline 2D and the variant's own stored x,y."
        )
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Original SAM3D 3D file.",
    )
    parser.add_argument(
        "--variant",
        required=True,
        help=(
            "Pre-reprojection depth 3D NPZ containing [x_px,y_px,z]. "
            "Its x,y are printed as the submission-side 2D."
        ),
    )
    parser.add_argument(
        "--submission",
        required=True,
        help="Final multi-sequence submission NPZ.",
    )
    parser.add_argument("--seq", required=True)
    parser.add_argument("--frame", type=int, default=None)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--player", type=int, default=None)
    parser.add_argument("--joints", nargs="+", default=None)
    parser.add_argument(
        "--absolute",
        action="store_true",
        help=(
            "Compare raw absolute XYZ. Normally leave this off because baseline "
            "is camera-space and submission is world-space."
        ),
    )
    args = parser.parse_args()

    selected_joints = resolve_joints(args.joints)

    baseline_path = resolve_path(args.baseline)
    variant_path = resolve_path(args.variant)
    submission_path = resolve_path(args.submission)

    baseline_3d = to15(load_arr(baseline_path))
    variant_raw = to15(load_arr(variant_path))
    variant_2d = variant_raw[..., :2].copy()

    submission_3d = load_submission(
        submission_path,
        args.seq,
        expected_frames=baseline_3d.shape[0],
    )

    baseline_2d_path = DATA / "skel_2d" / f"{args.seq}.npy"
    baseline_2d = None
    if baseline_2d_path.exists():
        baseline_2d = to15(np.asarray(np.load(baseline_2d_path)))[..., :2]
    else:
        print(
            f"[note] Baseline 2D not found at {baseline_2d_path}; "
            "baseline 2D column will show '-'."
        )

    total_frames = min(
        baseline_3d.shape[0],
        variant_2d.shape[0],
        submission_3d.shape[0],
    )
    total_players = min(
        baseline_3d.shape[1],
        variant_2d.shape[1],
        submission_3d.shape[1],
    )

    required_joints = sorted(set(selected_joints + [RHIP, LHIP]))

    def valid_players(frame):
        return [
            player
            for player in range(total_players)
            if np.isfinite(
                baseline_3d[frame, player, required_joints]
            ).all()
            and np.isfinite(
                submission_3d[frame, player, required_joints]
            ).all()
            and np.isfinite(
                variant_2d[frame, player, selected_joints]
            ).all()
        ]

    if args.frame is not None:
        frame = args.frame
    else:
        required_count = 1 if args.player is not None else args.players
        frame = next(
            (
                index
                for index in range(total_frames)
                if len(valid_players(index)) >= required_count
            ),
            0,
        )

    if not 0 <= frame < total_frames:
        raise SystemExit(
            f"Frame {frame} outside shared range 0..{total_frames - 1}."
        )

    valid = valid_players(frame)

    if args.player is not None:
        if args.player not in valid:
            raise SystemExit(
                f"Player {args.player} is not valid in all inputs at frame {frame}."
            )
        players = [args.player]
    else:
        players = valid[:args.players]

    print(f"Baseline 3D : {baseline_path}")
    print(f"Baseline 2D : {baseline_2d_path}")
    print(f"Variant x,y : {variant_path}")
    print(f"Submission 3D: {submission_path}")
    print(f"Sequence    : {args.seq}")
    print(f"Frame       : {frame}")
    print(f"Players     : {players}")
    print(
        "3D comparison: "
        + ("absolute XYZ" if args.absolute else "mid-hip root-centred XYZ")
    )
    print()

    if not players:
        print("No jointly valid players found. Try another --frame.")
        return

    for player in players:
        base_pose = baseline_3d[frame, player].astype(np.float64)
        submission_pose = submission_3d[frame, player].astype(np.float64)

        if not args.absolute:
            base_pose = root_center(base_pose)
            submission_pose = root_center(submission_pose)

        print(f"===== player {player} =====")
        print(
            f"{'joint':10s} "
            f"{'baseline XYZ':>29s} "
            f"{'base 2D(x,y)':>17s}   "
            f"{'submission XYZ':>29s} "
            f"{'variant 2D(x,y)':>19s} "
            f"{'dist':>9s}"
        )

        distances = []

        for joint in selected_joints:
            base_point = base_pose[joint]
            submission_point = submission_pose[joint]
            distance = float(np.linalg.norm(base_point - submission_point))
            distances.append(distance)

            print(
                f"{JOINTS[joint]:10s} "
                f"{fmt_xyz(base_point):>29s} "
                f"{fmt_xy(baseline_2d, frame, player, joint):>17s}   "
                f"{fmt_xyz(submission_point):>29s} "
                f"{fmt_xy(variant_2d, frame, player, joint):>19s} "
                f"{distance:9.3f}"
            )

        print(f"mean selected-joint distance: {np.mean(distances):.3f}")
        print()


if __name__ == "__main__":
    main()
