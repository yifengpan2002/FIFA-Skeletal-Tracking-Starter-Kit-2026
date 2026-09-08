"""
worldpose_joint_distance_detail.py

Original function:
  - Compute per-joint mean/median distance and MPJPE between your prediction and WorldPose GT.

Extra function:
  - Print the actual predicted XYZ and GT XYZ for a selected frame/player/joint.

GT shape:
  WorldPose GT: (N,T,45,3) SMPL joints, world metres
  mapped to our 15 joints: (T,N,15,3)

Examples:
  python worldpose_joint_distance_detail.py ^
    --pred output\submission_wp_mean.npz ^
    --gt WorldPose_Dataset\worldpose_joints\ARG_CRO_220001_gt_joints.npy ^
    --seq ARG_CRO_220001 ^
    --frame 100 --player 0 --joints Rhip Lhip

  python worldpose_joint_distance_detail.py ^
    --pred output\submission_wp_mean.npz ^
    --gt WorldPose_Dataset\worldpose_joints\ARG_CRO_220001_gt_joints.npy ^
    --seq ARG_CRO_220001 ^
    --frame 100 --player 0 --details-only
"""

import argparse
import numpy as np


JOINTS = [
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
]

# our 15 -> WorldPose/SMPL 45-joint index
# nose is approximated by SMPL head=15
SMPL_FOR_OURS = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]
RHIP, LHIP = 7, 8


def load_pred(path, seq):
    z = np.load(path, allow_pickle=True)

    if seq in getattr(z, "files", []):
        a = np.asarray(z[seq])
    else:
        a = z["skel_3d"] if "skel_3d" in z.files else z[z.files[0]]

    a = np.asarray(a)

    # submission usually (N,T,15,3), convert to (T,N,15,3)
    if a.ndim != 4:
        raise SystemExit(f"Prediction has unexpected shape {a.shape}; expected 4D.")

    if a.shape[0] < a.shape[1]:
        a = a.transpose(1, 0, 2, 3)

    return a[..., :3]


def load_gt(path):
    gt_raw = np.load(path)

    if gt_raw.ndim != 4:
        raise SystemExit(f"GT has unexpected shape {gt_raw.shape}; expected (N,T,45,3).")

    # WorldPose GT: (N,T,45,3) -> (T,N,45,3) -> our 15 joints
    return gt_raw.transpose(1, 0, 2, 3)[:, :, SMPL_FOR_OURS, :]


def resolve_joints(names):
    if not names:
        return list(range(15))

    lookup = {name.lower(): index for index, name in enumerate(JOINTS)}
    out = []

    for name in names:
        key = name.lower()
        if key not in lookup:
            raise SystemExit(f"Unknown joint '{name}'. Choose from: {', '.join(JOINTS)}")
        out.append(lookup[key])

    return out


def root_center_pose(pose):
    return pose - 0.5 * (pose[RHIP] + pose[LHIP])


def fmt_xyz(v):
    if not np.isfinite(v).all():
        return "-"
    return f"({v[0]:9.4f}, {v[1]:9.4f}, {v[2]:9.4f})"


def print_summary(pred, gt, joints, root_rel, seq):
    per_joint = {j: [] for j in joints}
    mpjpe = []

    T, N = pred.shape[:2]

    for t in range(T):
        for n in range(N):
            p, g = pred[t, n], gt[t, n]

            if not (np.isfinite(p[joints]).all() and np.isfinite(g[joints]).all()):
                continue

            if root_rel:
                p = root_center_pose(p)
                g = root_center_pose(g)

            d = np.linalg.norm(p[joints] - g[joints], axis=1)

            for k, j in enumerate(joints):
                per_joint[j].append(d[k])

            mpjpe.append(d.mean())

    mode = "root-relative" if root_rel else "absolute world"
    print(f"\n{seq}   {len(mpjpe)} player-frames scored   [{mode}, metres]\n")
    print(f"{'joint':10s} {'mean dist (m)':>14s} {'median':>9s}")

    for j in joints:
        v = np.asarray(per_joint[j])
        if v.size:
            print(f"{JOINTS[j]:10s} {v.mean():14.3f} {np.median(v):9.3f}")

    if mpjpe:
        print(f"\n  MPJPE (mean over joints): {np.mean(mpjpe):.3f} m")


def print_detail(pred, gt, joints, frame, player, root_rel):
    T, N = pred.shape[:2]

    if frame is None or player is None:
        return

    if not (0 <= frame < T):
        raise SystemExit(f"--frame {frame} is outside range 0..{T - 1}")
    if not (0 <= player < N):
        raise SystemExit(f"--player {player} is outside range 0..{N - 1}")

    p = pred[frame, player].astype(float)
    g = gt[frame, player].astype(float)

    if root_rel:
        p = root_center_pose(p)
        g = root_center_pose(g)

    print()
    print("=" * 100)
    print(f"GT / prediction coordinates for frame={frame}, player={player}")
    print("Coordinate space:", "root-relative metres" if root_rel else "absolute world metres")
    print("=" * 100)

    print(
        f"{'joint':10s} "
        f"{'SMPL idx':>8s} "
        f"{'pred XYZ':>35s} "
        f"{'GT XYZ':>35s} "
        f"{'dist(m)':>9s}"
    )

    for j in joints:
        dist = np.linalg.norm(p[j] - g[j]) if np.isfinite(p[j]).all() and np.isfinite(g[j]).all() else np.nan

        print(
            f"{JOINTS[j]:10s} "
            f"{SMPL_FOR_OURS[j]:8d} "
            f"{fmt_xyz(p[j]):>35s} "
            f"{fmt_xyz(g[j]):>35s} "
            f"{dist:9.4f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--seq", required=True)

    ap.add_argument("--root-relative", dest="root_rel", action="store_true",
                    help="Hip-centre both pred and GT before scoring/printing.")
    ap.add_argument("--drop-nose", action="store_true",
                    help="Exclude nose, because nose/head mapping is approximate.")
    ap.add_argument("--joints", nargs="+", default=None,
                    help="Only show these joints, e.g. --joints Rhip Lhip Rankle Lankle")

    ap.add_argument("--frame", type=int, default=None,
                    help="Frame index to print actual pred and GT XYZ.")
    ap.add_argument("--player", type=int, default=None,
                    help="Player index to print actual pred and GT XYZ.")
    ap.add_argument("--details-only", action="store_true",
                    help="Only print frame/player coordinate table, skip mean/median summary.")

    args = ap.parse_args()

    pred = load_pred(args.pred, args.seq)
    gt = load_gt(args.gt)

    T = min(pred.shape[0], gt.shape[0])
    N = min(pred.shape[1], gt.shape[1])

    pred = pred[:T, :N]
    gt = gt[:T, :N]

    joints = resolve_joints(args.joints)
    if args.drop_nose:
        joints = [j for j in joints if j != 0]

    if not args.details_only:
        print_summary(pred, gt, joints, args.root_rel, args.seq)

    if args.frame is not None or args.player is not None:
        if args.frame is None or args.player is None:
            raise SystemExit("Please provide both --frame and --player for coordinate printing.")
        print_detail(pred, gt, joints, args.frame, args.player, args.root_rel)


if __name__ == "__main__":
    main()
