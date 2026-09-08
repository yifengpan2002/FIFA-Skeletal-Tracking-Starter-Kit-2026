"""
worldpose_joint_distance.py — per-joint 3D Euclidean distance between YOUR result
and the WorldPose GT (both world-frame metres).

Your file  : submission npz (T,N,15,3) OR extract_3d output back-projected to world.
GT file    : {seq}_gt_joints.npy  (N,T,45,3) SMPL joints, world.

Maps your 15 joints onto the SMPL joint set, aligns player/frame axes, and prints
the mean Euclidean distance per joint plus an overall MPJPE.

  python worldpose_joint_distance.py \
      --pred output/submission_full_mean.npz \
      --gt   WorldPose_Dataset/worldpose_joints/ARG_CRO_220001_gt_joints.npy \
      --seq  ARG_CRO_220001
"""
import argparse
from pathlib import Path
import numpy as np

JOINTS = ["nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow", "Rwrist", "Lwrist",
          "Rhip", "Lhip", "Rknee", "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot"]
# our 15 -> SMPL kinematic-joint index (nose->head=15, foot->SMPL foot 10/11)
SMPL_FOR_OURS = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]
RHIP, LHIP = 7, 8


def load_pred(path, seq):
    z = np.load(path, allow_pickle=True)
    if seq in getattr(z, "files", []):
        a = np.asarray(z[seq])
    else:
        a = z["skel_3d"] if "skel_3d" in z.files else z[z.files[0]]
    a = np.asarray(a)
    if a.shape[0] < a.shape[1]:            # (N,T,..)->(T,N,..)
        a = a.transpose(1, 0, 2, 3)
    return a[..., :3]                       # (T,N,15,3) -- ignore any extra cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--root-relative", dest="root_rel", action="store_true",
                    help="hip-center both before scoring (pose shape only, ignores global position)")
    ap.add_argument("--drop-nose", action="store_true", help="exclude nose (head-vs-nose is approximate)")
    args = ap.parse_args()

    pred = load_pred(args.pred, args.seq)                     # (T,N,15,3) world
    gt_raw = np.load(args.gt)                                 # (N,T,45,3) world
    gt = gt_raw.transpose(1, 0, 2, 3)[:, :, SMPL_FOR_OURS, :] # (T,N,15,3)

    T = min(pred.shape[0], gt.shape[0]); N = min(pred.shape[1], gt.shape[1])
    pred, gt = pred[:T, :N], gt[:T, :N]

    joints = list(range(15))
    if args.drop_nose:
        joints = joints[1:]

    per_joint = {j: [] for j in joints}
    mpjpe = []
    for t in range(T):
        for n in range(N):
            p, g = pred[t, n], gt[t, n]
            if not (np.isfinite(p[joints]).all() and np.isfinite(g[joints]).all()):
                continue
            if args.root_rel:
                p = p - 0.5 * (p[RHIP] + p[LHIP])
                g = g - 0.5 * (g[RHIP] + g[LHIP])
            d = np.linalg.norm(p[joints] - g[joints], axis=1)
            for k, j in enumerate(joints):
                per_joint[j].append(d[k])
            mpjpe.append(d.mean())

    mode = "root-relative" if args.root_rel else "absolute world"
    print(f"\n{args.seq}   {len(mpjpe)} player-frames scored   [{mode}, metres]\n")
    print(f"{'joint':10s} {'mean dist (m)':>14s} {'median':>9s}")
    for j in joints:
        v = np.array(per_joint[j])
        if v.size:
            print(f"{JOINTS[j]:10s} {v.mean():14.3f} {np.median(v):9.3f}")
    if mpjpe:
        print(f"\n  MPJPE (mean over joints): {np.mean(mpjpe):.3f} m")


if __name__ == "__main__":
    main()
