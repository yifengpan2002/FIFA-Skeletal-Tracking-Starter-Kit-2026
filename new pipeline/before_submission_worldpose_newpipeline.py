"""
This script provides a naive baseline for FIFA Skeletal Tracking Challenge.

Author: Tianjian Jiang
Date: Nov 10, 2025

Modified to allow swapping the SAM3D 3D skeletons for depth-lifted ones while
keeping the reprojection pipeline (process_sequence and all geometry below)
completely unchanged. Pick the 3D source with --source:
    --source sam3d                      use FIFA's data/skel_3d/{seq}.npy (original)
    --source depth --variant rtmw_x1.25 use data/outputs/{seq}/{seq}_skel_3d_<variant>.npz

The depth skeletons are stored as [x_px, y_px, z_depth] and MUST be back-projected
to camera-space metric [X, Y, Z] before they can enter this pipeline -- see
backproject_to_camera() and the note in main().
"""

from pathlib import Path
import numpy as np
import cv2
import torch
import torch.optim as optim
from tqdm import tqdm
from lib.camera_tracker import CameraTracker, CameraTrackerOptions
from lib.postprocess import smoothen


OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]


def backproject_to_camera(skel_xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Un-project image-space [x_px, y_px, z_depth] to camera-space metric [X, Y, Z].

    The pipeline (process_sequence) treats the 3D skeleton as Euclidean camera-space
    coordinates: it rotates by R and takes relative offsets. A [pixel, pixel, depth]
    triple is NOT such a point -- two axes are image pixels, one is depth -- so it
    must first be sent back along each pixel's viewing ray to its depth distance:

        X = (x - cx) * z / fx
        Y = (y - cy) * z / fy
        Z = z

    args:
        skel_xyz: (T, N, 15, 3) -> [x_px, y_px, z_depth], x/y in full-frame pixels
        K:        (T, 3, 3)     -> per-frame intrinsics

    returns:
        (T, N, 15, 3) -> [X, Y, Z] in camera space (NaNs propagate)
    """
    T = min(len(skel_xyz), len(K))
    skel_xyz, K = skel_xyz[:T], K[:T]
    x, y, z = skel_xyz[..., 0], skel_xyz[..., 1], skel_xyz[..., 2]
    fx = K[:, 0, 0].reshape(-1, 1, 1)
    fy = K[:, 1, 1].reshape(-1, 1, 1)
    cx = K[:, 0, 2].reshape(-1, 1, 1)
    cy = K[:, 1, 2].reshape(-1, 1, 1)
    X = (x - cx) * z / fx
    Y = (y - cy) * z / fy
    return np.stack([X, Y, z], axis=-1).astype(np.float32)


def intersection_over_plane(o, d):
    """
    args:
        o: (3,) origin of the ray
        d: (3,) direction of the ray

    returns:
        intersection: (3,) intersection point
    """
    # solve the x and y where z = 0
    t = -o[2] / d[2]
    return o + t * d


def ray_from_xy(xy, K, R, t, k1=0.0, k2=0.0):
    """
    Compute the ray from the camera center through the image point (x, y),
    correcting for radial distortion using coefficients k1 and k2.

    Args:
        xy: (2,) array_like containing pixel coordinates [x, y] in the image.
        K: (3, 3) ndarray representing the camera intrinsic matrix.
        R: (3, 3) ndarray representing the camera rotation matrix.
        t: (3,) ndarray representing the camera translation vector.
        k1: float, the first radial distortion coefficient (default 0).
        k2: float, the second radial distortion coefficient (default 0).

    Returns:
        origin: (3,) ndarray representing the camera center in world coordinates.
        direction: (3,) unit ndarray representing the direction of the ray in world coordinates.
    """
    # Convert the pixel coordinate to homogeneous coordinates.
    p = np.array([xy[0], xy[1], 1.0])

    # Compute the normalized coordinate (distorted) in the camera coordinate system.
    p_norm = np.linalg.inv(K) @ p  # p_norm = [x_d, y_d, 1]
    x_d, y_d = p_norm[0], p_norm[1]

    # Compute the radial distance (squared) in the normalized plane.
    r2 = x_d**2 + y_d**2
    # Compute the distortion factor.
    factor = 1 + k1 * r2 + k2 * (r2**2)

    # Correct the distorted normalized coordinates.
    x_undist = x_d / factor
    y_undist = y_d / factor

    # Construct the undistorted direction in camera coordinates (z = 1).
    d_cam = np.array([x_undist, y_undist, 1.0])

    # Transform the direction to world coordinates.
    direction = R.T @ d_cam
    direction = direction / np.linalg.norm(direction)

    # The camera center in world coordinates is given by -R^T t.
    origin = -R.T @ t
    return origin, direction


def project_points_th(obj_pts, R, C, K, k):
    """Projects 3D points onto 2D image plane using camera intrinsics and distortion.

    args:
        obj_pts: (N, 3) - 3D points in world space
        R: (3, 3) - Rotation matrix
        C: (3,) - Camera center
        K: (3, 3) - Camera intrinsic matrix
        k: (5,) - Distortion coefficients

    returns:
        img_pts: (N, 2) - Projected 2D points
    """

    # Transform world points to camera coordinates
    pts_c = (R @ ((obj_pts - C).unsqueeze(-1))).squeeze(-1)

    # Normalize to get image plane coordinates
    img_pts = pts_c[:, :2] / pts_c[:, 2:]

    # Compute radial distortion
    r2 = (img_pts**2).sum(dim=-1, keepdim=True)
    r2 = torch.clamp(r2, 0, 0.5 / min(max(torch.abs(k).max().item(), 1.0), 1.0))
    p = torch.arange(1, k.shape[-1] + 1, device=k.device)
    img_pts = img_pts * (torch.ones_like(r2) + (k * r2.pow(p)).sum(-1, keepdim=True))

    # Apply intrinsics K
    img_pts_h = torch.cat([img_pts, torch.ones_like(img_pts[:, :1])], dim=-1)  # Homogeneous coords
    img_pts = (K @ img_pts_h.unsqueeze(-1)).squeeze(-1)[:, :2]  # Convert back to 2D

    return img_pts


def minimize_reprojection_error(pts_3d, pts_2d, R, C, K, k, iterations=10):
    """
    Optimize 3D points to minimize reprojection error.

    args:
        pts_3d: (N, 3)  - Initial 3D points (learnable)
        pts_2d: (N, 2)  - Corresponding 2D points
        R: (N, 3, 3)    - Rotation matrix (fixed)
        C: (N, 3)       - Camera center (fixed)
        K: (N, 3, 3)    - Camera intrinsic matrix (fixed)
        k: (N, 2,)      - Distortion coefficients (fixed)
        iterations: int - Number of optimization steps

    returns:
        t: (N, 3) - Optimized translation
    """
    # Convert 3D points to learnable parameters
    # pts_3d = torch.nn.Parameter(pts_3d.clone().detach().requires_grad_(True))
    t = torch.nn.Parameter(torch.zeros_like(pts_3d).clone().detach().requires_grad_(True))
    offset = torch.tensor([3, 3, 0.2], dtype=pts_3d.dtype, device=pts_3d.device)
    lower_bounds = t - offset
    upper_bounds = t + offset

    # check if there are any NaN values
    assert not torch.isnan(pts_3d).any()
    assert not torch.isnan(pts_2d).any()

    def closure():
        optimizer.zero_grad()
        projected_pts = project_points_th(pts_3d + t, R, C, K, k)
        loss = torch.nn.functional.mse_loss(projected_pts, pts_2d)
        loss.backward()
        return loss

    optimizer = optim.LBFGS([t], line_search_fn="strong_wolfe")
    for _ in range(iterations):
        optimizer.step(closure)
        with torch.no_grad():
            t.copy_(torch.clamp(t, lower_bounds, upper_bounds))

    return t.detach()


def fine_tune_translation(predictions, skels_2d, cameras, Rt, boxes):
    """wrapper function to fine-tune the translation of the 3D predictions to minimize reprojection error"""
    NUM_PERSONS = predictions.shape[0]
    mid_hip_3d = predictions[..., [7, 8], :].mean(axis=-2, keepdims=False)
    mid_hip_2d = skels_2d[..., [7, 8], :].mean(axis=-2, keepdims=False).transpose(1, 0, 2)

    R = np.array([k[0] for k in Rt])
    t = np.array([k[1] for k in Rt])
    C = (-t[:, None] @ R).squeeze(1)

    camera_params = {
        "K": cameras["K"][None].repeat(NUM_PERSONS, axis=0),
        "R": R[None].repeat(NUM_PERSONS, axis=0),
        "C": C[None].repeat(NUM_PERSONS, axis=0),
        "k": cameras["k"][None, ..., :2].repeat(NUM_PERSONS, axis=0),
    }
    valid = ~np.isnan(boxes).any(axis=-1).transpose(1, 0)
    traj_3d = minimize_reprojection_error(
        pts_3d=torch.tensor(mid_hip_3d[valid], dtype=torch.float32).to("cuda"),
        pts_2d=torch.tensor(mid_hip_2d[valid], dtype=torch.float32).to("cuda"),
        R=torch.tensor(camera_params["R"][valid], dtype=torch.float32).to("cuda"),
        C=torch.tensor(camera_params["C"][valid], dtype=torch.float32).to("cuda"),
        K=torch.tensor(camera_params["K"][valid], dtype=torch.float32).to("cuda"),
        k=torch.tensor(camera_params["k"][valid], dtype=torch.float32).to("cuda"),
    )
    return traj_3d, valid


def open_frame_source(video_path: Path | str):
    """Open either data/videos/<seq>.mp4 or fallback to data/images/<seq> frames."""
    video_path = Path(video_path)
    seq = video_path.stem

    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            return ("video", cap)
        cap.release()

    img_dir = Path("data") / "images" / seq
    if img_dir.is_dir():
        frames = sorted(
            p for p in img_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if frames:
            return ("images", frames)

    raise FileNotFoundError(
        f"Could not open video or image frames for sequence '{seq}'.\n"
        f"Expected either:\n"
        f"  {video_path}\n"
        f"or:\n"
        f"  {img_dir}\\*.jpg/png"
    )


def read_frame_from_source(frame_source, frame_idx: int):
    kind, obj = frame_source
    if kind == "video":
        return obj.read()

    if frame_idx >= len(obj):
        return False, None

    img = cv2.imread(str(obj[frame_idx]))
    return img is not None, img


def variant_to_skel2d_variant(variant: str) -> str:
    """3D variant hrnet_..._mean/_point -> matching 2D variant hrnet_..."""
    for suffix in ("_mean", "_point", "_median"):
        if variant.endswith(suffix):
            return variant[: -len(suffix)]
    return variant


def load_skel2d(root: Path, sequence: str, mode: str, variant: str, skel2d_variant: str | None):
    """Load 2D skeletons in the 15-joint order expected by process_sequence.

    mode == 'fifa':
        data/skel_2d/<seq>.npy, usually OpenPose order -> remapped.

    mode == 'mine':
        data/outputs/<seq>/<seq>_skel_2d_<skel2d_variant>.npy.
        This is already the 15-joint 'ours' order from HRNet/RTMW scripts.
    """
    if mode == "fifa":
        path = root / "skel_2d" / f"{sequence}.npy"
        skel2d = np.load(path)
        if skel2d.shape[2] == 15:
            return skel2d, path
        return skel2d[:, :, OPENPOSE_TO_OURS], path

    v2d = skel2d_variant or variant_to_skel2d_variant(variant)
    path = root / "outputs" / sequence / f"{sequence}_skel_2d_{v2d}.npy"

    if not path.exists():
        seq_dir = root / "outputs" / sequence
        candidates = sorted(seq_dir.glob(f"{sequence}_skel_2d_*.npy")) if seq_dir.exists() else []
        msg = f"Mine 2D file not found:\n  {path}\n"
        if candidates:
            msg += "Available 2D files:\n" + "\n".join(f"  {p.name}" for p in candidates)
        raise FileNotFoundError(msg)

    skel2d = np.load(path)
    if skel2d.shape[2] == 15:
        return skel2d, path
    if skel2d.shape[2] > max(OPENPOSE_TO_OURS):
        return skel2d[:, :, OPENPOSE_TO_OURS], path
    raise ValueError(f"Unexpected 2D skeleton shape {skel2d.shape} in {path}")



def process_sequence(
    boxes: np.ndarray,
    cameras: dict,
    skels_3d: np.ndarray,
    skels_2d: np.ndarray,
    video_path: Path | str,
    tracker_options: CameraTrackerOptions,
) -> np.ndarray:
    """a naive baseline that uses the bounding boxes to estimate the camera pose
    1. estimate the camera pose using the bounding boxes
    2. periodically refine the camera pose using lane lines
    3. project the 3D skeletons to the 2D image plane and optimize the translation to minimize reprojection error
    """
    NUM_FRAMES, NUM_PERSONS, _ = boxes.shape
    predictions = np.zeros((NUM_PERSONS, NUM_FRAMES, 15, 3))
    predictions.fill(np.nan)
    pitch_points = np.loadtxt("data/pitch_points.txt")

    frame_source = open_frame_source(video_path)
    camera_tracker = CameraTracker(
        pitch_points=pitch_points,
        fps=50.0,
        options=tracker_options,
    )
    camera_tracker.initialize(
        frame_idx=0,
        K=cameras["K"][0],
        k=cameras["k"][0],
        R=cameras["R"][0],
        t=cameras["t"][0],
    )

    Rt = []
    for frame_idx in (pbar := tqdm(range(NUM_FRAMES), desc=f"{video_path.stem}")):
        success, img = read_frame_from_source(frame_source, frame_idx)
        if not success:
            print(f"Failed to read frame {frame_idx} from {video_path}")
            break

        state = camera_tracker.track(
            frame_idx=frame_idx,
            frame=img,
            K=cameras["K"][frame_idx],
            dist_coeffs=cameras["k"][frame_idx],
        )
        yaw, pitch, roll = state.get_ypr()
        pbar.set_postfix_str(f"yaw={yaw:.1f}, pitch={pitch:.1f}, roll={roll:.1f}")
        Rt.append((state.R.copy(), state.t.copy()))

        for person in range(NUM_PERSONS):
            # decide which foot is in contact with the ground by checking which has lower y
            box = boxes[frame_idx, person]
            if np.isnan(box).any():
                continue

            skel_2d = skels_2d[frame_idx, person]

            IDX = np.argmax(skel_2d[:, 1])
            x, y = skel_2d[IDX]
            K = cameras["K"][frame_idx]
            k = cameras["k"][frame_idx]
            R, t = Rt[-1]
            o, d = ray_from_xy((x, y), K, R, t, k[0], k[1])
            intersection = intersection_over_plane(o, d)

            # convert from camera space to world space
            skel_3d = skels_3d[frame_idx, person]
            skel_3d = skel_3d @ R
            skel_3d = skel_3d - skel_3d[IDX] + intersection
            predictions[person, frame_idx] = skel_3d

    # fine-tune the translation to minimize reprojection error
    traj_3d, valid = fine_tune_translation(predictions, skels_2d, cameras, Rt, boxes)
    predictions[valid] = predictions[valid] + traj_3d.cpu().numpy()[:, None, :]
    for person in range(NUM_PERSONS):
        predictions[person] = smoothen(predictions[person])

    # update the camera parameters
    cameras["R"] = np.array([k[0] for k in Rt], dtype=np.float32)
    cameras["t"] = np.array([k[1] for k in Rt], dtype=np.float32)
    return predictions.astype(np.float32)


def load_sequences(sequences_file: Path | str) -> list[str]:
    """Accept either a text file or a direct sequence name/comma-separated names."""
    p = Path(sequences_file)
    if p.exists():
        with open(p) as f:
            sequences = f.read().splitlines()
        sequences = filter(lambda x: not x.startswith("#"), sequences)
        return [s.strip() for s in sequences if s.strip()]

    # Convenience for WorldPose one-sequence runs:
    # --sequences ARG_CRO_220001
    return [s.strip() for s in str(sequences_file).replace(",", "\n").splitlines() if s.strip()]


def load_skel3d(root: Path, sequence: str, source: str, variant: str, K: np.ndarray, pipeline_root: Path | None = None, skel3d_stage: str | None = None):
    """Return a (T, N, 15, 3) camera-space 3D skeleton in the 15-joint 'ours' order.

    source == 'sam3d': FIFA's data/skel_3d/{seq}.npy (OpenPose order -> remapped here)
    source == 'depth': data/outputs/{seq}/{seq}_skel_3d_<variant>.npz, stored as
                       [x_px, y_px, z_depth] in 'ours' order -> back-projected here.
    """
    if source == "sam3d":
        skel3d = np.load(root / "skel_3d" / f"{sequence}.npy")
        return skel3d[:, :, OPENPOSE_TO_OURS]                     # OpenPose -> ours

    # depth source: already in 'ours' order, but in image+depth space -> back-project
    if pipeline_root is not None and skel3d_stage is not None:
        p_root = Path(pipeline_root)
        if not p_root.is_absolute():
            p_root = Path.cwd() / p_root
        path = p_root / skel3d_stage / sequence / "npz" / f"{sequence}_skel_3d_{variant}.npz"
    else:
        path = root / "outputs" / sequence / f"{sequence}_skel_3d_{variant}.npz"

    if not path.exists():
        fallback = root / "outputs" / sequence / f"{sequence}_skel_3d_{variant}.npz"
        msg = f"3D skeleton file not found:\n  {path}\n"
        if path != fallback:
            msg += f"Fallback old location also possible if you omit --pipeline-root:\n  {fallback}\n"
        raise FileNotFoundError(msg)

    print(f"[{sequence}] 3D source: {path}")
    skel_xyz = np.load(path)["skel_3d"]                           # (T, N, 15, 3) [x, y, z]
    return backproject_to_camera(skel_xyz, K)                     # no joint remap


def main(
    sequences: list[str],
    output: Path | str,
    max_refine_interval: int,
    export_camera: bool,
    visualize: bool,
    source: str,
    variant: str,
    skel2d_mode: str,
    skel2d_variant: str | None,
    pipeline_root: Path | None = None,
    skel3d_stage: str | None = None,
):
    debug_stages = ["projection", "flow", "mask"] if visualize else []
    if export_camera:
        # keep calibration/debug output beside the requested submission output
        out_parent = Path(output).parent
        camera_dir = out_parent / "calibration"
        camera_dir.mkdir(parents=True, exist_ok=True)
    else:
        camera_dir = None

    root = Path("data/")
    solutions = {}
    for sequence in sequences:
        camera = dict(np.load(root / "cameras" / f"{sequence}.npz"))
        skel2d, skel2d_path = load_skel2d(root, sequence, skel2d_mode, variant, skel2d_variant)
        print(f"[{sequence}] 2D source: {skel2d_path}")
        boxes = np.load(root / "boxes" / f"{sequence}.npy")
        video_path = root / "videos" / f"{sequence}.mp4"

        # 3D source: SAM3D (remapped) or depth-lifted (back-projected). Either way the
        # result is camera-space (T, N, 15, 3) in 'ours' order -- the only thing swapped.
        skel3d = load_skel3d(root, sequence, source, variant, camera["K"], pipeline_root, skel3d_stage)

        # keep frame count aligned with boxes (pad/truncate defensively)
        NUM_FRAMES = boxes.shape[0]
        if len(skel3d) < NUM_FRAMES:
            pad = np.full((NUM_FRAMES - len(skel3d), *skel3d.shape[1:]), np.nan, np.float32)
            skel3d = np.concatenate([skel3d, pad], axis=0)
        elif len(skel3d) > NUM_FRAMES:
            skel3d = skel3d[:NUM_FRAMES]

        solutions[sequence] = process_sequence(
            cameras=camera,
            boxes=boxes,
            skels_2d=skel2d,                           # already remapped/loaded in 15-joint order
            skels_3d=skel3d,                           # already 'ours' 15 joints -> no remap
            video_path=video_path,
            tracker_options=CameraTrackerOptions(
                refine_interval=np.clip(NUM_FRAMES // 500, a_min=1, a_max=max_refine_interval),
                debug_stages=tuple(debug_stages),
            ),
        )

        if export_camera:
            camera_path = camera_dir / f"{sequence}.npz"
            np.savez(camera_path, **camera)

    if not output.parent.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **solutions)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequences", "-s", type=str, default="data/sequences_full.txt", help="Path to the sequences file"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default="output/submission_full.npz", help="Path to the output npz file"
    )
    parser.add_argument("--refine_interval", "-r", type=int, default=1, help="Interval to refine the camera pose")
    parser.add_argument("--visualize", "-v", action="store_true", help="Visualize the tracking results")
    parser.add_argument("--export_camera", "-c", action="store_true", help="Export the camera parameters")
    parser.add_argument("--source", choices=["depth", "sam3d"], default="depth",
                        help="3D skeleton source: your depth-lifted skeletons or FIFA's SAM3D.")
    parser.add_argument("--variant", default="rtmw_x1.25",
                        help="Which depth skel_3d file to use, e.g. hrnet_w32_384x288_x1.25.")
    parser.add_argument("--skel2d", choices=["fifa", "mine"], default="fifa",
                        help="2D skeleton source. Use 'mine' for data/outputs/<seq>/<seq>_skel_2d_<variant>.npy.")
    parser.add_argument("--skel2d_variant", default=None,
                        help="Optional 2D variant name. Default strips _mean/_point from --variant.")
    parser.add_argument("--pipeline-root", type=Path, default=None,
                        help="Optional new-pipeline root that contains <stage>/<seq>/npz/<seq>_skel_3d_<variant>.npz")
    parser.add_argument("--skel3d_stage", default=None,
                        help="Stage folder inside --pipeline-root, e.g. 02_rfoot_anchor")
    args = parser.parse_args()

    sequences = load_sequences(args.sequences)
    main(sequences, args.output, args.refine_interval, args.export_camera, args.visualize,
        args.source, args.variant, args.skel2d, args.skel2d_variant,
        args.pipeline_root, args.skel3d_stage)