"""

How to use, 
- Download poses, camera and videos (you can find them in the onedrive worldpose folder) to folder worldpose/
    download SMPL_MALE.pkl and save in human_models folder (find in the the one drive, this is necessary to calculate joints from worldpose dataset)
    Clone and install sam3dbody, update variable SAM3D_REPO with correct path

    
Run the following steps, 
--step 0 ; precomputes worldpose dataset 45 joints estimation for a video sequence (all_persons and all frames)
--step 1 ; Obtains 3d and 2d skeleton from sam3dbody.
    1st Calculates player bounding boxes based on joint position, then runs sam3dbody inference per bb
    Saves skel_2d (full image px), skel_3d (body-space root-relative), joint_coords (MHR root-relative), and boxes as npy.
--step 2 ; runs baseline pipeline using the tracked camera (estimated by CameraTracker, initialised from GT frame 0).
--step 3 ; Evaluate against WorldPose GT:
     - Global MPJPE (mm): predicted mid-hip vs SMPL pelvis world position
     - Local  MPJPE (mm): root-relative predicted joints vs root-relative SMPL GT joints
     - 2D reprojection (px): project world predictions through GT camera,
                              compare to SAM3D pred_keypoints_2d

        Dependencies
        pip install smplx                      
"""

import sys
import argparse
import types
from pathlib import Path

import numpy as np
import cv2
import torch
from tqdm import trange

REPO       = Path(__file__).parent
SAM3D_REPO = Path("C:/Users/IVSLab/Documents/ypan179-sport research/fifa-skeletal-traking-solution-dev/sam-3d-body")
sys.path.insert(0, str(SAM3D_REPO))
sys.path.insert(0, str(REPO))

ALL_SEQS = sorted(p.stem for p in (REPO / "worldpose" / "poses").glob("*.npz"))
SEQ      = ALL_SEQS[0]   # overridden by --seq at runtime
WP_ROOT  = REPO / "worldpose"
SMPL_PKL  = REPO / "human_models/SMPL_MALE.pkl"
SMPLX_DIR = REPO / "human_models"   # smplx.create expects the folder, not the file
OUT_DIR = WP_ROOT / "worldpose_eval_predictions"
MAX_FRAMES = 100000

# ---------------------------------------------------------------------------
# Joint mappings
# ---------------------------------------------------------------------------

# MHR keypoint indices for our 15 joints:
# 0=nose, 5=Lshoulder, 6=Rshoulder, 7=Lelbow, 8=Relbow,
# 9=Lhip, 10=Rhip, 11=Lknee, 12=Rknee, 13=Lankle, 14=Rankle,
# 15=Lbigtoe, 18=Rbigtoe, 41=Rwrist, 62=Lwrist
# Our 15: nose, Rshoulder, Lshoulder, Relbow, Lelbow, Rwrist, Lwrist,
#         Rhip, Lhip, Rknee, Lknee, Rankle, Lankle, Rfoot, Lfoot
MHR_TO_OUR15 = [0, 6, 5, 8, 7, 41, 62, 10, 9, 12, 11, 14, 13, 18, 15]

# SMPL 24 joint index -> our 15 joints
# Head=15, R_Shoulder=17, L_Shoulder=16, R_Elbow=19, L_Elbow=18,
# R_Wrist=21, L_Wrist=20, R_Hip=2, L_Hip=1, R_Knee=5, L_Knee=4,
# R_Ankle=8, L_Ankle=7, R_Foot=11, L_Foot=10
SMPL_TO_OUR15 = [15, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 11, 10]

# MHR -> Body25 index mapping (for saving in challenge format)
MHR_TO_BODY25_IDX = [
    0,   # 0  Nose
    69,  # 1  Neck
    6,   # 2  RShoulder
    8,   # 3  RElbow
    41,  # 4  RWrist
    5,   # 5  LShoulder
    7,   # 6  LElbow
    62,  # 7  LWrist
    -1,  # 8  MidHip (avg Rhip=10, Lhip=9)
    10,  # 9  RHip
    12,  # 10 RKnee
    14,  # 11 RAnkle
    9,   # 12 LHip
    11,  # 13 LKnee
    13,  # 14 LAnkle
    2,   # 15 REye
    1,   # 16 LEye
    4,   # 17 REar
    3,   # 18 LEar
    15,  # 19 LBigToe
    16,  # 20 LSmallToe
    17,  # 21 LHeel
    18,  # 22 RBigToe
    19,  # 23 RSmallToe
    20,  # 24 RHeel
]
OPENPOSE_TO_OURS = [0, 2, 5, 3, 6, 4, 7, 9, 12, 10, 13, 11, 14, 22, 19]

# SMPLX raw output joint indices -> our 15 joints
# Raw SMPLX body joints: 0=Pelvis, 1=L_Hip, 2=R_Hip, 4=L_Knee, 5=R_Knee,
#   7=L_Ankle, 8=R_Ankle, 16=L_Shoulder, 17=R_Shoulder, 18=L_Elbow, 19=R_Elbow,
#   20=L_Wrist, 21=R_Wrist; extra keypoints: 55=Nose, 60=L_Big_toe, 63=R_Big_toe
SMPLX_RAW_TO_OUR15 = [55, 17, 16, 19, 18, 21, 20, 2, 1, 5, 4, 8, 7, 63, 60]


def mhr_to_body25(kpt):
    """(P, 70+, D) MHR keypoints -> (P, 25, D) Body25 format."""
    P, _, D = kpt.shape
    out = np.zeros((P, 25, D))
    for b25, mhr in enumerate(MHR_TO_BODY25_IDX):
        if mhr == -1:
            out[:, b25] = (kpt[:, 10] + kpt[:, 9]) / 2
        elif mhr < kpt.shape[1]:
            out[:, b25] = kpt[:, mhr]
    return out



# Step 0 — Precompute GT SMPL joint positions  


def step0_precompute_joints(poses, out_dir):
    """Run SMPL forward pass for all (person, frame) pairs and save world-space
    joint positions as (N, T, 45, 3) float32.  output is used by step1_extract for tight bounding boxes.
    """
    print("Loading SMPL model...")
    smpl = load_smpl()

    N, T = poses["transl"].shape[:2]
    joints = np.full((N, T, 45, 3), np.nan, dtype=np.float32)

    for p in range(N):
        for f in trange(T, desc=f"Person {p:02d}"):
            if np.isnan(poses["transl"][p, f]).any():
                continue
            joints[p, f] = smpl_joints_world(smpl, poses, p, f)

    out_path = out_dir / f"{SEQ}_gt_joints.npy"
    np.save(out_path, joints)
    print(f"Saved {out_path}  shape={joints.shape}")


# Step 1 - Compute player bounding box and skeleton

def generate_boxes_from_joints(R, t, K, k, gt_joints_frame, H, W, pad=0.08):
    """Compute tight 2D bounding boxes from projected SMPL joint positions.

    Args:
        gt_joints_frame: (N, 45, 3) world-space SMPL joints for one frame.
                         NaN rows indicate invisible / missing players.
        pad: fractional padding added on each side of the tight joint bbox.

    Returns:
        boxes: (N, 4) float xyxy, NaN where player is not visible.
    """
    N = len(gt_joints_frame)
    boxes = np.full((N, 4), np.nan)
    rvec, _ = cv2.Rodrigues(R)
    for p in range(N):
        jts = gt_joints_frame[p, :24]   # first 24 = standard SMPL body joints
        if np.isnan(jts).any():
            continue
        depth = float((R @ jts[0] + t)[2])   # pelvis depth check
        if depth <= 0:
            continue
        pts, _ = cv2.projectPoints(
            jts.astype(np.float64), rvec,
            t.astype(np.float64), K.astype(np.float64), k.astype(np.float64),
        )
        pts = pts.reshape(-1, 2)             # (24, 2)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        # Add proportional padding on all sides
        pw = (x2 - x1) * pad
        ph = (y2 - y1) * pad
        x1 = max(0,     x1 - pw)
        y1 = max(0,     y1 - ph)
        x2 = min(W - 1, x2 + pw)
        y2 = min(H - 1, y2 + ph)
        if x2 - x1 >= 5 and y2 - y1 >= 5:
            boxes[p] = [x1, y1, x2, y2]
    return boxes



def step1_extract(cam, poses, video_path, out_dir):
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf


    transl = poses["transl"]        # (N, T, 3)
    NUM_PERSONS, NUM_FRAMES = transl.shape[:2]
    NUM_FRAMES = min(NUM_FRAMES, MAX_FRAMES)

    # Load precomputed GT joints for tight skeleton-based bounding boxes
    gt_joints_path = out_dir / f"{SEQ}_gt_joints.npy"
    if gt_joints_path.exists():
        gt_joints_all = np.load(gt_joints_path)   # (N, T_full, 45, 3)
        print(f"Loaded GT joints {gt_joints_all.shape} — using tight skeleton boxes")
    else:
        gt_joints_all = None
        print("No precomputed GT joints found; using pelvis-based boxes. "
              "Run --step 0 first for tighter boxes.")

    skel_2d      = np.full((NUM_FRAMES, NUM_PERSONS, 25, 2), np.nan)
    skel_3d      = np.full((NUM_FRAMES, NUM_PERSONS, 25, 3), np.nan)
    joint_coords = np.full((NUM_FRAMES, NUM_PERSONS, 70, 3), np.nan)
    boxes_out    = np.full((NUM_FRAMES, NUM_PERSONS, 4), np.nan)

    model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
    estimator  = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)

    n_swaps = 0
    cap = cv2.VideoCapture(str(video_path))
    for frame_idx in trange(NUM_FRAMES, desc="SAM3D extract"):
        ret, frame = cap.read()
        if not ret:
            print(f"  Failed at frame {frame_idx}")
            break

        H, W = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        R = cam["R"][frame_idx]
        t = cam["t"][frame_idx]
        K = cam["K"][frame_idx]
        k = cam["k"][frame_idx]

        if gt_joints_all is not None:
            boxes = generate_boxes_from_joints(
                R, t, K, k, gt_joints_all[:, frame_idx], H, W
            )
        else:
            print('generate_boxes')

        boxes_out[frame_idx] = boxes

        valid_idx = np.where(~np.isnan(boxes[:, 0]))[0]
        if len(valid_idx) == 0:
            continue

        cam_int = torch.from_numpy(K).float().cuda().reshape(1, 3, 3)
        try:
            results = estimator.process_one_image(
                frame_rgb, bboxes=boxes[valid_idx],
                cam_int=cam_int, inference_type="body",
            )
        except Exception as e:
            print(f"  SAM3D error frame {frame_idx}: {e}")
            continue

        assigned = dict(zip(valid_idx, results))

        for person_idx, result in assigned.items():
            jc  = result["pred_joint_coords"]  # body-space (sam3d eval only)
            k3d = result["pred_keypoints_3d"]  # camera-space (pipeline), matches preprocess.py
            k2d = result["pred_keypoints_2d"]  # image-space 2D

            n = min(70, jc.shape[0])
            joint_coords[frame_idx, person_idx, :n] = jc[:n]
            skel_3d[frame_idx, person_idx] = mhr_to_body25(k3d[None])[0]
            skel_2d[frame_idx, person_idx] = mhr_to_body25(k2d[None])[0]

    cap.release()

    np.save(out_dir / f"{SEQ}_skel_2d.npy",      skel_2d)
    np.save(out_dir / f"{SEQ}_skel_3d.npy",      skel_3d)
    np.save(out_dir / f"{SEQ}_joint_coords.npy", joint_coords)
    np.save(out_dir / f"{SEQ}_boxes.npy",         boxes_out)
    print(f"Saved skel_2d{skel_2d.shape}, skel_3d{skel_3d.shape}, "
          f"joint_coords{joint_coords.shape}, boxes{boxes_out.shape}")





def step2_predict(cam, skel_2d, skel_3d, boxes_out, out_dir, tag=""):
    from main import intersection_over_plane, ray_from_xy, fine_tune_translation
    from lib.postprocess import smoothen

    NUM_FRAMES, NUM_PERSONS = boxes_out.shape[:2]
    NUM_FRAMES= min(NUM_FRAMES, NUM_FRAMES)

    skels_2d_15 = skel_2d[:, :, OPENPOSE_TO_OURS, :]   # (T, N, 15, 2)
    skels_3d_15 = skel_3d[:, :, OPENPOSE_TO_OURS, :]   # (T, N, 15, 3)

    predictions = np.full((NUM_PERSONS, NUM_FRAMES, 15, 3), np.nan)
    Rt = [(cam["R"][f].copy(), cam["t"][f].copy()) for f in range(NUM_FRAMES)]

    for frame_idx in trange(NUM_FRAMES, desc="Grounding"):
        #print(frame_idx)
        R, t = Rt[frame_idx]
        K    = cam["K"][frame_idx]
        k    = cam["k"][frame_idx]

        for person_idx in range(NUM_PERSONS):
            box = boxes_out[frame_idx, person_idx]
            if np.isnan(box).any():
                continue
            s2d = skels_2d_15[frame_idx, person_idx]
            s3d = skels_3d_15[frame_idx, person_idx]
            if np.isnan(s2d).any() or np.isnan(s3d).any():
                continue

            IDX = np.argmax(s2d[:, 1])
            x, y = s2d[IDX]
            o, d = ray_from_xy((x, y), K, R, t, k[0], k[1])
            if abs(d[2]) < 1e-8:
                continue
            intersection = intersection_over_plane(o, d)

            skel_world = s3d @ R
            skel_world = skel_world - skel_world[IDX] + intersection
            predictions[person_idx, frame_idx] = skel_world

    # fine_tune_translation expects cameras dict with K, k and Rt list
    #cameras_for_ft = {"K": cam["K"], "k": cam["k"]}
    cameras_for_ft = {"K": cam["K"][:NUM_FRAMES], "k": cam["k"][:NUM_FRAMES]} #fine_tune_translation only uses K and k
    #Rt = Rt[:MAX_FRAMES]
    traj_3d, valid = fine_tune_translation(
        predictions, skels_2d_15, cameras_for_ft, Rt, boxes_out
    )
    predictions[valid] += traj_3d.cpu().numpy()[:, None, :]

    #Smoothen filter
    for p in range(NUM_PERSONS):
        predictions[p] = smoothen(predictions[p])

    np.save(out_dir / f"{SEQ}_predictions{tag}.npy", predictions)
    print(f"Saved predictions{tag}: {predictions.shape}")
    return predictions



# Step 2 SMPL — Ground SMPLest-X predictions to world space

def step2_smpl(pred_poses_path, cam, out_dir, tag="_smpl"):
    """Convert SMPLest-X crop-camera predictions to world-space joint positions.

    pred_poses_path: path to the .npz saved by inference_mod.py, containing:
        global_orient (N, T, 3), body_poses (N, T, 63), transl (N, T, 3),
        betas (N, 10), bboxes_xywh (N, T, 4), focal (2,), princpt (2,),
        input_body_shape (2,)
    """
    import smplx as smplx_lib
    from main import intersection_over_plane, ray_from_xy, fine_tune_translation
    from lib.postprocess import smoothen

    pred = dict(np.load(pred_poses_path))
    focal            = pred["focal"]             # (2,) virtual camera focal length
    princpt          = pred["princpt"]           # (2,) virtual camera principal point
    input_body_shape = pred["input_body_shape"]  # (2,) h, w  of model input crop
    bboxes_xywh      = pred["bboxes_xywh"]       # (N, T, 4) xywh processed crop bbox

    N, T = pred["transl"].shape[:2]
    NUM_FRAMES = min(T, cam["R"].shape[0])

    print("Loading SMPLX model...")
    smplx_model = smplx_lib.create(
        str(SMPLX_DIR), model_type="smplx", gender="neutral",
        use_pca=False, batch_size=1,
    )

    # joints in virtual camera space and their 2D projections in full image pixels
    skel_camspace = np.full((NUM_FRAMES, N, 15, 3), np.nan)
    skel_2d_15    = np.full((NUM_FRAMES, N, 15, 2), np.nan)

    for frame_idx in trange(NUM_FRAMES, desc="SMPLX forward"):
        for person_idx in range(N):
            transl_p = pred["transl"][person_idx, frame_idx]
            if np.isnan(transl_p).any():
                continue
            bbox = bboxes_xywh[person_idx, frame_idx]   # (x, y, w, h)
            if np.isnan(bbox).any():
                continue

            out = smplx_model(
                betas        = torch.tensor(pred["betas"][person_idx:person_idx+1],                       dtype=torch.float32),
                global_orient= torch.tensor(pred["global_orient"][person_idx, frame_idx:frame_idx+1],     dtype=torch.float32),
                body_pose    = torch.tensor(pred["body_poses"][person_idx, frame_idx:frame_idx+1],        dtype=torch.float32),
                transl       = torch.tensor(transl_p[None],                                               dtype=torch.float32),
            )
            joints_all = out.joints[0].detach().numpy()              # (J, 3) virtual cam space
            joints_15  = joints_all[SMPLX_RAW_TO_OUR15]             # (15, 3)
            skel_camspace[frame_idx, person_idx] = joints_15

            # Virtual crop camera for this bbox
            # (same formula as inference_mod.py rendering code)
            focal_v   = np.array([focal[0] / input_body_shape[1] * bbox[2],
                                   focal[1] / input_body_shape[0] * bbox[3]])
            princpt_v = np.array([princpt[0] / input_body_shape[1] * bbox[2] + bbox[0],
                                   princpt[1] / input_body_shape[0] * bbox[3] + bbox[1]])

            px = focal_v[0] * joints_15[:, 0] / joints_15[:, 2] + princpt_v[0]
            py = focal_v[1] * joints_15[:, 1] / joints_15[:, 2] + princpt_v[1]
            skel_2d_15[frame_idx, person_idx] = np.stack([px, py], axis=1)

    # Grounding: same ray-cast approach as step2_predict
    predictions = np.full((N, NUM_FRAMES, 15, 3), np.nan)
    Rt = [(cam["R"][f].copy(), cam["t"][f].copy()) for f in range(NUM_FRAMES)]

    for frame_idx in trange(NUM_FRAMES, desc="Grounding SMPLX"):
        R, t = Rt[frame_idx]
        K = cam["K"][frame_idx]
        k = cam["k"][frame_idx]

        for person_idx in range(N):
            s2d = skel_2d_15[frame_idx, person_idx]
            s3d = skel_camspace[frame_idx, person_idx]
            if np.isnan(s2d).any() or np.isnan(s3d).any():
                continue

            IDX = np.argmax(s2d[:, 1])   # lowest point in image (highest y)
            x, y = s2d[IDX]
            o, d = ray_from_xy((x, y), K, R, t, k[0], k[1])
            if abs(d[2]) < 1e-8:
                continue
            intersection = intersection_over_plane(o, d)

            skel_world = s3d @ R
            skel_world = skel_world - skel_world[IDX] + intersection
            predictions[person_idx, frame_idx] = skel_world

    # Build validity mask from predictions (replaces boxes_out for fine_tune)
    valid_pred = ~np.isnan(predictions).any(axis=-1).any(axis=-1)  # (N, T)
    boxes_ft = np.full((NUM_FRAMES, N, 4), np.nan)
    boxes_ft[valid_pred.T] = [0, 0, 1, 1]   # dummy non-NaN to mark valid entries

    cameras_for_ft = {"K": cam["K"][:NUM_FRAMES], "k": cam["k"][:NUM_FRAMES]}
    traj_3d, valid = fine_tune_translation(predictions, skel_2d_15, cameras_for_ft, Rt, boxes_ft)
    predictions[valid] += traj_3d.cpu().numpy()[:, None, :]

    for p in range(N):
        predictions[p] = smoothen(predictions[p])

    np.save(out_dir / f"{SEQ}_predictions{tag}.npy", predictions)
    np.save(out_dir / f"{SEQ}_smplx_skel_2d{tag}.npy", skel_2d_15)
    print(f"Saved predictions{tag}: {predictions.shape}")
    return predictions



# Step 3 — Evaluate  GT and baseline result error

def load_smpl():
    """Load SMPL with chumpy compatibility stub."""
    ch_mod = types.ModuleType("chumpy")
    ch_mod.__path__ = []
    ch_ch  = types.ModuleType("chumpy.ch")

    class Ch(np.ndarray):
        def __new__(cls, data=None, *_, **__):
            return np.asarray(data if data is not None else []).view(cls)
        def __array_finalize__(self, _): pass
        @property
        def r(self): return np.asarray(self)

    ch_mod.Ch = Ch
    ch_mod.array = lambda x, *_, **__: np.asarray(x).view(Ch)
    ch_ch.Ch = Ch
    sys.modules["chumpy"]    = ch_mod
    sys.modules["chumpy.ch"] = ch_ch

    import smplx
    return smplx.create(str(SMPL_PKL), model_type="smpl", gender="male", batch_size=1)


def smpl_joints_world(smpl_model, poses, person_idx, frame_idx):
    """SMPL forward pass for one (person, frame) -> (45, 3) world
      joint positions."""
    out = smpl_model(
        betas         = torch.tensor(poses["betas"][person_idx:person_idx+1],               dtype=torch.float32),
        global_orient = torch.tensor(poses["global_orient"][person_idx, frame_idx:frame_idx+1], dtype=torch.float32),
        body_pose     = torch.tensor(poses["body_pose"][person_idx, frame_idx:frame_idx+1],     dtype=torch.float32),
        transl        = torch.tensor(poses["transl"][person_idx, frame_idx:frame_idx+1],        dtype=torch.float32),
    )
    return out.joints[0].detach().numpy()   # (45, 3) world coords





def step3_evaluate(cam, poses, predictions, boxes_out, out_dir, tag=""):
    print("\nLoading SMPL model...")
    smpl = load_smpl()

    skel_2d    = np.load(out_dir / f"{SEQ}_skel_2d.npy")   # (T, N, 25, 2)
    skel_2d_15 = skel_2d[:, :, OPENPOSE_TO_OURS, :]         # (T, N, 15, 2)

    NUM_PERSONS, NUM_FRAMES = predictions.shape[:2]
    NUM_FRAMES= min(NUM_FRAMES, MAX_FRAMES)


    global_errors     = []
    local_errors      = []
    reproj_errors     = []
    per_p_global = np.full((NUM_PERSONS, NUM_FRAMES), np.nan)
    per_p_local  = np.full((NUM_PERSONS, NUM_FRAMES), np.nan)
    per_p_reproj = np.full((NUM_PERSONS, NUM_FRAMES), np.nan)

    for frame_idx in trange(NUM_FRAMES, desc="Evaluating"):
        #GT parameters fto measure reproj error
        R   = cam["R"][frame_idx]
        t   = cam["t"][frame_idx]
        K   = cam["K"][frame_idx]
        k   = cam["k"][frame_idx]
        rvec, _ = cv2.Rodrigues(R)

        for person_idx in range(NUM_PERSONS):
            if np.isnan(boxes_out[frame_idx, person_idx, 0]):
                continue
            pred_world = predictions[person_idx, frame_idx]   # (15, 3)
            if np.isnan(pred_world).any():
                continue

            gt_transl = poses["transl"][person_idx, frame_idx]
            if np.isnan(gt_transl).any():
                continue

            # GT joint positions in world space via SMPL forward pass
            gt_joints    = smpl_joints_world(smpl, poses, person_idx, frame_idx)  # (45, 3)
            gt_joints_15 = gt_joints[SMPL_TO_OUR15]                               # (15, 3)

            # --- Global MPJPE 
            # distance between hips
            # pred_midhip = pred_world[[7, 8]].mean(axis=0)
            # gt_pelvis   = gt_joints[0]                        # SMPL joint 0 = pelvis
            # g_err = np.linalg.norm(pred_midhip - gt_pelvis) * 1000
            # --- Global MPJPE 
            g_err = np.linalg.norm(pred_world - gt_joints_15, axis=-1).mean() * 1000
            global_errors.append(g_err)
            per_p_global[person_idx, frame_idx] = g_err

            # --- Local MPJPE 
            # relative joint distance
            pred_root  = pred_world[[7, 8]].mean(axis=0)
            gt_root    = gt_joints_15[[7, 8]].mean(axis=0)
            pred_local = pred_world - pred_root
            gt_local   = gt_joints_15 - gt_root
            l_err = np.linalg.norm(pred_local - gt_local, axis=-1).mean() * 1000
            local_errors.append(l_err)
            per_p_local[person_idx, frame_idx] = l_err

            # --- 2D reprojection vs SAM3D 2D 
            proj, _ = cv2.projectPoints(
                pred_world.astype(np.float64), rvec,
                t.astype(np.float64), K.astype(np.float64), k.astype(np.float64),
            )
            proj   = proj.reshape(-1, 2)
            sam_2d = skel_2d_15[frame_idx, person_idx]
            if not np.isnan(sam_2d).any():
                r_err = np.linalg.norm(proj - sam_2d, axis=-1).mean()
                reproj_errors.append(r_err)
                per_p_reproj[person_idx, frame_idx] = r_err

    def row(label, vals):
        v = np.array(vals)
        print(f"  {label:<42} mean={np.mean(v):>8.1f}  "
              f"median={np.median(v):>7.1f}  p95={np.percentile(v,95):>7.1f}")

    print(f"\n{'='*70}")
    print(f"SUMMARY  ({len(global_errors)} valid (frame, person) pairs)")
    print(f"{'='*70}")
    row("Global MPJPE  (pred midhip vs GT pelvis) mm", global_errors)
    row("Local  MPJPE  (root-relative vs SMPL GT) mm", local_errors)
    row("2D reprojection (world -> px vs SAM3D)   px", reproj_errors)

    for title, arr in [("GLOBAL MPJPE (mm)", per_p_global),
                        ("LOCAL  MPJPE (mm)", per_p_local),
                        ("2D REPROJECTION (px)", per_p_reproj)]:
        print(f"\n{'='*70}")
        print(f"PER-PERSON {title}")
        print(f"{'='*70}")
        print(f"  {'P':>3}  {'N':>5}  {'Mean':>8}  {'Median':>8}  {'P95':>8}")
        for p in range(NUM_PERSONS):
            v  = arr[p]
            ok = ~np.isnan(v)
            if ok.sum() == 0:
                continue
            print(f"  {p:>3}  {ok.sum():>5}  {np.mean(v[ok]):>8.1f}  "
                  f"{np.median(v[ok]):>8.1f}  {np.percentile(v[ok],95):>8.1f}")

    np.save(out_dir / f"{SEQ}_global_errors{tag}.npy", per_p_global)
    np.save(out_dir / f"{SEQ}_local_errors{tag}.npy",  per_p_local)
    np.save(out_dir / f"{SEQ}_reproj_errors{tag}.npy", per_p_reproj)
    print(f"\nError arrays saved to {out_dir}")


from worldpose_viz import step_viz, step_topk_viz, step_hip_scatter, step_trajectory, step_anchor_scatter, step_anchor_trajectory
def _run_one_seq(seq, step, out_dir, args):
    """Run a single step for one sequence.  Updates the module-level SEQ."""
    global SEQ
    SEQ = seq

    cam   = dict(np.load(WP_ROOT / "camera" / f"{seq}.npz"))
    poses = dict(np.load(WP_ROOT / "poses"  / f"{seq}.npz"))

    if step == "0":
        step0_precompute_joints(poses, out_dir)
        return

    if step == "1":
        step1_extract(cam, poses, WP_ROOT / "video" / f"{seq}.mp4", out_dir)
        return

    skel_2d   = np.load(out_dir / f"{seq}_skel_2d.npy")
    skel_3d   = np.load(out_dir / f"{seq}_skel_3d.npy")
    boxes_out = np.load(out_dir / f"{seq}_boxes.npy")

    if step == "viz":
        tag = "_smpl" if args.method == "smpl" else "_tracked"
        step_viz(seq, poses, out_dir, args.frames, args.persons, tag=tag)

    elif step == "scatter":
        step_hip_scatter(seq, out_dir, args.persons, tag_smpl="_smpl")

    elif step == "traj":
        step_trajectory(seq, out_dir, args.persons, tag_tracked="_tracked", tag_smpl="_smpl")

    elif step == "anchor_scatter":
        step_anchor_scatter(seq, out_dir, cam, args.persons, tag_smpl="_smpl")

    elif step == "anchor_traj":
        step_anchor_trajectory(seq, out_dir, args.persons, tag_tracked="_tracked", tag_smpl="_smpl")

    elif step == "topk":
        tag = "_smpl" if args.method == "smpl" else "_tracked"
        step_topk_viz(seq, cam, poses, out_dir,
                      WP_ROOT / "video" / f"{seq}.mp4",
                      k=args.k, metric=args.metric, category=args.category, tag=tag)

    elif step == "23":
        from main import process_sequence, CameraTrackerOptions
        num_frames = boxes_out.shape[0]
        refine_interval = max(1, num_frames // 500)
        predictions = process_sequence(
            boxes=boxes_out,
            cameras=cam,
            skels_3d=skel_3d[:, :, OPENPOSE_TO_OURS, :],
            skels_2d=skel_2d[:, :, OPENPOSE_TO_OURS, :],
            video_path=WP_ROOT / "video" / f"{seq}.mp4",
            tracker_options=CameraTrackerOptions(
                refine_interval=refine_interval,
                debug_stages=(),
            ),
        )
        # cam["R"] and cam["t"] are updated in-place by process_sequence; save for reuse
        np.save(out_dir / f"{seq}_predictions_tracked.npy", predictions)
        np.savez(out_dir / f"{seq}_cameras_tracked.npz", **cam)
        step3_evaluate(cam, poses, predictions, boxes_out, out_dir, tag="_tracked")

    elif step == "3":
        predictions = np.load(out_dir / f"{seq}_predictions_tracked.npy")
        step3_evaluate(cam, poses, predictions, boxes_out, out_dir, tag="_tracked")

    elif step == "smpl":
        tracked_cam_path = out_dir / f"{seq}_cameras_tracked.npz"
        if not tracked_cam_path.exists():
            print(f"Tracked camera not found: {tracked_cam_path}\nRun --step 23 first.")
            return
        cam.update(dict(np.load(tracked_cam_path)))
        predictions = step2_smpl(args.pred_smpl, cam, out_dir, tag="_smpl")
        step3_evaluate(cam, poses, predictions, boxes_out, out_dir, tag="_smpl")
            


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step", choices=["0", "1", "23", "3", "smpl", "viz", "topk",
                           "scatter", "traj", "anchor_scatter", "anchor_traj"],
        help=("0=precompute GT joints  |  1=SAM3D extract  |  "
              "23=predict+evaluate  |  3=evaluate only  |  "
              "smpl=ground SMPLest-X predictions + evaluate  |  "
              "viz=visualize  |  topk=visualize topk worst errors  |  "
              "scatter=2D hip error over time  |  traj=world-space hip trajectory  |  "
              "anchor_scatter=anchor joint 2D error  |  anchor_traj=anchor joint world trajectory")
    )
    parser.add_argument(
        "--seq", default="ARG_CRO_220001",
        choices=ALL_SEQS + ["all"],
        help="Sequence to process, or 'all' to loop over every sequence "
    )
    ## visualization options!!
    parser.add_argument("--frames",  type=int, nargs="+", default=[25, 50, 75],
                        help="Frame indices to visualize (--step viz only)")
    parser.add_argument("--persons", type=int, nargs="+", default=[0, 1, 2],
                        help="Person indices to visualize (--step viz only)")
    parser.add_argument("--k",      type=int, default=5,
                        help="Number of worst cases to visualize (--step topk)")
    parser.add_argument("--metric", choices=["global", "local", "reproj"], default="global",
                        help="Error metric to rank by (--step topk)")
    parser.add_argument(
        "--category", default="all",
        choices=["all", "small", "large", "reentry", "high_reproj", "edge"],
        help=(
            "Filter frames before ranking (--step topk only):  "
            "small=far players, small bounding box  |  "
            "large=close players, larger bounding box |  "
            "reentry= where player enters frame, frames after a NaN gap  |  "
            "high_reproj= high reprojection error, SAM3D fit failures (reproj>5px)  |  "
            "edge=box within 80px of frame border"
        )
    )

    parser.add_argument(
        "--pred-smpl", default=None,
        help="Path to SMPLest-X predictions .npz (required for --step smpl)"
    )
    parser.add_argument(
        "--method", choices=["sam3d", "smpl"], default="smpl",
        help="Which predictions to visualize for --step viz/topk: sam3d=_tracked, smpl=_smpl"
    )

    args = parser.parse_args()

    out_dir = OUT_DIR / f"{args.seq}"
    out_dir.mkdir(exist_ok=True) 

    if args.seq == "all":
        seqs = ALL_SEQS 
    else:
        seqs = [args.seq]
    
    if args.seq == "all" and args.step in ("viz", "topk", "smpl", "scatter", "traj", "anchor_scatter", "anchor_traj"):
        print(f"--seq all is not supported for --step {args.step}. "
              f"Run per-sequence with --seq <name>.")
        return

    for seq in seqs:
        seq_out_dir = OUT_DIR / seq

        # Skip sequences without required files
        video_path = WP_ROOT / "video" / f"{seq}.mp4"
        skel_path = seq_out_dir / f"{seq}_skel_2d.npy"
        if not video_path.exists() or not skel_path.exists():
            print(f"Skipping {seq} — missing video or skel_2d.npy")
            continue

        if len(seqs) > 1:
            print(f"\n{'─'*60}")
            print(f"  Processing {seq}")
            print(f"{'─'*60}")
        _run_one_seq(seq, args.step, seq_out_dir, args)





if __name__ == "__main__":
    main()
