"""
d455_hrnet.py — run HRNet-w32 wholebody (133 kp) on the D455 RGB frames, using the
SAME inline-config loader as worldpose_hrnet_wholebody_eval.py (identical weights).

Single person in a corridor -> full-frame box, no detector needed. Saves:
  <out>/joints2d.npz            name -> (133,3): x, y, confidence
  <out>/overlay/<name>.png      RGB with the 17 body joints drawn

  python d455_hrnet.py --rgb my_own_test/D455/RGB_Frames --out my_own_test/D455/hrnet
  python d455_hrnet.py --rgb ... --out ... --tag hrnet_w32_256x192   # smaller/faster
"""
import argparse, glob, os
from pathlib import Path
import numpy as np
import cv2

HRNET_MODELS = {
    'hrnet_w32_256x192': {
        'input_size': (192, 256), 'heatmap_size': (48, 64),
        'checkpoint': 'https://download.openmmlab.com/mmpose/top_down/hrnet/'
                      'hrnet_w32_coco_wholebody_256x192-853765cd_20200918.pth'},
    'hrnet_w32_384x288': {
        'input_size': (288, 384), 'heatmap_size': (72, 96),
        'checkpoint': 'https://download.openmmlab.com/mmpose/top_down/hrnet/'
                      'hrnet_w32_coco_wholebody_384x288-78cacac3_20200922.pth'},
}

# body-17 flip + skeleton for drawing / dataset_meta (133-kp meta trimmed to what inference needs)
_BODY_FLIP = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
def _wholebody_flip():
    body=_BODY_FLIP; foot=[20,21,22,17,18,19]
    face_local=[16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,26,25,24,23,22,21,20,19,18,17,
                27,28,29,30,35,34,33,32,31,45,44,43,42,47,46,39,38,37,36,41,40,
                54,53,52,51,50,49,48,59,58,57,56,55,64,63,62,61,60,67,66,65]
    face=[i+23 for i in face_local]; lhand=list(range(112,133)); rhand=list(range(91,112))
    return body+foot+face+lhand+rhand
_WB_FLIP=_wholebody_flip()
_BODY_SIG=[0.026,0.025,0.025,0.035,0.035,0.079,0.079,0.072,0.072,0.062,0.062,0.107,0.107,0.087,0.087,0.089,0.089]
_FOOT_SIG=[0.068,0.066,0.066,0.092,0.094,0.094]
_FACE_SIG=[0.042]*68; _HAND_SIG=[0.029]*42
WB_META=dict(dataset_name='coco_wholebody', num_keypoints=133,
    keypoint_id2name={i:f'kp_{i}' for i in range(133)},
    keypoint_name2id={f'kp_{i}':i for i in range(133)},
    upper_body_ids=[0,1,2,3,4,5,6,7,8,9,10]+list(range(23,133)),
    lower_body_ids=[11,12,13,14,15,16,17,18,19,20,21,22],
    flip_indices=_WB_FLIP,
    flip_pairs=[[i,j] for i,j in enumerate(_WB_FLIP) if i<j],
    skeleton_links=[], sigmas=_BODY_SIG+_FOOT_SIG+_FACE_SIG+_HAND_SIG)

DRAW_EDGES = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),
              (11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]


def build_cfg(input_size, heatmap_size):
    from mmengine.config import Config
    codec = dict(type='MSRAHeatmap', input_size=input_size, heatmap_size=heatmap_size, sigma=2)
    return Config(dict(
        default_scope='mmpose',
        model=dict(type='TopdownPoseEstimator',
            data_preprocessor=dict(type='PoseDataPreprocessor',
                mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], bgr_to_rgb=True),
            backbone=dict(type='HRNet', in_channels=3, extra=dict(
                stage1=dict(num_modules=1,num_branches=1,block='BOTTLENECK',num_blocks=(4,),num_channels=(64,)),
                stage2=dict(num_modules=1,num_branches=2,block='BASIC',num_blocks=(4,4),num_channels=(32,64)),
                stage3=dict(num_modules=4,num_branches=3,block='BASIC',num_blocks=(4,4,4),num_channels=(32,64,128)),
                stage4=dict(num_modules=3,num_branches=4,block='BASIC',num_blocks=(4,4,4,4),num_channels=(32,64,128,256)))),
            head=dict(type='HeatmapHead', in_channels=32, out_channels=133,
                deconv_out_channels=None, loss=dict(type='KeypointMSELoss', use_target_weight=True), decoder=codec),
            test_cfg=dict(flip_test=True, flip_mode='heatmap', shift_heatmap=True)),
        test_dataloader=dict(dataset=dict(pipeline=[
            dict(type='LoadImage'), dict(type='GetBBoxCenterScale'),
            dict(type='TopdownAffine', input_size=input_size), dict(type='PackPoseInputs')]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="hrnet_w32_384x288", choices=list(HRNET_MODELS))
    ap.add_argument("--det-thr", type=float, default=0.3)
    args = ap.parse_args()

    from mmpose.apis import init_model, inference_topdown
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    info = HRNET_MODELS[args.tag]
    model = init_model(build_cfg(info['input_size'], info['heatmap_size']), info['checkpoint'], device=dev)
    model.dataset_meta = WB_META
    print(f"Loaded HRNet-w32 ({args.tag}) on {dev}, 133 wholebody keypoints")

    files = sorted(glob.glob(os.path.join(args.rgb,"*.png"))+glob.glob(os.path.join(args.rgb,"*.jpg")))
    if not files:
        raise SystemExit(f"no images in {args.rgb}")
    out = Path(args.out); (out/"overlay").mkdir(parents=True, exist_ok=True)

    store = {}
    for fp in files:
        name = Path(fp).stem
        img = cv2.imread(fp); H, W = img.shape[:2]
        box = np.array([[0,0,W,H]], np.float32)
        res = inference_topdown(model, img, box, bbox_format="xyxy")
        kp = res[0].pred_instances.keypoints[0]
        sc = res[0].pred_instances.keypoint_scores[0]
        store[name] = np.concatenate([kp, sc[:,None]], 1).astype(np.float32)   # (133,3)
        vis = img.copy()
        for a,b in DRAW_EDGES:
            if sc[a]>args.det_thr and sc[b]>args.det_thr:
                cv2.line(vis, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), (0,255,0), 2)
        for j in range(17):
            if sc[j]>args.det_thr:
                cv2.circle(vis, tuple(kp[j].astype(int)), 3, (0,0,255), -1)
        cv2.imwrite(str(out/"overlay"/f"{name}.png"), vis)

    np.savez_compressed(out/"joints2d.npz", **store)
    print(f"saved {len(store)} frames -> {out/'joints2d.npz'}  (each (133,3): x,y,conf)")
    print(f"overlays -> {out/'overlay'}")

if __name__ == "__main__":
    main()