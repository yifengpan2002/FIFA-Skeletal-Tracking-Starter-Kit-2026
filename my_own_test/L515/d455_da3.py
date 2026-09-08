"""
d455_da3.py — run DA3 metric depth on the D455 RGB frames, save the depth maps.

  python d455_da3.py --rgb my_own_test/D455/RGB_Frames --out my_own_test/D455/da3_depth \
      --focal 640   # RGB-stream focal in px; only affects absolute scale (aligned compare removes it)
"""
import argparse, glob, os, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image

def find_da3():
    for base in (Path.cwd(), *Path.cwd().parents):
        r = base / "Depth-Anything-3"
        if r.exists():
            sys.path.insert(0, str(r)); sys.path.insert(0, str(r/"src")); return
find_da3()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--focal", type=float, default=None,
                    help="RGB focal in px for the DA3 metric conversion. If omitted, saves RAW "
                         "DA3 output (fine for affine-aligned comparison). NOTE: D455 RGB at "
                         "1280x720 has HFOV ~69deg -> fx ~= 930 px, NOT 640. Prefer the real "
                         "intrinsics from the camera over any guess.")
    ap.add_argument("--only", default=None,
                    help="only process frames listed in this keypoints.csv (its 'image' column). "
                         "Avoids running DA3 on frames you have not annotated.")
    args = ap.parse_args()

    keep = None
    if args.only:
        import csv as _csv
        with open(args.only, newline="", encoding="utf-8") as fh:
            keep = {Path(r["image"]).stem for r in _csv.DictReader(fh)}
        print(f"restricting to {len(keep)} annotated frames")

    from depth_anything_3.api import DepthAnything3
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthAnything3.from_pretrained(args.model).to(dev).eval()
    is_metric = "METRIC" in args.model.upper() and "NESTED" not in args.model.upper()

    files = sorted(glob.glob(os.path.join(args.rgb,"*.png"))+glob.glob(os.path.join(args.rgb,"*.jpg")))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    store = {}
    for fp in files:
        name = Path(fp).stem
        if keep is not None and name not in keep:
            continue
        bgr = cv2.imread(fp); Hf, Wf = bgr.shape[:2]
        pred = model.inference([Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))])
        d = pred.depth[0]
        if hasattr(d, "cpu"): d = d.cpu().numpy()
        d = np.asarray(d, np.float32)
        if is_metric and args.focal is not None:
            Hd, Wd = d.shape[:2]
            f_eff = args.focal * Wd / Wf            # focal at DA3 processing resolution
            d = f_eff * d / 300.0
        store[name] = d
    np.savez_compressed(out/"da3_depth.npz", **store)
    print(f"saved {len(store)} depth maps -> {out/'da3_depth.npz'}  "
          f"({'metric' if (is_metric and args.focal) else 'raw'} units)")

if __name__ == "__main__":
    main()