"""
rescale_depth_to_da3_resolution.py

Fix for DA3METRIC depth that was scaled with the FULL-RES camera focal.
DA3 computes depth at its own downscaled resolution (e.g. 504x280), so the focal
in `metric = focal * raw / 300` must be in THAT resolution, not the full 1920x1080.
Using the full-res focal over-scales depth by frame_W/depth_W (~3.8x for 1920->504).

Since depth is linear in focal, the correct depth = saved_depth * (depth_res / full_res),
a constant per-axis ratio. This rescales every data/depth/*.npz in place.

*** LINEAR CORRECTION — RUN EXACTLY ONCE. ***
If unsure, copy data/depth somewhere first, or just re-run the preprocessing with the
fixed get_depth_map instead.

  python rescale_depth_to_da3_resolution.py
"""
import glob
import os
import numpy as np

FRAME_W, FRAME_H = 1920, 1080          # source frame size (full-res that K refers to)
DEPTH_GLOB = "data/depth/*.npz"

files = sorted(glob.glob(DEPTH_GLOB))
if not files:
    raise SystemExit(f"No depth files matched {DEPTH_GLOB} — run from the project root.")

print(f"Found {len(files)} depth file(s). Rescaling to DA3 processing resolution.\n")
for f in files:
    d = np.load(f)
    arrs = {k: d[k].copy() for k in d.files}   # materialize before overwriting
    d.close()

    sample = arrs[next(iter(arrs))]
    Hd, Wd = sample.shape[:2]
    ratio = 0.5 * (Wd / FRAME_W + Hd / FRAME_H)   # ~0.261 for 504x280 from 1920x1080

    out = {k: (v * ratio).astype(np.float32) for k, v in arrs.items()}
    np.savez_compressed(f, **out)
    print(f"  {os.path.basename(f):32s}  x{ratio:.4f}   (depth {Hd}x{Wd}, {len(out)} frames)")

print("\nDone. Now re-run:  python extract_3d_from_depth.py")
print("(Do NOT run this script again on the same files — it would scale twice.)")
