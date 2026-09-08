from pathlib import Path
import numpy as np

seq = "ARG_CRO_220001"
var = "hrnet_w32_384x288_x1.25_crop_rfootz"
fallback_var = "hrnet_w32_384x288_x1.25_mean"

base = Path("new pipeline/pad0/02_rfoot_anchor") / seq / "npz"
inp = base / f"{seq}_skel_3d_{var}.npz"
fallback = Path("data/outputs") / seq / f"{seq}_skel_3d_{fallback_var}.npz"
out = base / f"{seq}_skel_3d_{var}_filled.npz"

if out.exists():
    raise SystemExit(f"Output exists, not overwriting: {out}")

a = np.load(inp)["skel_3d"].astype("float32")
b = np.load(fallback)["skel_3d"].astype("float32")

if a.shape != b.shape:
    raise SystemExit(f"Shape mismatch: {a.shape} vs {b.shape}")

before_nan = int(np.isnan(a).sum())

mask = ~np.isfinite(a)
a[mask] = b[mask]

after_nan = int(np.isnan(a).sum())
bad_hips = int((~np.isfinite(a[..., [7, 8], :]).all(axis=(2, 3))).sum())

names = np.array([
    "nose", "Rshoulder", "Lshoulder", "Relbow", "Lelbow",
    "Rwrist", "Lwrist", "Rhip", "Lhip", "Rknee",
    "Lknee", "Rankle", "Lankle", "Rfoot", "Lfoot",
])

np.savez_compressed(out, skel_3d=a, joint_names=names)

print("[OK] saved:", out)
print("NaN before:", before_nan)
print("NaN after :", after_nan)
print("bad Rhip/Lhip slots after:", bad_hips)
