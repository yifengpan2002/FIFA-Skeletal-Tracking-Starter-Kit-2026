"""
extract_frames.py — split a colour AVI into PNG frames named to match the depth files.

The naming matters: compare_da3_vs_d455.py pairs color_NNNNN with depth_NNNNN, so the
extracted frames must carry the same index as the depth file for the same instant.

  # every frame
  python extract_frames.py --video 20260801-123416_color.avi --out RGB_Frames

  # only the frames you intend to annotate
  python extract_frames.py --video 20260801-123416_color.avi --out RGB_Frames --every 30
  python extract_frames.py --video 20260801-123416_color.avi --out RGB_Frames --frames 0,30,60,90

  # take indices from the depth folder, so the two sets cannot drift apart
  python extract_frames.py --video 20260801-123416_color.avi --out RGB_Frames \
      --match-depth 20260801-123416_depth --every 30
"""

import argparse
import glob
import re
from pathlib import Path

try:
    import cv2
except ImportError:
    raise SystemExit("pip install opencv-python")


def depth_indices(folder):
    """Pull the numeric index out of each depth filename, in order."""
    files = sorted(
        glob.glob(str(Path(folder) / "*.npy"))
        + glob.glob(str(Path(folder) / "*.png"))
    )
    out = []
    for f in files:
        m = re.findall(r"(\d+)", Path(f).stem)
        if m:
            out.append((int(m[-1]), Path(f).name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None,
                    help="session stem, e.g. 20260801-123416. Derives the video, the depth "
                         "folder and the output folder from it.")
    ap.add_argument("--root", default=".", help="folder holding the session files")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None,
                    help="output folder. Defaults to <session>_rgb, matching the "
                         "<session>_depth naming so sessions cannot collide.")
    ap.add_argument("--prefix", default="color")
    ap.add_argument("--digits", type=int, default=5)
    ap.add_argument("--every", type=int, default=1, help="keep every Nth frame")
    ap.add_argument("--frames", default=None, help="explicit comma-separated indices")
    ap.add_argument("--match-depth", default=None,
                    help="depth folder; take frame indices from those filenames")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root)

    # ---- resolve paths -------------------------------------------------
    if args.session:
        video = root / f"{args.session}_color.avi"
        if args.match_depth is None:
            cand = root / f"{args.session}_depth"
            if cand.is_dir():
                args.match_depth = str(cand)
    elif args.video:
        video = Path(args.video)
    else:
        raise SystemExit("give either --session or --video")

    if not video.exists():
        raise SystemExit(f"video not found: {video}")

    if args.out:
        out = Path(args.out)
    else:
        # 20260801-123416_color.avi -> 20260801-123416_rgb, next to the depth folder
        stem = video.stem
        base = stem[:-len("_color")] if stem.endswith("_color") else stem
        out = video.parent / f"{base}_rgb"
    out.mkdir(parents=True, exist_ok=True)
    print(f"output folder: {out}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{video.name}: {w}x{h}, {total} frames")

    # decide which indices to keep
    if args.frames:
        wanted = sorted({int(v) for v in args.frames.split(",") if v.strip()})
    elif args.match_depth:
        di = depth_indices(args.match_depth)
        if not di:
            raise SystemExit(f"no indexed depth files in {args.match_depth}")
        print(f"depth folder supplies {len(di)} indices "
              f"({di[0][0]}..{di[-1][0]}) from names like {di[0][1]}")
        wanted = [idx for k, (idx, _) in enumerate(di) if k % args.every == 0]
    else:
        end = args.end if args.end is not None else total
        wanted = list(range(args.start, end, args.every))

    wanted = [i for i in wanted if 0 <= i < total] if total > 0 else wanted
    print(f"extracting {len(wanted)} frames")

    written = 0
    idx = 0
    wanted_set = set(wanted)
    # sequential read is far faster and more reliable than seeking on AVI
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted_set:
            name = f"{args.prefix}_{idx:0{args.digits}d}.png"
            cv2.imwrite(str(out / name), frame)
            written += 1
        idx += 1
    cap.release()

    print(f"wrote {written} PNGs -> {out}")
    if written != len(wanted):
        print(f"  !! expected {len(wanted)}; the video ended at frame {idx}")
    if written:
        first = sorted(out.glob(f"{args.prefix}_*.png"))[0].name
        print(f"  example: {first}")
        print(f"  pairs with: {first.replace(args.prefix, 'depth').replace('.png', '.npy')}")


if __name__ == "__main__":
    main()