#!/usr/bin/env python3
"""Export an oCamS image sequence segment as an MP4 preview."""

import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--frame-count", type=int, default=1200)
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()

    image_dir = args.sequence_dir / "image_0"
    images = sorted(image_dir.glob("*.png"))
    selected = images[args.start_index:args.start_index + args.frame_count]
    if not selected:
        raise RuntimeError(f"No frames selected from {image_dir}")

    first = cv2.imread(str(selected[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        raise RuntimeError(f"Cannot read {selected[0]}")

    height, width = first.shape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {args.output}")

    written = 0
    for path in selected:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != first.shape:
            continue
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        written += 1
    writer.release()
    print(f"Wrote {written} frames at {args.fps:.1f} fps to {args.output}")


if __name__ == "__main__":
    main()
