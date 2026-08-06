#!/usr/bin/env python3
"""Estimate a simple vertical offset between rectified stereo image streams."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def shift_y(points, shift):
    shifted = points.copy()
    shifted[:, 1] += float(shift)
    return shifted


def frame_errors(sequence_path, frame_index, max_features):
    left_path = sequence_path / 'image_0' / f'{frame_index:06d}.png'
    right_path = sequence_path / 'image_1' / f'{frame_index:06d}.png'
    if not left_path.is_file() or not right_path.is_file():
        return None

    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        return None

    orb = cv2.ORB_create(nfeatures=max_features, fastThreshold=7)
    left_kp, left_desc = orb.detectAndCompute(left, None)
    right_kp, right_desc = orb.detectAndCompute(right, None)
    if left_desc is None or right_desc is None or not left_kp or not right_kp:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(left_desc, right_desc), key=lambda match: match.distance)
    if not matches:
        return None

    keep = matches[: min(len(matches), max_features)]
    left_pts = np.asarray([left_kp[m.queryIdx].pt for m in keep], dtype=np.float32)
    right_pts = np.asarray([right_kp[m.trainIdx].pt for m in keep], dtype=np.float32)
    disparities = left_pts[:, 0] - right_pts[:, 0]

    # Keep likely stereo correspondences. This avoids letting far-off ORB
    # cross-check matches dominate the offset estimate.
    valid = disparities > 1.0
    if np.count_nonzero(valid) < 8:
        valid = np.ones(len(keep), dtype=bool)
    return left_pts[valid], right_pts[valid]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence_path', type=Path)
    parser.add_argument('--frames', default='0,50,100,150,200')
    parser.add_argument('--min-shift', type=int, default=-20)
    parser.add_argument('--max-shift', type=int, default=20)
    parser.add_argument('--max-features', type=int, default=500)
    args = parser.parse_args()

    sequence_path = args.sequence_path.expanduser()
    frame_indices = [int(value) for value in args.frames.split(',') if value.strip()]
    pairs = []
    for frame_index in frame_indices:
        result = frame_errors(sequence_path, frame_index, args.max_features)
        if result is not None:
            pairs.append(result)

    if not pairs:
        raise SystemExit(f'No usable stereo matches found in {sequence_path}')

    print(f'sequence: {sequence_path}')
    print(f'usable frames: {len(pairs)}/{len(frame_indices)}')
    best = None
    for shift in range(args.min_shift, args.max_shift + 1):
        errors = []
        valid_count = 0
        for left_pts, right_pts in pairs:
            shifted_right = shift_y(right_pts, shift)
            y_errors = np.abs(left_pts[:, 1] - shifted_right[:, 1])
            errors.extend(y_errors.tolist())
            valid_count += int(np.count_nonzero(y_errors <= 3.0))
        if not errors:
            continue
        median = float(np.median(errors))
        p90 = float(np.percentile(errors, 90))
        row = (median, p90, -valid_count, shift)
        if best is None or row < best:
            best = row
        print(
            f'shift_right_y={shift:+d}',
            f'median={median:.3f}px',
            f'p90={p90:.3f}px',
            f'valid<=3px={valid_count}',
        )

    if best is not None:
        median, p90, negative_valid, shift = best
        print(
            'best:',
            f'shift_right_y={shift:+d}',
            f'median={median:.3f}px',
            f'p90={p90:.3f}px',
            f'valid<=3px={-negative_valid}',
        )


if __name__ == '__main__':
    main()
