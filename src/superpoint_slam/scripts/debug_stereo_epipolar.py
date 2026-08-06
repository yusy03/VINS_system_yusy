#!/usr/bin/env python3
"""Diagnose vertical epipolar error on a rectified stereo image sequence."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_projection(calib_path, name):
    for line in calib_path.read_text(encoding='utf-8').splitlines():
        if not line.startswith(name + ':'):
            continue
        values = [float(v) for v in line.split(':', 1)[1].split()]
        if len(values) != 12:
            raise RuntimeError(f'Invalid {name} projection in {calib_path}')
        return np.asarray(values, dtype=np.float64).reshape(3, 4)
    raise RuntimeError(f'Missing {name} in {calib_path}')


def draw_debug(left, right, left_pts, right_pts, errors, output_path, max_lines=120):
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    canvas[: right.shape[0], left.shape[1] :] = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)

    if len(errors) == 0:
        cv2.imwrite(str(output_path), canvas)
        return

    order = np.argsort(errors)
    step = max(1, len(order) // max_lines)
    for idx in order[::step][:max_lines]:
        lp = tuple(np.round(left_pts[idx]).astype(int))
        rp_raw = np.round(right_pts[idx]).astype(int)
        rp = (int(rp_raw[0] + left.shape[1]), int(rp_raw[1]))
        err = float(errors[idx])
        color = (60, 220, 60) if err <= 1.5 else (0, 180, 255) if err <= 5.0 else (0, 60, 255)
        cv2.circle(canvas, lp, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, rp, 3, color, -1, cv2.LINE_AA)
        cv2.line(canvas, lp, rp, color, 1, cv2.LINE_AA)

    for y in range(0, h, 40):
        cv2.line(canvas, (0, y), (w, y), (100, 100, 100), 1)
    cv2.imwrite(str(output_path), canvas)


def analyze_frame(sequence_path, frame_index, output_dir, max_features):
    left_path = sequence_path / 'image_0' / f'{frame_index:06d}.png'
    right_path = sequence_path / 'image_1' / f'{frame_index:06d}.png'
    if not left_path.is_file() or not right_path.is_file():
        raise RuntimeError(f'Missing frame {frame_index:06d} in {sequence_path}')

    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise RuntimeError(f'Failed to read frame {frame_index:06d}')

    orb = cv2.ORB_create(nfeatures=max_features, fastThreshold=7)
    lk, ld = orb.detectAndCompute(left, None)
    rk, rd = orb.detectAndCompute(right, None)
    if ld is None or rd is None or not lk or not rk:
        return {
            'frame': frame_index,
            'matches': 0,
            'median_y_error': float('nan'),
            'valid_positive_disparity': 0,
        }

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(ld, rd)
    matches = sorted(matches, key=lambda m: m.distance)
    if not matches:
        return {
            'frame': frame_index,
            'matches': 0,
            'median_y_error': float('nan'),
            'valid_positive_disparity': 0,
        }

    keep = matches[: min(len(matches), max_features)]
    left_pts = np.asarray([lk[m.queryIdx].pt for m in keep], dtype=np.float32)
    right_pts = np.asarray([rk[m.trainIdx].pt for m in keep], dtype=np.float32)
    y_errors = np.abs(left_pts[:, 1] - right_pts[:, 1])
    disparities = left_pts[:, 0] - right_pts[:, 0]
    valid_positive = int(np.count_nonzero((y_errors <= 1.5) & (disparities > 1.0)))

    output_dir.mkdir(parents=True, exist_ok=True)
    draw_debug(
        left,
        right,
        left_pts,
        right_pts,
        y_errors,
        output_dir / f'epipolar_debug_{frame_index:06d}.png',
    )
    return {
        'frame': frame_index,
        'matches': len(keep),
        'median_y_error': float(np.median(y_errors)),
        'p90_y_error': float(np.percentile(y_errors, 90)),
        'valid_positive_disparity': valid_positive,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence_path', type=Path)
    parser.add_argument('--frames', default='0,50,100,150,200')
    parser.add_argument('--output-dir', type=Path, default=Path('results/stereo_epipolar_debug'))
    parser.add_argument('--max-features', type=int, default=400)
    args = parser.parse_args()

    sequence_path = args.sequence_path.expanduser()
    calib_path = sequence_path / 'calib.txt'
    if calib_path.is_file():
        p0 = read_projection(calib_path, 'P0')
        p1 = read_projection(calib_path, 'P1')
        baseline = -p1[0, 3] / p1[0, 0] if p1[0, 0] != 0.0 else float('nan')
        print(
            'calib:',
            f'fx={p0[0, 0]:.6f}',
            f'fy={p0[1, 1]:.6f}',
            f'cx={p0[0, 2]:.6f}',
            f'cy={p0[1, 2]:.6f}',
            f'baseline={baseline:.6f}',
        )

    frame_indices = [int(v.strip()) for v in args.frames.split(',') if v.strip()]
    rows = [
        analyze_frame(sequence_path, frame_index, args.output_dir, args.max_features)
        for frame_index in frame_indices
    ]
    for row in rows:
        print(
            f"frame={row['frame']:06d}",
            f"matches={row['matches']}",
            f"median_y_error={row['median_y_error']:.3f}",
            f"p90_y_error={row.get('p90_y_error', float('nan')):.3f}",
            f"valid_positive_disparity={row['valid_positive_disparity']}",
        )
    print(f'debug images: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
