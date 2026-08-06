#!/usr/bin/env python3
"""Summarize and visualize an oCamS P3 trajectory run."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy


def read_anchor(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def read_vins_csv(path):
    poses = []
    if not path.is_file():
        return poses
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            values = [item for item in line.strip().split(',') if item]
            if len(values) < 8:
                continue
            try:
                timestamp = float(values[0])
                xyz = np.array([float(values[1]), float(values[2]), float(values[3])])
                qwxyz = [float(values[4]), float(values[5]), float(values[6]), float(values[7])]
            except ValueError:
                continue
            qxyzw = np.array([qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0]], dtype=np.float64)
            poses.append((timestamp, xyz, qxyzw))
    return poses


def numeric_column(rows, field):
    values = []
    for row in rows:
        value = row.get(field)
        if value in (None, ''):
            continue
        try:
            values.append(float(value))
        except ValueError:
            pass
    return values


def stats(values):
    if not values:
        return None
    values = sorted(values)
    return {
        'mean': sum(values) / len(values),
        'p5': values[int(0.05 * (len(values) - 1))],
        'p50': values[len(values) // 2],
        'p95': values[int(0.95 * (len(values) - 1))],
        'min': values[0],
        'max': values[-1],
    }


def trajectory_stats(poses):
    if len(poses) < 2:
        return {
            'poses': len(poses),
            'net_m': 0.0,
            'path_m': 0.0,
            'step_mean_m': 0.0,
            'step_p95_m': 0.0,
            'step_max_m': 0.0,
            'big_steps_gt_8cm': 0,
        }
    points = [pose[1] for pose in poses]
    steps = [float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:])]
    sorted_steps = sorted(steps)
    return {
        'poses': len(poses),
        'net_m': float(np.linalg.norm(points[-1] - points[0])),
        'path_m': float(sum(steps)),
        'step_mean_m': float(sum(steps) / len(steps)),
        'step_p95_m': sorted_steps[int(0.95 * (len(sorted_steps) - 1))],
        'step_max_m': max(steps),
        'big_steps_gt_8cm': sum(step > 0.08 for step in steps),
    }


def write_kitti_trajectory(path, poses):
    with path.open('w', encoding='utf-8') as handle:
        for _, xyz, qxyzw in poses:
            rotation = R_scipy.from_quat(qxyzw).as_matrix()
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = rotation
            matrix[:3, 3] = xyz
            handle.write(' '.join(f'{value:.12g}' for value in matrix[:3, :4].reshape(-1)))
            handle.write('\n')


def draw_trajectory(path, poses):
    canvas = np.full((900, 1200, 3), 24, dtype=np.uint8)
    if len(poses) < 2:
        cv2.putText(canvas, 'No trajectory poses', (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 230), 2)
        cv2.imwrite(str(path), canvas)
        return

    points = np.asarray([pose[1] for pose in poses], dtype=np.float64)
    xy = points[:, [0, 1]]
    center = xy.mean(axis=0)
    span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1.0e-6)
    scale = min(1000.0 / span[0], 700.0 / span[1])
    screen = (xy - center) * scale
    screen[:, 0] += canvas.shape[1] * 0.5
    screen[:, 1] = canvas.shape[0] * 0.55 - screen[:, 1]
    screen = np.round(screen).astype(np.int32)

    for a, b in zip(screen, screen[1:]):
        cv2.line(canvas, tuple(a), tuple(b), (255, 190, 80), 2, cv2.LINE_AA)
    cv2.circle(canvas, tuple(screen[0]), 7, (80, 255, 120), -1)
    cv2.circle(canvas, tuple(screen[-1]), 7, (80, 120, 255), -1)

    info = trajectory_stats(poses)
    lines = [
        'oCamS P3 Trajectory',
        f'poses: {info["poses"]}',
        f'net: {info["net_m"]:.3f} m',
        f'path: {info["path_m"]:.3f} m',
        f'step p95/max: {info["step_p95_m"]:.3f} / {info["step_max_m"]:.3f} m',
        f'big steps >8cm: {info["big_steps_gt_8cm"]}',
    ]
    y = 44
    for index, line in enumerate(lines):
        font_scale = 0.95 if index == 0 else 0.62
        color = (245, 245, 245) if index == 0 else (190, 190, 190)
        cv2.putText(canvas, line, (32, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2 if index == 0 else 1, cv2.LINE_AA)
        y += 38 if index == 0 else 27
    cv2.imwrite(str(path), canvas)


def format_stats(stat):
    if stat is None:
        return '-'
    return (
        f'mean={stat["mean"]:.2f}, p50={stat["p50"]:.2f}, '
        f'p95={stat["p95"]:.2f}, min={stat["min"]:.2f}, max={stat["max"]:.2f}'
    )


def quality_notes(trajectory, key_stats):
    notes = []
    epi = key_stats.get('stereo_epipolar_error_px')
    depth = key_stats.get('valid_depth_points')
    processing = key_stats.get('processing_time_ms')
    if epi is not None and epi['p50'] > 2.0:
        notes.append(
            f'Median stereo epipolar error is {epi["p50"]:.2f}px; '
            'stereo rectification/calibration is likely limiting VO stability.'
        )
    if depth is not None and depth['p5'] < 20.0:
        notes.append(
            f'Low-depth frames exist (valid depth p5={depth["p5"]:.1f}); '
            'pose jumps can occur when few reliable stereo points remain.'
        )
    if trajectory['big_steps_gt_8cm'] > max(10, trajectory['poses'] * 0.02):
        notes.append(
            f'Trajectory has {trajectory["big_steps_gt_8cm"]} steps larger than 8cm; '
            'this run should be treated as unstable for quantitative claims.'
        )
    if processing is not None and processing['p95'] > 1000.0:
        notes.append(
            f'Processing p95 is {processing["p95"]:.1f}ms; frame drops may affect tracking.'
        )
    return notes or ['No automatic quality warnings.']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anchor-csv', required=True)
    parser.add_argument('--vio-csv', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    anchor_csv = Path(args.anchor_csv).expanduser()
    vio_csv = Path(args.vio_csv).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_anchor(anchor_csv)
    poses = read_vins_csv(vio_csv)
    trajectory = trajectory_stats(poses)
    key_stats = {
        'keypoints_left': stats(numeric_column(rows, 'keypoints_left')),
        'stereo_matches': stats(numeric_column(rows, 'stereo_matches')),
        'valid_depth_points': stats(numeric_column(rows, 'valid_depth_points')),
        'stereo_epipolar_error_px': stats(numeric_column(rows, 'stereo_epipolar_error_px')),
        'processing_time_ms': stats(numeric_column(rows, 'processing_time_ms')),
    }
    notes = quality_notes(trajectory, key_stats)

    kitti_path = output_dir / 'P3-A4_trajectory_kitti.txt'
    figure_path = output_dir / 'P3-A4_trajectory.png'
    report_path = output_dir / 'P3-A4_summary.md'
    write_kitti_trajectory(kitti_path, poses)
    draw_trajectory(figure_path, poses)

    lines = [
        '# oCamS P3 Result Summary',
        '',
        f'- Anchor CSV: `{anchor_csv}`',
        f'- VINS CSV: `{vio_csv}`',
        f'- RViz trajectory: `{kitti_path}`',
        f'- Figure: `{figure_path}`',
        '',
        '## Trajectory',
        '',
        '| Metric | Value |',
        '|---|---:|',
        f'| Poses | {trajectory["poses"]} |',
        f'| Net displacement | {trajectory["net_m"]:.3f} m |',
        f'| Path length | {trajectory["path_m"]:.3f} m |',
        f'| Step mean | {trajectory["step_mean_m"]:.4f} m |',
        f'| Step p95 | {trajectory["step_p95_m"]:.4f} m |',
        f'| Step max | {trajectory["step_max_m"]:.4f} m |',
        f'| Big steps > 8 cm | {trajectory["big_steps_gt_8cm"]} |',
        '',
        '## Frontend',
        '',
        '| Field | Summary |',
        '|---|---|',
    ]
    for field, stat in key_stats.items():
        lines.append(f'| {field} | {format_stats(stat)} |')
    lines.extend([
        '',
        '## Quality Notes',
        '',
    ])
    lines.extend(f'- {note}' for note in notes)
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print('# oCamS P3 Result')
    print(f'poses: {trajectory["poses"]}')
    print(f'net/path: {trajectory["net_m"]:.3f} m / {trajectory["path_m"]:.3f} m')
    print(
        f'step mean/p95/max: {trajectory["step_mean_m"]:.4f} / '
        f'{trajectory["step_p95_m"]:.4f} / {trajectory["step_max_m"]:.4f} m'
    )
    print(f'big steps >8cm: {trajectory["big_steps_gt_8cm"]}')
    for field, stat in key_stats.items():
        print(f'{field}: {format_stats(stat)}')
    print('quality notes:')
    for note in notes:
        print(f'- {note}')
    print(f'Report: {report_path}')
    print(f'Figure: {figure_path}')
    print(f'RViz trajectory: {kitti_path}')


if __name__ == '__main__':
    main()
