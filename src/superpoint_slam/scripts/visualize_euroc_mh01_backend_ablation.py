#!/usr/bin/env python3
"""Plot EuRoC MH01 backend ablations with GT and VINS-Fusion."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


PROFILES = (
    ('frontend_only', 'Deep frontend only'),
    ('motion_ba', '+ Motion BA'),
    ('sliding_window_ba', '+ Sliding-window BA'),
    ('full_backend', '+ Loop closure / PGO'),
)


def nearest_index(timestamps, timestamp, tolerance):
    index = int(np.searchsorted(timestamps, timestamp))
    candidates = [i for i in (index - 1, index) if 0 <= i < len(timestamps)]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(timestamps[i] - timestamp))
    return best if abs(timestamps[best] - timestamp) <= tolerance else None


def rigid_align(source, target):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def load_gt(poses_path, times_path):
    poses = np.loadtxt(poses_path, dtype=np.float64).reshape(-1, 3, 4)
    times = np.loadtxt(times_path, dtype=np.float64).reshape(-1)
    count = min(len(poses), len(times))
    return poses[:count, :, 3], times[:count]


def load_deep(path):
    positions = []
    times = []
    first_stamp = None
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.DictReader(csv_file):
            if not row.get('frame_stamp_ns'):
                continue
            stamp = int(row['frame_stamp_ns']) * 1.0e-9
            if first_stamp is None:
                first_stamp = stamp
            if row.get('vio_updated') != '1':
                continue
            positions.append([
                float(row['pose_x_m']),
                float(row['pose_y_m']),
                float(row['pose_z_m']),
            ])
            times.append(stamp - first_stamp)
    return np.asarray(positions), np.asarray(times)


def first_camera_timestamp(path):
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.reader(line for line in csv_file if not line.startswith('#')):
            if row:
                return int(row[0]) * 1.0e-9
    raise RuntimeError(f'No camera timestamps in {path}')


def load_vins(path, camera_start):
    positions = []
    times = []
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.reader(csv_file):
            if len(row) < 4:
                continue
            times.append(float(row[0]) - camera_start)
            positions.append([float(row[1]), float(row[2]), float(row[3])])
    return np.asarray(positions), np.asarray(times)


def align_and_measure(positions, times, gt, gt_times, tolerance, rpe_delta):
    source = []
    target = []
    matched_times = []
    for position, timestamp in zip(positions, times):
        index = nearest_index(gt_times, timestamp, tolerance)
        if index is None:
            continue
        source.append(position)
        target.append(gt[index])
        matched_times.append(timestamp)
    if len(source) < 3:
        raise RuntimeError(f'Only {len(source)} timestamp pairs were available')

    source = np.asarray(source)
    target = np.asarray(target)
    matched_times = np.asarray(matched_times)
    rotation, translation = rigid_align(source, target)
    aligned_all = (rotation @ positions.T).T + translation
    aligned = (rotation @ source.T).T + translation
    errors = np.linalg.norm(aligned - target, axis=1)

    rpe_errors = []
    for start, timestamp in enumerate(matched_times):
        index = int(np.searchsorted(matched_times, timestamp + rpe_delta))
        candidates = [i for i in (index - 1, index) if start < i < len(matched_times)]
        if not candidates:
            continue
        end = min(candidates, key=lambda i: abs(matched_times[i] - timestamp - rpe_delta))
        if abs(matched_times[end] - timestamp - rpe_delta) > 0.1:
            continue
        estimate_delta = aligned[end] - aligned[start]
        target_delta = target[end] - target[start]
        rpe_errors.append(np.linalg.norm(estimate_delta - target_delta))

    return aligned_all, {
        'ate': float(np.sqrt(np.mean(errors ** 2))),
        'rpe': (
            float(np.sqrt(np.mean(np.asarray(rpe_errors) ** 2)))
            if rpe_errors else float('nan')
        ),
        'coverage': 100.0 * len(source) / len(gt_times),
    }


def plot(args):
    gt, gt_times = load_gt(args.converted_gt, args.converted_times)
    camera_start = first_camera_timestamp(args.euroc_camera_csv)
    trajectories = [('Ground truth', gt, '#202020', 2.4)]
    measurements = []

    vins, vins_times = load_vins(args.vins_csv, camera_start)
    aligned_vins, vins_metrics = align_and_measure(
        vins, vins_times, gt, gt_times, args.max_time_diff, args.rpe_delta_sec
    )
    trajectories.append(('VINS-Fusion', aligned_vins, '#2196f3', 1.6))
    measurements.append(('VINS', vins_metrics))

    colors = ('#ef5350', '#ab47bc', '#ff9800', '#2e7d32')
    for (profile, label), color in zip(PROFILES, colors):
        path = Path(args.results_dir) / f'mh01_ablation_{profile}.csv'
        if not path.is_file():
            continue
        positions, times = load_deep(path)
        aligned, result = align_and_measure(
            positions, times, gt, gt_times, args.max_time_diff, args.rpe_delta_sec
        )
        trajectories.append((label, aligned, color, 1.25))
        measurements.append((label, result))

    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.55, 1.0))
    top = fig.add_subplot(grid[:, 0])
    side = fig.add_subplot(grid[0, 1])
    bars = fig.add_subplot(grid[1, 1])

    for label, points, color, width in trajectories:
        top.plot(points[:, 0], points[:, 1], label=label, color=color, linewidth=width)
        side.plot(points[:, 0], points[:, 2], label=label, color=color, linewidth=width)
    top.set_title('EuRoC MH01 trajectory (top view)')
    top.set_xlabel('x [m]')
    top.set_ylabel('y [m]')
    top.axis('equal')
    top.grid(alpha=0.25)
    top.legend(fontsize=9)
    side.set_title('Trajectory (side view)')
    side.set_xlabel('x [m]')
    side.set_ylabel('z [m]')
    side.axis('equal')
    side.grid(alpha=0.25)

    labels = [label for label, _ in measurements]
    x = np.arange(len(labels))
    ate = [result['ate'] for _, result in measurements]
    rpe = [result['rpe'] for _, result in measurements]
    width = 0.36
    bars.bar(x - width / 2, ate, width, label='ATE RMSE [m]', color='#455a64')
    bars.bar(x + width / 2, rpe, width, label='RPE 1 s RMSE [m]', color='#80cbc4')
    bars.set_xticks(x, labels, rotation=18, ha='right')
    bars.set_title('Accuracy (lower is better)')
    bars.grid(axis='y', alpha=0.25)
    bars.legend(fontsize=9)
    for index, (_, result) in enumerate(measurements):
        bars.text(
            index,
            max(ate[index], rpe[index]) + max(ate + rpe) * 0.03,
            f"cov. {result['coverage']:.1f}%",
            ha='center',
            va='bottom',
            fontsize=8,
        )

    fig.suptitle('VINS-Fusion vs custom backend ablation', fontsize=16)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f'Saved visualization: {output.resolve()}')
    print(f'Loaded {len(measurements) - 1}/{len(PROFILES)} ablation profiles')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='results/deep_vo_euroc')
    parser.add_argument('--vins-csv', default='results/vins_fusion_euroc_mh01/vio.csv')
    parser.add_argument('--converted-gt', default='results/euroc_kitti_like/poses/00.txt')
    parser.add_argument(
        '--converted-times',
        default='results/euroc_kitti_like/sequences/00/times.txt',
    )
    parser.add_argument(
        '--euroc-camera-csv',
        default=str(
            Path.home()
            / 'datasets/EuRoC/machine_hall/MH_01_easy/mav0/cam0/data.csv'
        ),
    )
    parser.add_argument('--max-time-diff', type=float, default=0.02)
    parser.add_argument('--rpe-delta-sec', type=float, default=1.0)
    parser.add_argument(
        '--output',
        default='results/plots/euroc_mh01_backend_ablation.png',
    )
    plot(parser.parse_args())


if __name__ == '__main__':
    main()
