#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np

from compare_euroc_deep_vins import (
    load_euroc_ground_truth, load_first_camera_timestamp, load_kitti_poses,
    load_relative_timestamps, load_vins, metrics,
)
from evaluate_euroc_mh01_model_matrix import evaluate_p3
from prepare_euroc_as_kitti import make_rectification, read_sensor_yaml


MODELS = (
    ('B1', 'Original VINS-Fusion Stereo'),
    ('P3-A1', 'SuperPoint + LightGlue tracks'),
    ('P3-A2', 'A1 + temporal RANSAC'),
    ('P3-A3', 'A2 + 4x8 spatial grid'),
    ('P3-A4', 'A3 + stereo-depth priority'),
)


def evaluate_b1(path, euroc_gt, camera_csv, converted_times):
    gt_times, gt_positions, gt_rotations = euroc_gt
    estimate, reference, timestamps, rotations, reference_rotations = load_vins(
        path, gt_times, gt_positions, gt_rotations, 0.02
    )
    relative = timestamps - load_first_camera_timestamp(camera_csv)
    end_time = converted_times[-1] + 0.02
    keep = relative <= end_time
    result = metrics(
        estimate[keep], reference[keep], relative[keep], 1.0, 0.1,
        rotations[keep], reference_rotations[keep],
    )
    result['coverage_percent'] = 100.0 * int(np.count_nonzero(keep)) / len(converted_times)
    return result


def calibration(euroc_root):
    k0, d0, size0, body_t_camera0 = read_sensor_yaml(euroc_root / 'cam0/sensor.yaml')
    k1, d1, size1, body_t_camera1 = read_sensor_yaml(euroc_root / 'cam1/sensor.yaml')
    if size0 != size1:
        raise RuntimeError(f'Camera resolutions differ: {size0} vs {size1}')
    rect0, _, _, _, _, _, _ = make_rectification(
        k0, d0, k1, d1, size0, body_t_camera0, body_t_camera1
    )
    camera_t_rect = np.eye(4)
    camera_t_rect[:3, :3] = rect0.T
    return body_t_camera0 @ camera_t_rect


def fmt(value):
    return '-' if value is None or not np.isfinite(value) else f'{value:.4f}'


def validate_saved_run(trajectory, anchor):
    with anchor.open('r', encoding='utf-8') as csv_file:
        anchor_times = [
            int(row['frame_stamp_ns']) for row in csv.DictReader(csv_file)
            if row.get('frame_stamp_ns')
        ]
    if any(current <= previous for previous, current in zip(anchor_times, anchor_times[1:])):
        raise RuntimeError('anchor timestamps are not strictly increasing')
    poses = []
    with trajectory.open('r', encoding='utf-8') as csv_file:
        for row in csv.reader(csv_file):
            try:
                poses.append((float(row[0]), np.asarray(row[1:4], dtype=np.float64)))
            except (IndexError, TypeError, ValueError):
                continue
    if any(current[0] <= previous[0] for previous, current in zip(poses, poses[1:])):
        raise RuntimeError('trajectory timestamps are not strictly increasing')
    if len(poses) > 1:
        max_step = max(
            float(np.linalg.norm(current[1] - previous[1]))
            for previous, current in zip(poses, poses[1:])
        )
        if max_step > 3.0:
            raise RuntimeError(f'trajectory contains a {max_step:.2f} m pose jump')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence', choices=('MH01', 'MH03'))
    parser.add_argument('--workspace', default=str(Path.home() / 'ros2_ws'))
    parser.add_argument('--end-index', type=int, default=-1)
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    if args.sequence == 'MH01':
        converted_root = workspace / 'results/euroc_kitti_like'
        euroc_root = Path.home() / 'datasets/EuRoC/machine_hall/MH_01_easy/mav0'
        result_root = workspace / 'results/euroc_mh01_p3_ablation'
        b1_path = workspace / 'results/vins_fusion_euroc_mh01/vio.csv'
    else:
        converted_root = workspace / 'results/euroc_mh03_kitti_like'
        euroc_root = Path.home() / 'datasets/EuRoC/machine_hall/MH_03_medium/mav0'
        result_root = workspace / 'results/euroc_mh03_p3_ablation'
        b1_path = workspace / 'results/vins_fusion_euroc_mh03/vio.csv'

    positions, rotations = load_kitti_poses(converted_root / 'poses/00.txt')
    times = load_relative_timestamps(converted_root / 'sequences/00/times.txt')
    end_index = len(times) - 1 if args.end_index < 0 else min(args.end_index, len(times) - 1)
    positions, rotations, times = positions[:end_index + 1], rotations[:end_index + 1], times[:end_index + 1]
    euroc_gt = load_euroc_ground_truth(euroc_root / 'state_groundtruth_estimate0/data.csv')
    body_t_rect = calibration(euroc_root)
    results, pending = {}, {}
    for model_id, _ in MODELS:
        try:
            if model_id == 'B1':
                results[model_id] = evaluate_b1(b1_path, euroc_gt, euroc_root / 'cam0/data.csv', times)
            else:
                trajectory = result_root / f'{model_id}_vio.csv'
                anchor = result_root / f'{model_id}_anchor.csv'
                if not trajectory.is_file() or not anchor.is_file():
                    raise FileNotFoundError(f'missing {trajectory.name} or {anchor.name}')
                validate_saved_run(trajectory, anchor)
                results[model_id] = evaluate_p3(
                    trajectory, anchor, positions, rotations, times, body_t_rect
                )
        except Exception as exc:
            pending[model_id] = str(exc)

    lines = [
        f'# EuRoC {args.sequence} P3 Ablation (Frames 0-{end_index})', '',
        'All errors use rigid SE(3) alignment. RPE uses a 1-second delta.', '',
        '| ID | Configuration | Samples | ATE RMSE (m) | ATE Mean (m) | ATE Max (m) | RPE 1s RMSE (m) | Coverage (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for model_id, label in MODELS:
        result = results.get(model_id)
        if result is None:
            lines.append(f'| {model_id} | {label} | pending | pending | pending | pending | pending | pending |')
        else:
            lines.append(
                f"| {model_id} | {label} | {result.get('samples', '-')} | "
                f"{fmt(result.get('ate_rmse_m'))} | {fmt(result.get('ate_mean_m'))} | "
                f"{fmt(result.get('ate_max_m'))} | {fmt(result.get('rpe_1s_rmse_m'))} | "
                f"{result.get('coverage_percent', np.nan):.2f} |"
            )
    if pending:
        lines.extend(['', '## Pending Runs', ''])
        lines.extend(f'- {key}: {value}' for key, value in pending.items())
    result_root.mkdir(parents=True, exist_ok=True)
    report = result_root / 'comparison.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(report.read_text(encoding='utf-8'))
    print(f'Report: {report}')


if __name__ == '__main__':
    main()
