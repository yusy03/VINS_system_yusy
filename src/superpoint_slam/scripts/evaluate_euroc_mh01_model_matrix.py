#!/usr/bin/env python3
"""Evaluate the B1/B2/P1/P2/P3 EuRoC MH01 experiment matrix."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from compare_euroc_deep_vins import (
    deep_diagnostics,
    load_deep,
    load_euroc_ground_truth,
    load_first_camera_timestamp,
    load_first_deep_timestamp,
    load_kitti_poses,
    load_relative_timestamps,
    load_vins,
    metrics,
    nearest_timestamp_index,
)
from prepare_euroc_as_kitti import make_rectification, read_sensor_yaml


MODELS = (
    ('B1', 'Original VINS-Fusion Stereo'),
    ('B2', 'SuperPoint + LightGlue + PnP'),
    ('P1', 'B2 + Sliding-window BA'),
    ('P2', 'P1 + Loop closure + PGO'),
    ('P3', 'SuperPoint + LightGlue + VINS backend'),
)

JOINT_BA_MODELS = (
    ('P1-J', 'B2 + Keyframe Joint Sliding-window BA'),
    ('P2-J', 'P1-J + Loop closure + PGO'),
)


def metric_result(estimate, reference, timestamps, rotations, reference_rotations):
    return metrics(
        estimate,
        reference,
        timestamps,
        1.0,
        0.1,
        rotations,
        reference_rotations,
    )


def evaluate_deep(path, converted_gt, converted_rotations, converted_times):
    loaded = load_deep(
        path,
        converted_gt,
        converted_rotations,
        converted_times,
        0.02,
    )
    estimate, reference, timestamps, processing, rotations, reference_rotations = loaded
    if len(estimate) < 3:
        raise RuntimeError(f'Insufficient poses in {path}')
    result = metric_result(
        estimate, reference, timestamps, rotations, reference_rotations
    )
    result['coverage_percent'] = 100.0 * len(estimate) / len(converted_times)
    result['processing_mean_ms'] = float(np.mean(processing)) if processing else math.nan
    result.update(deep_diagnostics(path))
    return result


def evaluate_b1(path, euroc_gt, euroc_camera_csv, converted_count):
    gt_timestamps, gt_positions, gt_rotations = euroc_gt
    loaded = load_vins(path, gt_timestamps, gt_positions, gt_rotations, 0.02)
    estimate, reference, timestamps, rotations, reference_rotations = loaded
    if len(estimate) < 3:
        raise RuntimeError(f'Insufficient poses in {path}')
    relative_times = timestamps - load_first_camera_timestamp(euroc_camera_csv)
    result = metric_result(
        estimate, reference, relative_times, rotations, reference_rotations
    )
    result['coverage_percent'] = 100.0 * len(estimate) / converted_count
    return result


def evaluate_p3(
    path,
    anchor_deep_csv,
    converted_gt,
    converted_rotations,
    converted_times,
    body_t_rect_camera,
):
    with open(path, 'r', encoding='utf-8') as csv_file:
        rows = [row for row in csv.reader(csv_file) if len(row) >= 8]
    if not rows:
        raise RuntimeError(f'No poses in {path}')

    replay_start = load_first_deep_timestamp(anchor_deep_csv)
    estimate = []
    reference = []
    timestamps = []
    rotations = []
    reference_rotations = []
    for row in rows:
        relative_time = float(row[0]) - replay_start
        gt_index = nearest_timestamp_index(converted_times, relative_time, 0.02)
        if gt_index is None:
            continue
        world_t_body = np.eye(4, dtype=np.float64)
        world_t_body[:3, :3] = R.from_quat([
            float(row[5]), float(row[6]), float(row[7]), float(row[4])
        ]).as_matrix()
        world_t_body[:3, 3] = [float(row[1]), float(row[2]), float(row[3])]
        world_t_camera = world_t_body @ body_t_rect_camera
        estimate.append(world_t_camera[:3, 3])
        reference.append(converted_gt[gt_index])
        timestamps.append(relative_time)
        rotations.append(world_t_camera[:3, :3])
        reference_rotations.append(converted_rotations[gt_index])

    if len(estimate) < 3:
        raise RuntimeError(f'Insufficient matched poses in {path}')
    result = metric_result(
        np.asarray(estimate),
        np.asarray(reference),
        np.asarray(timestamps),
        np.asarray(rotations),
        np.asarray(reference_rotations),
    )
    result['coverage_percent'] = 100.0 * len(estimate) / len(converted_times)
    return result


def fmt(value, digits=4):
    if value is None or not np.isfinite(value):
        return '-'
    return f'{value:.{digits}f}'


def write_report(path, results, errors, sequence_label='MH01', models=MODELS):
    lines = [
        f'# EuRoC {sequence_label} Model Matrix',
        '',
        'All trajectory errors use rigid SE(3) alignment. RPE uses a 1-second delta.',
        '',
        '| ID | Configuration | ATE RMSE (m) | RPE 1s RMSE (m) | Rot. RPE 1s (deg) | Coverage (%) | Mean time (ms) | Loops | PGO |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for model_id, label in models:
        result = results.get(model_id)
        if result is None:
            lines.append(f'| {model_id} | {label} | pending | pending | pending | pending | pending | pending | pending |')
            continue
        lines.append(
            f"| {model_id} | {label} | {fmt(result.get('ate_rmse_m'))} | "
            f"{fmt(result.get('rpe_1s_rmse_m'))} | "
            f"{fmt(result.get('rotation_rpe_1s_rmse_deg'))} | "
            f"{fmt(result.get('coverage_percent'), 2)} | "
            f"{fmt(result.get('processing_mean_ms'), 2)} | "
            f"{result.get('loop_closures', '-')} | {result.get('pgo_optimized', '-')} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- B2 -> P1 isolates local sliding-window BA.',
        '- P1 -> P2 isolates loop closure and global pose-graph optimization.',
        '- B2/P1/P2 -> P3 compares the custom backend family with the original VINS backend under the same learned frontend.',
        '- B1 -> P3 isolates the learned frontend effect within the VINS backend family.',
        '- P1-J/P2-J evaluate true multi-pose, multi-landmark joint window optimization.',
        '- Coverage must be reported with accuracy; a low-error partial trajectory is not a full-sequence win.',
        '',
        'Rotation ATE is omitted because camera/body frame conventions differ. Rotation RPE is the safer comparison.',
    ])
    if errors:
        lines.extend(['', '## Pending Inputs', ''])
        lines.extend(f'- {model_id}: {message}' for model_id, message in errors.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=str(Path.home() / 'ros2_ws'))
    parser.add_argument('--sequence-label', default='MH01')
    parser.add_argument('--converted-root', default='results/euroc_kitti_like')
    parser.add_argument(
        '--euroc-root',
        default=str(Path.home() / 'datasets/EuRoC/machine_hall/MH_01_easy'),
    )
    parser.add_argument('--result-root', default='results/euroc_model_matrix')
    parser.add_argument('--b1-csv', default='results/vins_fusion_euroc_mh01/vio.csv')
    parser.add_argument(
        '--p3-csv', default='results/vins_fusion_euroc_mh01_superpoint/vio.csv'
    )
    parser.add_argument(
        '--p3-anchor',
        default='results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv',
    )
    parser.add_argument(
        '--include-joint-variants',
        action='store_true',
        help='Include P1-J and P2-J result files in the report.',
    )
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()

    def workspace_path(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else workspace / path

    converted_root = workspace_path(args.converted_root)
    converted_gt, converted_rotations = load_kitti_poses(converted_root / 'poses/00.txt')
    converted_times = load_relative_timestamps(converted_root / 'sequences/00/times.txt')
    euroc_root = workspace_path(args.euroc_root) / 'mav0'
    euroc_gt = load_euroc_ground_truth(
        euroc_root / 'state_groundtruth_estimate0/data.csv'
    )
    k0, d0, size0, body_t_camera0 = read_sensor_yaml(
        euroc_root / 'cam0/sensor.yaml'
    )
    k1, d1, size1, body_t_camera1 = read_sensor_yaml(
        euroc_root / 'cam1/sensor.yaml'
    )
    if size0 != size1:
        raise RuntimeError(f'EuRoC camera resolutions differ: {size0} vs {size1}')
    rect0, _, _, _, _, _, _ = make_rectification(
        k0, d0, k1, d1, size0, body_t_camera0, body_t_camera1
    )
    camera0_t_rect_camera = np.eye(4, dtype=np.float64)
    camera0_t_rect_camera[:3, :3] = rect0.T
    body_t_rect_camera = body_t_camera0 @ camera0_t_rect_camera

    result_root = workspace_path(args.result_root)
    paths = {
        'B1': workspace_path(args.b1_csv),
        'B2': result_root / 'B2_superpoint_lightglue_pnp.csv',
        'P1': result_root / 'P1_sliding_window_ba.csv',
        'P2': result_root / 'P2_loop_pgo.csv',
        'P3': workspace_path(args.p3_csv),
    }
    models = MODELS
    if args.include_joint_variants:
        models = MODELS + JOINT_BA_MODELS
        paths.update({
            'P1-J': result_root / 'P1_joint_sliding_window_ba.csv',
            'P2-J': result_root / 'P2_joint_loop_pgo.csv',
        })
    p3_anchor = workspace_path(args.p3_anchor)
    results = {}
    errors = {}
    for model_id, _ in models:
        path = paths[model_id]
        if not path.is_file() or path.stat().st_size == 0:
            errors[model_id] = f'missing result: {path}'
            continue
        try:
            if model_id == 'B1':
                results[model_id] = evaluate_b1(
                    path,
                    euroc_gt,
                    euroc_root / 'cam0/data.csv',
                    len(converted_times),
                )
            elif model_id == 'P3':
                if not p3_anchor.is_file():
                    raise RuntimeError(f'missing replay timestamp anchor: {p3_anchor}')
                results[model_id] = evaluate_p3(
                    path,
                    p3_anchor,
                    converted_gt,
                    converted_rotations,
                    converted_times,
                    body_t_rect_camera,
                )
            else:
                results[model_id] = evaluate_deep(
                    path, converted_gt, converted_rotations, converted_times
                )
        except Exception as exc:
            errors[model_id] = str(exc)

    report = result_root / 'comparison.md'
    write_report(report, results, errors, args.sequence_label, models)
    print(report.read_text(encoding='utf-8'))
    print(f'Report: {report}')


if __name__ == '__main__':
    main()
