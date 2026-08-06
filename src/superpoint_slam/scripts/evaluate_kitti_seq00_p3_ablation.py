#!/usr/bin/env python3
"""Evaluate B1 and staged P3 frontend ablations on KITTI 00."""

import argparse
import csv
from pathlib import Path

import numpy as np


MODELS = (
    ('B1', 'Original VINS-Fusion Stereo'),
    ('P3-A1', 'SuperPoint + LightGlue tracks'),
    ('P3-A2', 'A1 + temporal RANSAC'),
    ('P3-A3', 'A2 + 4x8 spatial grid'),
    ('P3-A4', 'A3 + stereo-depth priority (final P3)'),
)


def rigid_alignment(source, target):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def load_kitti_positions(path):
    return np.loadtxt(path, dtype=np.float64).reshape((-1, 3, 4))[:, :, 3]


def load_p3(
    vins_path, anchor_path, max_time_difference=0.03,
    frame_index_offset=0, max_pose_jump=10.0,
):
    anchors = []
    with anchor_path.open('r', encoding='utf-8') as csv_file:
        for row in csv.DictReader(csv_file):
            try:
                anchors.append((
                    int(row['frame_stamp_ns']) * 1.0e-9,
                    int(row['frame_index']) + frame_index_offset,
                ))
            except (KeyError, TypeError, ValueError):
                continue
    anchor_times = np.asarray([stamp for stamp, _ in anchors])
    if len(anchor_times) > 1 and np.any(np.diff(anchor_times) <= 0.0):
        raise RuntimeError('anchor timestamps are not strictly increasing')
    samples = []
    with vins_path.open('r', encoding='utf-8') as csv_file:
        for row in csv.reader(csv_file):
            try:
                stamp = float(row[0])
                position = np.asarray(row[1:4], dtype=np.float64)
            except (IndexError, TypeError, ValueError):
                continue
            insertion = int(np.searchsorted(anchor_times, stamp))
            candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(anchors)]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda i: abs(anchor_times[i] - stamp))
            if abs(anchor_times[nearest] - stamp) <= max_time_difference:
                samples.append((anchors[nearest][1], position))
    if len(samples) > 1:
        positions = np.asarray([position for _, position in samples])
        max_step = float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
        if max_pose_jump > 0.0 and max_step > max_pose_jump:
            raise RuntimeError(f'trajectory contains a {max_step:.2f} m pose jump')
    return samples


def evaluate(samples, ground_truth, start_index, end_index, rpe_delta_frames):
    indexed = {
        index: position for index, position in samples
        if start_index <= index <= end_index and index < len(ground_truth)
    }
    indices = np.asarray(sorted(indexed), dtype=np.int64)
    if len(indices) < 3:
        raise RuntimeError(f'insufficient matched poses: {len(indices)}')
    source = np.asarray([indexed[index] for index in indices])
    reference = ground_truth[indices]
    rotation, translation = rigid_alignment(source, reference)
    aligned = (rotation @ source.T).T + translation
    errors = np.linalg.norm(aligned - reference, axis=1)
    aligned_by_index = dict(zip(indices.tolist(), aligned))
    rpe = []
    for index in indices:
        next_index = int(index + rpe_delta_frames)
        if next_index not in aligned_by_index:
            continue
        estimated_delta = aligned_by_index[next_index] - aligned_by_index[int(index)]
        reference_delta = ground_truth[next_index] - ground_truth[int(index)]
        rpe.append(np.linalg.norm(estimated_delta - reference_delta))
    return {
        'samples': len(indices),
        'ate_rmse_m': float(np.sqrt(np.mean(errors ** 2))),
        'ate_mean_m': float(np.mean(errors)),
        'ate_max_m': float(np.max(errors)),
        'rpe_1s_rmse_m': float(np.sqrt(np.mean(np.square(rpe)))) if rpe else np.nan,
        'coverage_percent': 100.0 * len(indices) / (end_index - start_index + 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=str(Path.home() / 'ros2_ws'))
    parser.add_argument('--result-root', default='results/kitti_p3_ablation')
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--end-index', type=int, default=2700)
    parser.add_argument(
        '--p3-index-offset',
        type=int,
        default=None,
        help='Offset added to P3 anchor frame_index values for segmented replay.',
    )
    parser.add_argument(
        '--max-pose-jump',
        type=float,
        default=10.0,
        help='Reject P3 trajectories with a larger consecutive jump. Use 0 to disable.',
    )
    parser.add_argument('--rpe-delta-frames', type=int, default=10)
    args = parser.parse_args()
    if args.start_index < 0:
        raise RuntimeError('start-index must be non-negative')
    if args.end_index < args.start_index:
        raise RuntimeError('end-index must be greater than or equal to start-index')
    workspace = Path(args.workspace).expanduser().resolve()
    ground_truth = load_kitti_positions(
        Path.home() / 'datasets/KITTI/odometry/dataset/poses/00.txt'
    )
    root = workspace / args.result_root
    b1_path = workspace / 'results/vins_fusion_ros2_kitti_seq00/vio.txt'
    results = {}
    pending = {}
    for model_id, _ in MODELS:
        try:
            if model_id == 'B1':
                positions = load_kitti_positions(b1_path)
                samples = list(enumerate(positions))
            else:
                trajectory = root / f'{model_id}_vio.csv'
                anchor = root / f'{model_id}_anchor.csv'
                if not trajectory.is_file() or not anchor.is_file():
                    raise FileNotFoundError(f'missing {trajectory.name} or {anchor.name}')
                p3_index_offset = (
                    args.start_index
                    if args.p3_index_offset is None and args.start_index > 0
                    else (args.p3_index_offset or 0)
                )
                samples = load_p3(
                    trajectory, anchor,
                    frame_index_offset=p3_index_offset,
                    max_pose_jump=args.max_pose_jump,
                )
            results[model_id] = evaluate(
                samples, ground_truth, args.start_index, args.end_index,
                args.rpe_delta_frames
            )
        except Exception as exc:
            pending[model_id] = str(exc)

    lines = [
        f'# KITTI 00 P3 Ablation (Frames {args.start_index}-{args.end_index})',
        '',
        'All position errors use rigid SE(3) alignment. RPE uses a 10-frame (approximately 1 second) delta.',
        '',
        '| ID | Configuration | Samples | ATE RMSE (m) | ATE Mean (m) | ATE Max (m) | RPE 1s RMSE (m) | Coverage (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for model_id, label in MODELS:
        result = results.get(model_id)
        if result is None:
            lines.append(f'| {model_id} | {label} | pending | pending | pending | pending | pending | pending |')
        else:
            lines.append(
                f"| {model_id} | {label} | {result['samples']} | "
                f"{result['ate_rmse_m']:.4f} | {result['ate_mean_m']:.4f} | "
                f"{result['ate_max_m']:.4f} | {result['rpe_1s_rmse_m']:.4f} | "
                f"{result['coverage_percent']:.2f} |"
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- B1 -> P3-A1 isolates replacement of the original VINS feature tracker.',
        '- P3-A1 -> A2 isolates temporal geometric outlier rejection.',
        '- P3-A2 -> A3 isolates spatially uniform feature selection.',
        '- P3-A3 -> A4 isolates stereo-depth-prioritized feature selection.',
        '- B2, P1, and P2 are excluded from the active P3 frontend ablation.',
    ])
    if pending:
        lines.extend(['', '## Pending Runs', ''])
        lines.extend(f'- {key}: {value}' for key, value in pending.items())
    report = root / 'comparison.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(report.read_text(encoding='utf-8'))
    print(f'Report: {report}')


if __name__ == '__main__':
    main()
