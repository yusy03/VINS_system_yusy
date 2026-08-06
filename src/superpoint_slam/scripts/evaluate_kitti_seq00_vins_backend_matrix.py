#!/usr/bin/env python3
"""Evaluate the KITTI 00 VINS-backend comparison matrix."""

import argparse
import csv
from pathlib import Path

import numpy as np


MODELS = (
    ('B1', 'Original VINS-Fusion frontend', 'VINS local backend', 'Off',
     'Original Stereo VO baseline'),
    ('B2', 'SuperPoint + LightGlue', 'PnP', 'Off',
     'Learned frontend with minimal pose-estimation baseline'),
    ('P1', 'SuperPoint + LightGlue', 'VINS local backend', 'Off',
     'Effect of replacing PnP with the VINS local backend'),
    ('P2', 'SuperPoint + LightGlue', 'VINS local backend', 'On',
     'Effect of VINS Loop Fusion with learned frontend'),
    ('P3', 'Original VINS-Fusion frontend', 'VINS local backend', 'On',
     'Full original VINS-Fusion comparison target'),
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
    values = np.loadtxt(path, dtype=np.float64).reshape((-1, 3, 4))
    return values[:, :, 3]


def load_kitti_indexed(path):
    return list(enumerate(load_kitti_positions(path)))


def load_metrics_indexed(path):
    samples = []
    with path.open('r', encoding='utf-8') as csv_file:
        for row in csv.DictReader(csv_file):
            if row.get('vio_updated') not in ('1', 1):
                continue
            try:
                frame_index = int(row['frame_index'])
                position = np.asarray([
                    float(row['pose_x_m']),
                    float(row['pose_y_m']),
                    float(row['pose_z_m']),
                ], dtype=np.float64)
            except (KeyError, TypeError, ValueError):
                continue
            samples.append((frame_index, position))
    return samples


def load_external_vins_indexed(vins_path, anchor_path, frame_index_offset=0):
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
    if not anchors:
        raise RuntimeError('no anchor timestamps')
    anchor_times = np.asarray([stamp for stamp, _ in anchors], dtype=np.float64)
    if len(anchor_times) > 1 and np.any(np.diff(anchor_times) <= 0.0):
        raise RuntimeError('anchor timestamps are not strictly increasing')

    samples = []
    with vins_path.open('r', encoding='utf-8') as csv_file:
        for row in csv.reader(csv_file):
            try:
                stamp = float(row[0])
                if stamp > 1.0e12:
                    stamp *= 1.0e-9
                position = np.asarray(row[1:4], dtype=np.float64)
            except (IndexError, TypeError, ValueError):
                continue
            insertion = int(np.searchsorted(anchor_times, stamp))
            candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(anchors)]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda i: abs(anchor_times[i] - stamp))
            if abs(anchor_times[nearest] - stamp) <= 0.03:
                samples.append((anchors[nearest][1], position))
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


def fmt(value):
    return 'nan' if not np.isfinite(value) else f'{value:.4f}'


def status_for(result, minimum_complete_coverage):
    if result is None:
        return 'Failed'
    if result['coverage_percent'] < minimum_complete_coverage:
        return 'Partial'
    return 'Complete'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=str(Path.home() / 'ros2_ws'))
    parser.add_argument('--result-root', default='results/kitti_vins_backend_matrix')
    parser.add_argument('--gt', default=str(
        Path.home() / 'datasets/KITTI/odometry/dataset/poses/00.txt'
    ))
    parser.add_argument('--start-index', type=int, default=2700)
    parser.add_argument('--end-index', type=int, default=4540)
    parser.add_argument('--rpe-delta-frames', type=int, default=10)
    parser.add_argument('--b1-kitti', default='results/vins_fusion_ros2_kitti_seq00/vio.txt')
    parser.add_argument('--b2-csv', default='results/kitti_model_matrix/B2_superpoint_lightglue_pnp.csv')
    parser.add_argument('--p1-vio', default='results/kitti_p3_segment_2700_4540/P3-A1_vio.csv')
    parser.add_argument('--p1-anchor', default='results/kitti_p3_segment_2700_4540/P3-A1_anchor.csv')
    parser.add_argument('--p2-vio', default='results/kitti_vins_backend_matrix/P2_vio.csv')
    parser.add_argument('--p2-anchor', default='results/kitti_vins_backend_matrix/P2_anchor.csv')
    parser.add_argument('--p3-vio', default='results/kitti_vins_backend_matrix/P3_vio.csv')
    parser.add_argument('--p3-anchor', default='results/kitti_vins_backend_matrix/P3_anchor.csv')
    parser.add_argument(
        '--p3-frame-index-offset', type=int, default=None,
        help='Anchor index offset for P3. Defaults to start-index for a segment run, or 0 for a warmed-up full run.',
    )
    parser.add_argument(
        '--minimum-complete-coverage', type=float, default=80.0,
        help='Runs below this coverage are reported as Partial instead of Complete.',
    )
    args = parser.parse_args()

    workspace = Path(args.workspace).expanduser().resolve()
    result_root = workspace / args.result_root
    ground_truth = load_kitti_positions(Path(args.gt).expanduser())
    segment_offset = args.start_index if args.start_index > 0 else 0
    p3_offset = segment_offset if args.p3_frame_index_offset is None else args.p3_frame_index_offset
    loaders = {
        'B1': lambda: load_kitti_indexed(workspace / args.b1_kitti),
        'B2': lambda: load_metrics_indexed(workspace / args.b2_csv),
        'P1': lambda: load_external_vins_indexed(
            workspace / args.p1_vio,
            workspace / args.p1_anchor,
            frame_index_offset=segment_offset,
        ),
        'P2': lambda: load_external_vins_indexed(
            workspace / args.p2_vio,
            workspace / args.p2_anchor,
            frame_index_offset=segment_offset,
        ),
        'P3': lambda: load_external_vins_indexed(
            workspace / args.p3_vio,
            workspace / args.p3_anchor,
            frame_index_offset=p3_offset,
        ),
    }

    results = {}
    pending = {}
    for model_id, *_ in MODELS:
        try:
            required_paths = []
            if model_id == 'B1':
                required_paths = [workspace / args.b1_kitti]
            elif model_id == 'B2':
                required_paths = [workspace / args.b2_csv]
            elif model_id == 'P1':
                required_paths = [workspace / args.p1_vio, workspace / args.p1_anchor]
            elif model_id == 'P2':
                required_paths = [workspace / args.p2_vio, workspace / args.p2_anchor]
            elif model_id == 'P3':
                required_paths = [workspace / args.p3_vio, workspace / args.p3_anchor]
            missing = [path for path in required_paths if not path.is_file() or path.stat().st_size == 0]
            if missing:
                raise FileNotFoundError(', '.join(str(path) for path in missing))
            results[model_id] = evaluate(
                loaders[model_id](),
                ground_truth,
                args.start_index,
                args.end_index,
                args.rpe_delta_frames,
            )
        except Exception as exc:
            pending[model_id] = str(exc)

    lines = [
        f'# KITTI 00 VINS Backend Matrix (Frames {args.start_index}-{args.end_index})',
        '',
        'All position errors use rigid SE(3) alignment. RPE uses a 10-frame delta.',
        f'Runs with coverage below {args.minimum_complete_coverage:.1f}% are marked Partial.',
        '',
        '| Model | Status | Frontend | Backend | Loop Fusion | Purpose | Samples | ATE RMSE (m) | ATE Mean (m) | ATE Max (m) | RPE 1s RMSE (m) | Coverage (%) |',
        '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for model_id, frontend, backend, loop_fusion, purpose in MODELS:
        result = results.get(model_id)
        status = status_for(result, args.minimum_complete_coverage)
        if result is None:
            lines.append(
                f'| {model_id} | {status} | {frontend} | {backend} | {loop_fusion} | '
                f'{purpose} | pending | pending | pending | pending | pending | pending |'
            )
        else:
            lines.append(
                f"| {model_id} | {status} | {frontend} | {backend} | {loop_fusion} | {purpose} | "
                f"{result['samples']} | {fmt(result['ate_rmse_m'])} | "
                f"{fmt(result['ate_mean_m'])} | {fmt(result['ate_max_m'])} | "
                f"{fmt(result['rpe_1s_rmse_m'])} | {result['coverage_percent']:.2f} |"
            )

    lines.extend([
        '',
        '## Notes',
        '',
        '- P1 is the learned frontend feeding external features into the VINS local estimator.',
        '- P2 and P3 run the original VINS `loop_fusion_node` and are timestamp-matched to their recorded anchor frames.',
        '- Older `P3-A1..A4` files are frontend-selection ablations and are not part of this matrix.',
        '- Failed means the run did not produce the required trajectory/anchor files. Partial means it produced output but did not cover enough of the evaluation segment.',
    ])
    if pending:
        lines.extend(['', '## Failed / Missing', ''])
        lines.extend(f'- {key}: {value}' for key, value in pending.items())

    result_root.mkdir(parents=True, exist_ok=True)
    report = result_root / 'comparison.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(report.read_text(encoding='utf-8'))
    print(f'Report: {report}')


if __name__ == '__main__':
    main()
