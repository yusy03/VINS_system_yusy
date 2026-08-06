#!/usr/bin/env python3
"""Compare Deep VO CSV and VINS-Fusion vio.csv against EuRoC ground truth."""

import argparse
import csv

import numpy as np
from scipy.spatial.transform import Rotation as R


def rigid_align(estimate, reference):
    estimate_center = estimate.mean(axis=0)
    reference_center = reference.mean(axis=0)
    centered_estimate = estimate - estimate_center
    centered_reference = reference - reference_center
    u, _, vt = np.linalg.svd(centered_estimate.T @ centered_reference)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    aligned = (rotation @ centered_estimate.T).T + reference_center
    return aligned, rotation


def distribution_metrics(prefix, values, unit):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {}
    return {
        f'{prefix}_mean_{unit}': float(np.mean(values)),
        f'{prefix}_median_{unit}': float(np.median(values)),
        f'{prefix}_std_{unit}': float(np.std(values)),
        f'{prefix}_p90_{unit}': float(np.percentile(values, 90)),
        f'{prefix}_p95_{unit}': float(np.percentile(values, 95)),
        f'{prefix}_max_{unit}': float(np.max(values)),
    }


def time_delta_rpe(aligned, reference, timestamps, delta_sec, tolerance_sec):
    errors = []
    for start_index, start_time in enumerate(timestamps):
        target_time = start_time + delta_sec
        end_index = int(np.searchsorted(timestamps, target_time))
        candidates = [
            index for index in (end_index - 1, end_index)
            if start_index < index < len(timestamps)
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda index: abs(timestamps[index] - target_time))
        if abs(timestamps[best] - target_time) > tolerance_sec:
            continue
        estimate_delta = aligned[best] - aligned[start_index]
        reference_delta = reference[best] - reference[start_index]
        errors.append(np.linalg.norm(estimate_delta - reference_delta))
    return np.asarray(errors)


def time_delta_rotation_rpe(
    estimate_rotations,
    reference_rotations,
    timestamps,
    delta_sec,
    tolerance_sec,
):
    errors_deg = []
    for start_index, start_time in enumerate(timestamps):
        target_time = start_time + delta_sec
        end_index = int(np.searchsorted(timestamps, target_time))
        candidates = [
            index for index in (end_index - 1, end_index)
            if start_index < index < len(timestamps)
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda index: abs(timestamps[index] - target_time))
        if abs(timestamps[best] - target_time) > tolerance_sec:
            continue
        estimate_delta = estimate_rotations[start_index].T @ estimate_rotations[best]
        reference_delta = reference_rotations[start_index].T @ reference_rotations[best]
        error_rotation = estimate_delta.T @ reference_delta
        errors_deg.append(np.degrees(R.from_matrix(error_rotation).magnitude()))
    return np.asarray(errors_deg)


def metrics(
    estimate,
    reference,
    timestamps,
    rpe_delta_sec,
    rpe_tolerance_sec,
    estimate_rotations=None,
    reference_rotations=None,
):
    aligned, alignment_rotation = rigid_align(estimate, reference)
    error = np.linalg.norm(aligned - reference, axis=1)
    rpe = time_delta_rpe(
        aligned,
        reference,
        timestamps,
        rpe_delta_sec,
        rpe_tolerance_sec,
    )
    estimate_path_length = float(np.linalg.norm(np.diff(aligned, axis=0), axis=1).sum())
    reference_path_length = float(
        np.linalg.norm(np.diff(reference, axis=0), axis=1).sum()
    )
    result = {
        'samples': len(aligned),
        'ate_rmse_m': float(np.sqrt(np.mean(error ** 2))),
        f'rpe_{rpe_delta_sec:g}s_pairs': len(rpe),
        f'rpe_{rpe_delta_sec:g}s_rmse_m': (
            float(np.sqrt(np.mean(rpe ** 2))) if len(rpe) else float('nan')
        ),
        'path_length_m': estimate_path_length,
        'reference_path_length_m': reference_path_length,
        'path_length_ratio': (
            estimate_path_length / reference_path_length
            if reference_path_length > 0.0 else float('nan')
        ),
        'endpoint_error_m': float(error[-1]),
        'ate_rmse_percent_path': (
            100.0 * np.sqrt(np.mean(error ** 2)) / reference_path_length
            if reference_path_length > 0.0 else float('nan')
        ),
    }
    result.update(distribution_metrics('ate', error, 'm'))
    result.update(distribution_metrics(f'rpe_{rpe_delta_sec:g}s', rpe, 'm'))
    if estimate_rotations is not None and reference_rotations is not None:
        aligned_estimate_rotations = np.einsum(
            'ij,njk->nik', alignment_rotation, estimate_rotations
        )
        rotation_ate = np.degrees(R.from_matrix(
            np.einsum(
                'nij,njk->nik',
                np.transpose(aligned_estimate_rotations, (0, 2, 1)),
                reference_rotations,
            )
        ).magnitude())
        rotation_rpe = time_delta_rotation_rpe(
            aligned_estimate_rotations,
            reference_rotations,
            timestamps,
            rpe_delta_sec,
            rpe_tolerance_sec,
        )
        result[f'rotation_rpe_{rpe_delta_sec:g}s_pairs'] = len(rotation_rpe)
        result[f'rotation_rpe_{rpe_delta_sec:g}s_rmse_deg'] = (
            float(np.sqrt(np.mean(rotation_rpe ** 2)))
            if len(rotation_rpe) else float('nan')
        )
        result['rotation_ate_after_position_alignment_rmse_deg'] = float(
            np.sqrt(np.mean(rotation_ate ** 2))
        )
        result.update(distribution_metrics(
            'rotation_ate_after_position_alignment', rotation_ate, 'deg'
        ))
        result.update(distribution_metrics(
            f'rotation_rpe_{rpe_delta_sec:g}s', rotation_rpe, 'deg'
        ))
    return result


def load_kitti_poses(path):
    poses = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    return poses[:, :, 3], poses[:, :, :3]


def load_relative_timestamps(path):
    return np.loadtxt(path, dtype=np.float64).reshape(-1)


def load_first_camera_timestamp(path):
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.reader(line for line in csv_file if not line.startswith('#')):
            if row:
                return int(row[0]) * 1.0e-9
    raise RuntimeError(f'No camera timestamps found in {path}')


def load_first_deep_timestamp(path):
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.DictReader(csv_file):
            if row.get('frame_stamp_ns'):
                return int(row['frame_stamp_ns']) * 1.0e-9
    raise RuntimeError(f'No Deep VO timestamps found in {path}')


def nearest_timestamp_index(timestamps, timestamp, max_time_diff):
    index = int(np.searchsorted(timestamps, timestamp))
    candidates = [i for i in (index - 1, index) if 0 <= i < len(timestamps)]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(timestamps[i] - timestamp))
    if abs(timestamps[best] - timestamp) > max_time_diff:
        return None
    return best


def load_deep(path, gt, gt_rotations, gt_timestamps, max_time_diff):
    estimate = []
    reference = []
    timestamps = []
    processing_ms = []
    estimate_rotations = []
    reference_rotations = []
    has_rotations = True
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
            relative_stamp = stamp - first_stamp
            gt_index = nearest_timestamp_index(gt_timestamps, relative_stamp, max_time_diff)
            if gt_index is None:
                continue
            estimate.append([
                float(row['pose_x_m']),
                float(row['pose_y_m']),
                float(row['pose_z_m']),
            ])
            reference.append(gt[gt_index])
            timestamps.append(relative_stamp)
            quaternion_fields = ('pose_qx', 'pose_qy', 'pose_qz', 'pose_qw')
            if all(row.get(field) not in ('', None) for field in quaternion_fields):
                estimate_rotations.append(R.from_quat([
                    float(row['pose_qx']),
                    float(row['pose_qy']),
                    float(row['pose_qz']),
                    float(row['pose_qw']),
                ]).as_matrix())
                reference_rotations.append(gt_rotations[gt_index])
            else:
                has_rotations = False
            if row.get('processing_time_ms'):
                processing_ms.append(float(row['processing_time_ms']))
    return (
        np.asarray(estimate),
        np.asarray(reference),
        np.asarray(timestamps),
        processing_ms,
        np.asarray(estimate_rotations) if has_rotations else None,
        np.asarray(reference_rotations) if has_rotations else None,
    )


def load_euroc_ground_truth(path):
    timestamps = []
    positions = []
    rotations = []
    with open(path, 'r', encoding='utf-8') as csv_file:
        reader = csv.reader(line for line in csv_file if not line.startswith('#'))
        for row in reader:
            timestamps.append(int(row[0]) * 1.0e-9)
            positions.append([float(row[1]), float(row[2]), float(row[3])])
            rotations.append(R.from_quat([
                float(row[5]),
                float(row[6]),
                float(row[7]),
                float(row[4]),
            ]).as_matrix())
    return np.asarray(timestamps), np.asarray(positions), np.asarray(rotations)


def load_vins(path, gt_timestamps, gt_positions, gt_rotations, max_time_diff):
    estimate = []
    reference = []
    timestamps = []
    estimate_rotations = []
    reference_rotations = []
    with open(path, 'r', encoding='utf-8') as csv_file:
        for row in csv.reader(csv_file):
            if len(row) < 4:
                continue
            timestamp = float(row[0])
            best = nearest_timestamp_index(gt_timestamps, timestamp, max_time_diff)
            if best is None:
                continue
            estimate.append([float(row[1]), float(row[2]), float(row[3])])
            reference.append(gt_positions[best])
            timestamps.append(timestamp)
            if len(row) >= 8:
                estimate_rotations.append(R.from_quat([
                    float(row[5]),
                    float(row[6]),
                    float(row[7]),
                    float(row[4]),
                ]).as_matrix())
                reference_rotations.append(gt_rotations[best])
    return (
        np.asarray(estimate),
        np.asarray(reference),
        np.asarray(timestamps),
        np.asarray(estimate_rotations) if len(estimate_rotations) == len(estimate) else None,
        np.asarray(reference_rotations) if len(reference_rotations) == len(reference) else None,
    )


def numeric_column(rows, field):
    values = []
    for row in rows:
        value = row.get(field)
        if value in ('', None):
            continue
        try:
            values.append(float(value))
        except ValueError:
            continue
    return np.asarray(values, dtype=np.float64)


def deep_diagnostics(path):
    with open(path, 'r', encoding='utf-8') as csv_file:
        rows = list(csv.DictReader(csv_file))

    processed = [row for row in rows if row.get('processed') == '1']
    updated = [row for row in rows if row.get('vio_updated') == '1']
    result = {
        'csv_rows': len(rows),
        'processed_frames': len(processed),
        'updated_poses': len(updated),
        'tracking_lost_frames': sum(row.get('tracking_lost') == '1' for row in rows),
        'update_success_percent': (
            100.0 * len(updated) / len(processed) if processed else 0.0
        ),
        'keyframes': sum(row.get('keyframe_added') == '1' for row in rows),
        'loop_closures': sum(row.get('loop_closure_detected') == '1' for row in rows),
        'pgo_optimized': sum(row.get('pose_graph_optimized') == '1' for row in rows),
        'motion_ba_applied': sum(row.get('motion_ba_applied') == '1' for row in rows),
        'sliding_window_ba_applied': sum(
            row.get('sliding_window_ba_applied') == '1' for row in rows
        ),
        'calibration_warning_frames': sum(
            bool(row.get('calibration_warnings')) for row in rows
        ),
    }
    if updated:
        result['motion_ba_applied_percent'] = 100.0 * result['motion_ba_applied'] / len(updated)
        result['sliding_window_ba_applied_percent'] = (
            100.0 * result['sliding_window_ba_applied'] / len(updated)
        )
    if result['keyframes']:
        result['loop_closure_per_keyframe_percent'] = (
            100.0 * result['loop_closures'] / result['keyframes']
        )

    diagnostic_fields = {
        'keypoints_left': ('keypoints_left', 'count'),
        'stereo_matches': ('stereo_matches', 'count'),
        'temporal_matches': ('temporal_matches', 'count'),
        'pnp_inliers': ('pnp_inliers', 'count'),
        'pnp_reprojection_error': ('pnp_reprojection_error_px', 'px'),
        'stereo_epipolar_error': ('stereo_epipolar_error_px', 'px'),
        'valid_depth_points': ('valid_depth_points', 'count'),
        'depth': ('depth_median_m', 'm'),
    }
    for prefix, (field, unit) in diagnostic_fields.items():
        values = numeric_column(rows, field)
        if len(values):
            result.update(distribution_metrics(prefix, values, unit))

    loop_rows = [row for row in rows if row.get('loop_closure_detected') == '1']
    loop_fields = {
        'loop_inliers': ('loop_closure_inliers', 'count'),
        'loop_reprojection_error': ('loop_closure_reprojection_error_px', 'px'),
        'pgo_latest_correction': ('pose_graph_latest_correction_m', 'm'),
        'pgo_latest_rotation_correction': (
            'pose_graph_latest_correction_deg', 'deg'
        ),
    }
    for prefix, (field, unit) in loop_fields.items():
        values = numeric_column(loop_rows, field)
        if len(values):
            result.update(distribution_metrics(prefix, values, unit))

    stereo_matches = numeric_column(processed, 'stereo_matches')
    keypoints_left = numeric_column(processed, 'keypoints_left')
    ratio_count = min(len(stereo_matches), len(keypoints_left))
    if ratio_count:
        valid = keypoints_left[:ratio_count] > 0.0
        result.update(distribution_metrics(
            'stereo_match_ratio',
            stereo_matches[:ratio_count][valid] / keypoints_left[:ratio_count][valid],
            'ratio',
        ))

    pnp_inliers = numeric_column(updated, 'pnp_inliers')
    temporal_matches = numeric_column(updated, 'temporal_matches')
    ratio_count = min(len(pnp_inliers), len(temporal_matches))
    if ratio_count:
        valid = temporal_matches[:ratio_count] > 0.0
        result.update(distribution_metrics(
            'pnp_inlier_ratio',
            pnp_inliers[:ratio_count][valid] / temporal_matches[:ratio_count][valid],
            'ratio',
        ))

    processing = numeric_column(rows, 'processing_time_ms')
    if len(processing):
        result.update(distribution_metrics('processing', processing, 'ms'))
        result['effective_fps_from_mean'] = float(1000.0 / np.mean(processing))
    return result


def print_metrics(name, result):
    print(f'{name}:')
    for key, value in result.items():
        print(f'  {key}: {value}')


def common_timestamp_indices(first_timestamps, second_timestamps, max_time_diff):
    first_indices = []
    second_indices = []
    for second_index, timestamp in enumerate(second_timestamps):
        first_index = nearest_timestamp_index(first_timestamps, timestamp, max_time_diff)
        if first_index is not None:
            first_indices.append(first_index)
            second_indices.append(second_index)
    return np.asarray(first_indices, dtype=int), np.asarray(second_indices, dtype=int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deep-csv', required=True)
    parser.add_argument('--vins-csv', required=True)
    parser.add_argument('--converted-gt', required=True)
    parser.add_argument('--converted-times', required=True)
    parser.add_argument('--euroc-gt', required=True)
    parser.add_argument('--euroc-camera-csv', required=True)
    parser.add_argument(
        '--vins-relative-to-first',
        action='store_true',
        help=(
            'Treat the first VINS timestamp as t=0 and match it to converted '
            'ground truth. Use for replay-generated external-feature results.'
        ),
    )
    parser.add_argument('--max-time-diff', type=float, default=0.02)
    parser.add_argument('--rpe-delta-sec', type=float, default=1.0)
    parser.add_argument('--rpe-tolerance-sec', type=float, default=0.1)
    args = parser.parse_args()

    converted_gt, converted_gt_rotations = load_kitti_poses(args.converted_gt)
    converted_timestamps = load_relative_timestamps(args.converted_times)
    (
        deep_estimate,
        deep_reference,
        deep_timestamps,
        processing_ms,
        deep_rotations,
        deep_reference_rotations,
    ) = load_deep(
        args.deep_csv,
        converted_gt,
        converted_gt_rotations,
        converted_timestamps,
        args.max_time_diff,
    )
    gt_timestamps, gt_positions, gt_rotations = load_euroc_ground_truth(args.euroc_gt)
    if args.vins_relative_to_first:
        with open(args.vins_csv, 'r', encoding='utf-8') as csv_file:
            raw_vins_rows = [row for row in csv.reader(csv_file) if len(row) >= 8]
        if not raw_vins_rows:
            raise RuntimeError(f'No VINS poses found in {args.vins_csv}')
        replay_start_timestamp = load_first_deep_timestamp(args.deep_csv)
        replay_timestamps = np.asarray(
            [float(row[0]) - replay_start_timestamp for row in raw_vins_rows],
            dtype=np.float64,
        )
        replay_positions = np.asarray(
            [[float(row[1]), float(row[2]), float(row[3])] for row in raw_vins_rows],
            dtype=np.float64,
        )
        replay_rotations = np.asarray([
            R.from_quat([
                float(row[5]), float(row[6]), float(row[7]), float(row[4])
            ]).as_matrix()
            for row in raw_vins_rows
        ])
        matched_estimate = []
        matched_reference = []
        matched_timestamps = []
        matched_rotations = []
        matched_reference_rotations = []
        for position, rotation, timestamp in zip(
            replay_positions, replay_rotations, replay_timestamps
        ):
            gt_index = nearest_timestamp_index(
                converted_timestamps, timestamp, args.max_time_diff
            )
            if gt_index is None:
                continue
            matched_estimate.append(position)
            matched_reference.append(converted_gt[gt_index])
            matched_timestamps.append(timestamp)
            matched_rotations.append(rotation)
            matched_reference_rotations.append(converted_gt_rotations[gt_index])
        vins_estimate = np.asarray(matched_estimate)
        vins_reference = np.asarray(matched_reference)
        vins_relative_timestamps = np.asarray(matched_timestamps)
        vins_rotations = np.asarray(matched_rotations)
        vins_reference_rotations = np.asarray(matched_reference_rotations)
    else:
        (
            vins_estimate,
            vins_reference,
            vins_timestamps,
            vins_rotations,
            vins_reference_rotations,
        ) = load_vins(
            args.vins_csv,
            gt_timestamps,
            gt_positions,
            gt_rotations,
            args.max_time_diff,
        )
        camera_start_time = load_first_camera_timestamp(args.euroc_camera_csv)
        vins_relative_timestamps = vins_timestamps - camera_start_time

    deep_result = metrics(
        deep_estimate,
        deep_reference,
        deep_timestamps,
        args.rpe_delta_sec,
        args.rpe_tolerance_sec,
        deep_rotations,
        deep_reference_rotations,
    )
    deep_result['coverage_percent'] = 100.0 * len(deep_estimate) / len(converted_timestamps)
    if processing_ms:
        processing = np.asarray(processing_ms, dtype=np.float64)
        deep_result.update(distribution_metrics('processing', processing, 'ms'))
        deep_result['effective_fps_from_mean'] = float(1000.0 / np.mean(processing))
    print_metrics('Deep VO', deep_result)
    print_metrics('Deep VO diagnostics', deep_diagnostics(args.deep_csv))
    vins_result = metrics(
        vins_estimate,
        vins_reference,
        vins_relative_timestamps,
        args.rpe_delta_sec,
        args.rpe_tolerance_sec,
        vins_rotations,
        vins_reference_rotations,
    )
    vins_result['coverage_percent'] = 100.0 * len(vins_estimate) / len(converted_timestamps)
    print_metrics('VINS-Fusion stereo VO', vins_result)
    print(
        'Note: rotation_ate_after_position_alignment is sensitive to camera/body '
        'frame conventions; rotation RPE is the safer cross-system comparison.'
    )

    deep_common, vins_common = common_timestamp_indices(
        deep_timestamps,
        vins_relative_timestamps,
        args.rpe_tolerance_sec,
    )
    if len(deep_common) >= 3:
        print_metrics(
            'Deep VO on common timestamp support',
            metrics(
                deep_estimate[deep_common],
                deep_reference[deep_common],
                deep_timestamps[deep_common],
                args.rpe_delta_sec,
                args.rpe_tolerance_sec,
                deep_rotations[deep_common] if deep_rotations is not None else None,
                (
                    deep_reference_rotations[deep_common]
                    if deep_reference_rotations is not None else None
                ),
            ),
        )
        print_metrics(
            'VINS-Fusion on common timestamp support',
            metrics(
                vins_estimate[vins_common],
                vins_reference[vins_common],
                vins_relative_timestamps[vins_common],
                args.rpe_delta_sec,
                args.rpe_tolerance_sec,
                vins_rotations[vins_common] if vins_rotations is not None else None,
                (
                    vins_reference_rotations[vins_common]
                    if vins_reference_rotations is not None else None
                ),
            ),
        )


if __name__ == '__main__':
    main()
