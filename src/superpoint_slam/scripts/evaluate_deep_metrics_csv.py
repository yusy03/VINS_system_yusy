#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


ROS_FROM_OPTICAL = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def load_kitti_positions(path, convert_optical_to_ros=True):
    positions = []
    with Path(path).expanduser().open('r', encoding='utf-8') as pose_file:
        for line in pose_file:
            values = np.fromstring(line, sep=' ', dtype=np.float64)
            if values.size != 12:
                continue
            pose = values.reshape((3, 4))
            position = pose[:3, 3]
            if convert_optical_to_ros:
                position = ROS_FROM_OPTICAL @ position
            positions.append(position.astype(np.float64))
    if not positions:
        raise RuntimeError(f'No KITTI poses found in {path}')
    return positions


def to_float(value, default=math.nan):
    if value in (None, ''):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def to_int(value, default=-1):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_deep_metrics(path):
    samples = []
    processing_times = []
    with Path(path).expanduser().open(newline='', encoding='utf-8') as metrics_file:
        reader = csv.DictReader(metrics_file)
        required = {'frame_index', 'pose_x_m', 'pose_y_m', 'pose_z_m'}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f'{path} is missing required columns: {sorted(missing)}')

        for row in reader:
            processed = to_int(row.get('processed'), 1)
            vio_updated = to_int(row.get('vio_updated'), 0)
            if processed == 0 or vio_updated == 0:
                continue
            frame_index = to_int(row.get('frame_index'))
            position = np.array([
                to_float(row.get('pose_x_m')),
                to_float(row.get('pose_y_m')),
                to_float(row.get('pose_z_m')),
            ], dtype=np.float64)
            if frame_index < 0 or not np.isfinite(position).all():
                continue
            samples.append((frame_index, position))
            processing_ms = to_float(row.get('processing_time_ms'))
            if math.isfinite(processing_ms):
                processing_times.append(processing_ms)
    if not samples:
        raise RuntimeError(f'No valid deep VO samples found in {path}')
    return samples, processing_times


def convert_samples_optical_to_ros(samples):
    converted = []
    for frame_index, position in samples:
        converted.append((frame_index, ROS_FROM_OPTICAL @ position))
    return converted


def umeyama(source, target, with_scale=False):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / source.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = 1.0
    if with_scale:
        variance = np.mean(np.sum(source_centered * source_centered, axis=1))
        if variance > 0.0:
            scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def align_positions(estimated, target, mode):
    mode = mode.lower()
    if mode in ('none', 'raw'):
        return estimated, 1.0
    if mode in ('origin', 'translation'):
        return estimated - estimated[0] + target[0], 1.0
    if mode == 'se2':
        est_xy = estimated[:, :2]
        tgt_xy = target[:, :2]
        est_center = np.mean(est_xy, axis=0)
        tgt_center = np.mean(tgt_xy, axis=0)
        est_zero = est_xy - est_center
        tgt_zero = tgt_xy - tgt_center
        h = est_zero.T @ tgt_zero
        u, _, vt = np.linalg.svd(h)
        rot = vt.T @ u.T
        if np.linalg.det(rot) < 0.0:
            vt[-1, :] *= -1.0
            rot = vt.T @ u.T
        aligned = estimated.copy()
        aligned[:, :2] = (rot @ est_zero.T).T + tgt_center
        aligned[:, 2] += float(np.mean(target[:, 2] - aligned[:, 2]))
        return aligned, 1.0
    if mode in ('se3', 'sim3'):
        scale, rotation, translation = umeyama(estimated, target, with_scale=mode == 'sim3')
        return scale * (rotation @ estimated.T).T + translation, scale
    raise RuntimeError(f'Unsupported align mode: {mode}')


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {'rmse': math.nan, 'mean': math.nan, 'median': math.nan, 'min': math.nan, 'max': math.nan}
    return {
        'rmse': float(np.sqrt(np.mean(values ** 2))),
        'mean': float(np.mean(values)),
        'median': float(np.median(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
    }


def compute_rpe(target, estimated, delta):
    if delta <= 0 or len(target) <= delta:
        return summarize([])
    errors = []
    for index in range(len(target) - delta):
        gt_delta = target[index + delta] - target[index]
        est_delta = estimated[index + delta] - estimated[index]
        errors.append(float(np.linalg.norm(est_delta - gt_delta)))
    return summarize(errors)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate stereo_tensor_pipeline metrics CSV against KITTI ground truth.'
    )
    parser.add_argument('--csv', required=True, help='Deep VO metrics CSV from stereo_tensor_pipeline.')
    parser.add_argument('--gt', required=True, help='KITTI poses txt, e.g. dataset/poses/00.txt.')
    parser.add_argument('--start', type=int, default=0, help='GT start index for a subset.')
    parser.add_argument('--count', type=int, default=0, help='Maximum number of matched poses; 0 uses all.')
    parser.add_argument('--align', choices=['none', 'origin', 'se2', 'se3', 'sim3'], default='se2')
    parser.add_argument(
        '--no-convert-est-optical',
        action='store_true',
        help='Do not convert estimated optical-frame positions into the ROS base frame.',
    )
    parser.add_argument('--rpe-delta', type=int, default=1)
    parser.add_argument('--save-json', default='', help='Optional output JSON path.')
    args = parser.parse_args()

    gt_positions = load_kitti_positions(args.gt)
    samples, processing_ms = load_deep_metrics(args.csv)
    if not args.no_convert_est_optical:
        samples = convert_samples_optical_to_ros(samples)

    target = []
    estimated = []
    for frame_index, position in samples:
        gt_index = args.start + frame_index
        if gt_index >= len(gt_positions):
            continue
        target.append(gt_positions[gt_index])
        estimated.append(position)
        if args.count > 0 and len(target) >= args.count:
            break

    if len(target) < 3:
        raise RuntimeError('Need at least 3 matched poses for evaluation.')

    target = np.asarray(target, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    aligned, scale = align_positions(estimated, target, args.align)
    ate_errors = np.linalg.norm(aligned - target, axis=1)

    result = {
        'csv': str(Path(args.csv).expanduser()),
        'gt': str(Path(args.gt).expanduser()),
        'start': args.start,
        'count': int(len(target)),
        'align': args.align,
        'scale': float(scale),
        'ate_m': summarize(ate_errors),
        'rpe_delta': args.rpe_delta,
        'rpe_translation_m': compute_rpe(target, aligned, args.rpe_delta),
        'processing_time_ms': summarize(processing_ms),
    }

    print(f'poses={result["count"]}, align={args.align}, scale={scale:.6f}')
    print(
        'ATE RMSE: '
        f'{result["ate_m"]["rmse"]:.3f} m '
        f'(mean={result["ate_m"]["mean"]:.3f}, max={result["ate_m"]["max"]:.3f})'
    )
    print(
        f'RPE trans RMSE @ {args.rpe_delta} frame: '
        f'{result["rpe_translation_m"]["rmse"]:.3f} m '
        f'(mean={result["rpe_translation_m"]["mean"]:.3f})'
    )
    print(
        'Processing time: '
        f'mean={result["processing_time_ms"]["mean"]:.2f} ms, '
        f'max={result["processing_time_ms"]["max"]:.2f} ms'
    )

    if args.save_json:
        output = Path(args.save_json).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', encoding='utf-8') as json_file:
            json.dump(result, json_file, indent=2)
        print(f'Saved: {output}')


if __name__ == '__main__':
    main()
