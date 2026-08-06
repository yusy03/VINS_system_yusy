#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_kitti_poses(path: Path):
    poses = []
    with path.open('r', encoding='utf-8') as pose_file:
        for line in pose_file:
            values = np.fromstring(line, sep=' ', dtype=np.float64)
            if values.size != 12:
                continue
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :] = values.reshape((3, 4))
            poses.append(pose)
    if not poses:
        raise RuntimeError(f'No KITTI poses found in {path}')
    return poses


def rotation_angle(rotation):
    value = (np.trace(rotation) - 1.0) * 0.5
    value = float(np.clip(value, -1.0, 1.0))
    return math.acos(value)


def umeyama(source, target, with_scale=False):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / source.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = 1.0
    if with_scale:
        variance = np.mean(np.sum(source_centered * source_centered, axis=1))
        if variance > 0.0:
            scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def apply_alignment(poses, scale, rotation, translation):
    aligned = []
    for pose in poses:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = rotation @ pose[:3, :3]
        out[:3, 3] = scale * rotation @ pose[:3, 3] + translation
        aligned.append(out)
    return aligned


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        'rmse': float(np.sqrt(np.mean(values ** 2))),
        'mean': float(np.mean(values)),
        'median': float(np.median(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
    }


def compute_ate(gt_poses, est_poses):
    errors = [
        float(np.linalg.norm(gt[:3, 3] - est[:3, 3]))
        for gt, est in zip(gt_poses, est_poses)
    ]
    return summarize(errors)


def compute_rpe(gt_poses, est_poses, delta):
    trans_errors = []
    rot_errors_deg = []
    limit = min(len(gt_poses), len(est_poses)) - delta
    for i in range(limit):
        gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        est_rel = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
        error = np.linalg.inv(gt_rel) @ est_rel
        trans_errors.append(float(np.linalg.norm(error[:3, 3])))
        rot_errors_deg.append(math.degrees(rotation_angle(error[:3, :3])))
    return {
        'translation_m': summarize(trans_errors),
        'rotation_deg': summarize(rot_errors_deg),
    }


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate a KITTI-format trajectory txt against KITTI ground truth.'
    )
    parser.add_argument('--gt', required=True, help='KITTI ground truth poses txt.')
    parser.add_argument('--est', required=True, help='Estimated KITTI-format poses txt.')
    parser.add_argument('--start', type=int, default=0, help='GT start frame index.')
    parser.add_argument('--count', type=int, default=0, help='Number of poses to evaluate; 0 uses all matching poses.')
    parser.add_argument('--align', choices=['none', 'se3', 'sim3'], default='se3')
    parser.add_argument('--rpe-delta', type=int, default=1)
    parser.add_argument('--save-json', default='', help='Optional output JSON summary path.')
    args = parser.parse_args()

    gt_all = load_kitti_poses(Path(args.gt).expanduser())
    est_all = load_kitti_poses(Path(args.est).expanduser())

    count = args.count if args.count > 0 else min(len(est_all), len(gt_all) - args.start)
    gt_poses = gt_all[args.start:args.start + count]
    est_poses = est_all[:count]
    count = min(len(gt_poses), len(est_poses))
    gt_poses = gt_poses[:count]
    est_poses = est_poses[:count]
    if count < 3:
        raise RuntimeError('Need at least 3 poses for evaluation.')

    scale = 1.0
    rotation = np.eye(3)
    translation = np.zeros(3)
    if args.align != 'none':
        gt_points = np.array([pose[:3, 3] for pose in gt_poses], dtype=np.float64)
        est_points = np.array([pose[:3, 3] for pose in est_poses], dtype=np.float64)
        scale, rotation, translation = umeyama(
            est_points,
            gt_points,
            with_scale=args.align == 'sim3',
        )
        est_poses = apply_alignment(est_poses, scale, rotation, translation)

    result = {
        'gt': str(Path(args.gt).expanduser()),
        'est': str(Path(args.est).expanduser()),
        'start': args.start,
        'count': count,
        'align': args.align,
        'scale': scale,
        'ate_m': compute_ate(gt_poses, est_poses),
        'rpe_delta': args.rpe_delta,
        'rpe': compute_rpe(gt_poses, est_poses, args.rpe_delta),
    }

    print(f'poses={count}, align={args.align}, scale={scale:.6f}')
    print(
        'ATE RMSE: '
        f"{result['ate_m']['rmse']:.3f} m "
        f"(mean={result['ate_m']['mean']:.3f}, max={result['ate_m']['max']:.3f})"
    )
    print(
        f"RPE trans RMSE @ {args.rpe_delta} frame: "
        f"{result['rpe']['translation_m']['rmse']:.3f} m "
        f"(mean={result['rpe']['translation_m']['mean']:.3f})"
    )
    print(
        f"RPE rot RMSE @ {args.rpe_delta} frame: "
        f"{result['rpe']['rotation_deg']['rmse']:.3f} deg "
        f"(mean={result['rpe']['rotation_deg']['mean']:.3f})"
    )

    if args.save_json:
        output = Path(args.save_json).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', encoding='utf-8') as json_file:
            json.dump(result, json_file, indent=2)
        print(f'Saved: {output}')


if __name__ == '__main__':
    main()
