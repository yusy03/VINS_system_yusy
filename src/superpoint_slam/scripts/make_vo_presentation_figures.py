#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_deep_metrics_csv import (  # noqa: E402
    ROS_FROM_OPTICAL,
    align_positions,
    compute_rpe,
    convert_samples_optical_to_ros,
    load_deep_metrics,
    load_kitti_positions,
    summarize,
)


def load_kitti_txt_positions(path):
    positions = []
    with Path(path).expanduser().open('r', encoding='utf-8') as pose_file:
        for line in pose_file:
            values = np.fromstring(line, sep=' ', dtype=np.float64)
            if values.size != 12:
                continue
            pose = values.reshape((3, 4))
            positions.append(ROS_FROM_OPTICAL @ pose[:3, 3])
    if not positions:
        raise RuntimeError(f'No trajectory poses found in {path}')
    return np.asarray(positions, dtype=np.float64)


def matched_deep_arrays(csv_path, gt_positions, start, count, align):
    samples, processing_ms = load_deep_metrics(csv_path)
    samples = convert_samples_optical_to_ros(samples)
    target = []
    estimated = []
    for frame_index, position in samples:
        gt_index = start + frame_index
        if gt_index >= len(gt_positions):
            continue
        target.append(gt_positions[gt_index])
        estimated.append(position)
        if count > 0 and len(target) >= count:
            break
    target = np.asarray(target, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    aligned, _ = align_positions(estimated, target, align)
    return target, aligned, processing_ms


def aligned_file_trajectory(est_path, gt_positions, start, count, align):
    estimated = load_kitti_txt_positions(est_path)
    n = min(len(estimated), len(gt_positions) - start)
    if count > 0:
        n = min(n, count)
    target = gt_positions[start:start + n]
    estimated = estimated[:n]
    aligned, _ = align_positions(estimated, target, align)
    return target, aligned


def rmse_summary(target, estimated):
    errors = np.linalg.norm(estimated - target, axis=1)
    return summarize(errors)


def make_trajectory_plot(output, gt, deep, vins):
    fig, ax = plt.subplots(figsize=(9, 6), dpi=180)
    ax.plot(gt[:, 0], gt[:, 1], color='#f2c500', linewidth=3.0, label='Ground Truth')
    ax.plot(vins[:, 0], vins[:, 1], color='#2f80ed', linewidth=2.4, label='VINS-Fusion VO')
    ax.plot(deep[:, 0], deep[:, 1], color='#1db954', linewidth=2.4, label='Deep VO')
    ax.scatter(gt[0, 0], gt[0, 1], color='black', s=36, zorder=5, label='Start')
    ax.set_title('KITTI Seq.00 Short Segment Trajectory', fontsize=16, pad=14)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.axis('equal')
    ax.grid(True, linewidth=0.5, alpha=0.35)
    ax.legend(frameon=True, loc='best')
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def make_metrics_plot(output, deep_metrics, vins_metrics, deep_rpe, vins_rpe, processing_ms):
    labels = ['ATE RMSE [m]', 'RPE trans RMSE [m]', 'Mean time [ms]']
    deep_values = [
        deep_metrics['rmse'],
        deep_rpe['rmse'],
        float(np.mean(processing_ms)) if processing_ms else np.nan,
    ]
    vins_values = [
        vins_metrics['rmse'],
        vins_rpe['rmse'],
        np.nan,
    ]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
    deep_bars = ax.bar(x - width / 2, deep_values, width, label='Deep VO', color='#1db954')
    vins_bars = ax.bar(x + width / 2, vins_values, width, label='VINS-Fusion VO', color='#2f80ed')
    ax.set_title('KITTI Seq.00 Short Segment Metrics', fontsize=16, pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis='y', linewidth=0.5, alpha=0.35)
    ax.legend(frameon=True)

    for bars in (deep_bars, vins_bars):
        for bar in bars:
            height = bar.get_height()
            if not np.isfinite(height):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.02,
                    'offline',
                    ha='center',
                    va='bottom',
                    fontsize=9,
                )
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f'{height:.3f}',
                ha='center',
                va='bottom',
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Create presentation figures for VO comparison.')
    parser.add_argument('--gt', required=True)
    parser.add_argument('--deep-csv', required=True)
    parser.add_argument('--vins-txt', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--align', choices=['origin', 'se2', 'se3', 'sim3'], default='se2')
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_positions = np.asarray(load_kitti_positions(args.gt), dtype=np.float64)
    deep_gt, deep_aligned, processing_ms = matched_deep_arrays(
        args.deep_csv,
        gt_positions,
        args.start,
        args.count,
        args.align,
    )
    vins_gt, vins_aligned = aligned_file_trajectory(
        args.vins_txt,
        gt_positions,
        args.start,
        args.count,
        args.align,
    )

    count = min(len(deep_gt), len(vins_gt), args.count)
    gt_plot = deep_gt[:count]
    deep_plot = deep_aligned[:count]
    vins_plot = vins_aligned[:count]

    deep_metrics = rmse_summary(gt_plot, deep_plot)
    vins_metrics = rmse_summary(gt_plot, vins_plot)
    deep_rpe = compute_rpe(gt_plot, deep_plot, 1)
    vins_rpe = compute_rpe(gt_plot, vins_plot, 1)

    trajectory_path = output_dir / 'kitti_seq00_short0200_trajectory.png'
    metrics_path = output_dir / 'kitti_seq00_short0200_metrics.png'
    make_trajectory_plot(trajectory_path, gt_plot, deep_plot, vins_plot)
    make_metrics_plot(metrics_path, deep_metrics, vins_metrics, deep_rpe, vins_rpe, processing_ms)

    print(f'saved: {trajectory_path}')
    print(f'saved: {metrics_path}')
    print(
        'Deep VO: '
        f'ATE_RMSE={deep_metrics["rmse"]:.3f}m, '
        f'RPE_RMSE={deep_rpe["rmse"]:.3f}m, '
        f'time_mean={np.mean(processing_ms):.2f}ms'
    )
    print(
        'VINS-Fusion VO: '
        f'ATE_RMSE={vins_metrics["rmse"]:.3f}m, '
        f'RPE_RMSE={vins_rpe["rmse"]:.3f}m'
    )


if __name__ == '__main__':
    main()
