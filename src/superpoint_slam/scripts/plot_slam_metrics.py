#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def latest_metrics_csv():
    paths = glob.glob(os.path.expanduser('~/.ros/superpoint_slam_metrics_*.csv'))
    if not paths:
        raise FileNotFoundError('No ~/.ros/superpoint_slam_metrics_*.csv files found.')
    return max(paths, key=os.path.getmtime)


def to_float(value, default=float('nan')):
    if value in (None, ''):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def load_rows(path):
    rows = []
    with open(path, newline='') as metrics_file:
        for row in csv.DictReader(metrics_file):
            if 'processed' not in row or row.get('processed') == '1':
                rows.append(row)
    return rows


def series(rows, key):
    return [to_float(row.get(key)) for row in rows]


def event_indices(rows, key):
    xs = []
    ys = []
    for idx, row in enumerate(rows):
        if to_float(row.get(key), 0.0) > 0.0:
            xs.append(idx)
            ys.append(1.0)
    return xs, ys


def mean(values):
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else 0.0


def finite_max(values, default=1.0):
    finite = [value for value in values if value == value]
    return max(finite) if finite else default


def plot_metrics(csv_path, output_path):
    rows = load_rows(csv_path)
    if not rows:
        raise ValueError(f'No processed rows found in {csv_path}')

    x = list(range(len(rows)))
    processing_ms = series(rows, 'processing_time_ms')
    fps = [1000.0 / value if value and value == value else float('nan') for value in processing_ms]
    pnp_inliers = series(rows, 'pnp_inliers')
    stereo_matches = series(rows, 'stereo_matches')
    valid_depth = series(rows, 'valid_depth_points')
    reprojection = series(rows, 'motion_ba_reprojection_error_px')
    pnp_reprojection = series(rows, 'pnp_reprojection_error_px')
    map_points = series(rows, 'map_points')
    keyframe_x, keyframe_y = event_indices(rows, 'keyframe_added')
    loop_x, loop_y = event_indices(rows, 'loop_closure_detected')
    optimized_x, optimized_y = event_indices(rows, 'pose_graph_optimized')

    matcher_counts = {}
    for row in rows:
        matcher = row.get('deep_matcher', '')
        matcher_counts[matcher] = matcher_counts.get(matcher, 0) + 1

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    fig.suptitle(
        f'{Path(csv_path).name} | frames={len(rows)} | '
        f'avg={mean(processing_ms):.1f} ms | fps={mean(fps):.1f} | matcher={matcher_counts}',
        fontsize=11,
    )

    axes[0].plot(x, processing_ms, label='processing ms', linewidth=1.0)
    axes[0].axhline(33.3, color='tab:green', linestyle='--', linewidth=0.8, label='30 FPS target')
    axes[0].set_ylabel('ms')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right')

    axes[1].plot(x, pnp_inliers, label='PnP inliers', linewidth=1.0)
    axes[1].plot(x, stereo_matches, label='stereo matches', linewidth=0.8, alpha=0.7)
    axes[1].plot(x, valid_depth, label='valid depth points', linewidth=0.8, alpha=0.7)
    axes[1].set_ylabel('count')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='upper right')

    axes[2].plot(x, pnp_reprojection, label='PnP reproj px', linewidth=0.9, alpha=0.7)
    axes[2].plot(x, reprojection, label='Motion BA reproj px', linewidth=1.0)
    axes[2].axhline(3.0, color='tab:red', linestyle='--', linewidth=0.8, label='3 px gate')
    axes[2].set_ylabel('px')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc='upper right')

    event_scale = finite_max(map_points)
    axes[3].plot(x, map_points, label='map points', linewidth=1.0)
    axes[3].scatter(keyframe_x, [event_scale * 0.15] * len(keyframe_x), s=14, label='keyframe')
    axes[3].scatter(loop_x, [event_scale * 0.35] * len(loop_x), s=20, label='loop')
    axes[3].scatter(optimized_x, [event_scale * 0.55] * len(optimized_x), s=16, label='pose graph opt')
    axes[3].set_ylabel('map pts/events')
    axes[3].set_xlabel('processed frame')
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc='upper left')

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Plot SuperPoint SLAM metrics CSV.')
    parser.add_argument('csv', nargs='?', default=None, help='Metrics CSV path. Defaults to latest ~/.ros file.')
    parser.add_argument('-o', '--output', default=None, help='Output PNG path.')
    args = parser.parse_args()

    csv_path = args.csv or latest_metrics_csv()
    output = args.output
    if output is None:
        output = Path('results/plots') / f'{Path(csv_path).stem}.png'

    saved = plot_metrics(csv_path, output)
    print(f'Saved plot: {saved}')


if __name__ == '__main__':
    main()
