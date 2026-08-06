#!/usr/bin/env python3
"""Convert a EuRoC ASL-format sequence to a KITTI-like rectified stereo folder."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R


def read_camera_csv(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(line for line in f if not line.startswith('#'))
        for row in reader:
            if len(row) < 2:
                continue
            rows.append((int(row[0]), row[1]))
    return rows


def read_sensor_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    fx, fy, cx, cy = [float(v) for v in data['intrinsics']]
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.array([float(v) for v in data.get('distortion_coefficients', [])], dtype=np.float64)
    if d.size == 4:
        d = np.array([d[0], d[1], d[2], d[3], 0.0], dtype=np.float64)
    resolution = tuple(int(v) for v in data['resolution'])
    t_bs = np.array(data['T_BS']['data'], dtype=np.float64).reshape(4, 4)
    return k, d, resolution, t_bs


def read_ground_truth(path):
    poses = []
    if not path.is_file():
        return poses
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(line for line in f if not line.startswith('#'))
        for row in reader:
            if len(row) < 8:
                continue
            ts = int(row[0])
            p = np.array([float(row[1]), float(row[2]), float(row[3])], dtype=np.float64)
            q_wxyz = [float(row[4]), float(row[5]), float(row[6]), float(row[7])]
            rot = R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
            t_w_b = np.eye(4, dtype=np.float64)
            t_w_b[:3, :3] = rot
            t_w_b[:3, 3] = p
            poses.append((ts, t_w_b))
    return poses


def nearest_pose(poses, timestamp_ns, start_index):
    if not poses:
        return None, start_index
    idx = min(start_index, len(poses) - 1)
    while idx + 1 < len(poses) and abs(poses[idx + 1][0] - timestamp_ns) <= abs(poses[idx][0] - timestamp_ns):
        idx += 1
    return poses[idx][1], idx


def make_rectification(k0, d0, k1, d1, size, t_b_c0, t_b_c1):
    # EuRoC T_BS maps sensor coordinates into the body frame. OpenCV
    # stereoRectify expects the transform from camera 0 coordinates to
    # camera 1 coordinates: X_cam1 = R * X_cam0 + T.
    t_c1_c0 = np.linalg.inv(t_b_c1) @ t_b_c0
    r_c0_c1 = t_c1_c0[:3, :3]
    t_c0_c1_vec = t_c1_c0[:3, 3]
    r0, r1, p0, p1, q, _, _ = cv2.stereoRectify(
        k0,
        d0,
        k1,
        d1,
        size,
        r_c0_c1,
        t_c0_c1_vec,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0.0,
    )
    map0 = cv2.initUndistortRectifyMap(k0, d0, r0, p0, size, cv2.CV_16SC2)
    map1 = cv2.initUndistortRectifyMap(k1, d1, r1, p1, size, cv2.CV_16SC2)
    return r0, r1, p0, p1, q, map0, map1


def write_calib(path, p0, p1):
    zero = np.zeros((3, 4), dtype=np.float64)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('P0: ' + ' '.join(f'{v:.12g}' for v in p0.reshape(-1)) + '\n')
        f.write('P1: ' + ' '.join(f'{v:.12g}' for v in p1.reshape(-1)) + '\n')
        f.write('P2: ' + ' '.join(f'{v:.12g}' for v in zero.reshape(-1)) + '\n')
        f.write('P3: ' + ' '.join(f'{v:.12g}' for v in zero.reshape(-1)) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('euroc_sequence', help='EuRoC sequence directory containing mav0/')
    parser.add_argument('output_root', help='Output KITTI-like dataset root')
    parser.add_argument('--sequence', default='00', help='Output sequence id')
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--end-index', type=int, default=-1)
    parser.add_argument('--jpeg-quality', type=int, default=0, help='0 saves PNG; otherwise save JPG quality 1..100')
    args = parser.parse_args()

    euroc = Path(args.euroc_sequence).expanduser().resolve()
    out_root = Path(args.output_root).expanduser().resolve()
    mav0 = euroc / 'mav0'
    cam0 = mav0 / 'cam0'
    cam1 = mav0 / 'cam1'
    if not cam0.is_dir() or not cam1.is_dir():
        raise RuntimeError(f'EuRoC cam0/cam1 folders not found under {mav0}')

    cam0_rows = read_camera_csv(cam0 / 'data.csv')
    cam1_rows = dict(read_camera_csv(cam1 / 'data.csv'))
    k0, d0, resolution0, t_b_c0 = read_sensor_yaml(cam0 / 'sensor.yaml')
    k1, d1, resolution1, t_b_c1 = read_sensor_yaml(cam1 / 'sensor.yaml')
    if resolution0 != resolution1:
        raise RuntimeError(f'Camera resolutions differ: {resolution0} vs {resolution1}')
    size = resolution0

    r0, _, p0, p1, _, map0, map1 = make_rectification(k0, d0, k1, d1, size, t_b_c0, t_b_c1)
    baseline = abs(float(p1[0, 3]) / float(p1[0, 0])) if abs(float(p1[0, 0])) > 1e-9 else 0.0
    t_c0_rect = np.eye(4, dtype=np.float64)
    t_c0_rect[:3, :3] = r0.T

    sequence_dir = out_root / 'sequences' / args.sequence
    left_out = sequence_dir / 'image_0'
    right_out = sequence_dir / 'image_1'
    poses_dir = out_root / 'poses'
    left_out.mkdir(parents=True, exist_ok=True)
    right_out.mkdir(parents=True, exist_ok=True)
    poses_dir.mkdir(parents=True, exist_ok=True)

    end_index = args.end_index if args.end_index >= 0 else len(cam0_rows) - 1
    selected = cam0_rows[args.start_index:end_index + 1]
    gt = read_ground_truth(mav0 / 'state_groundtruth_estimate0' / 'data.csv')
    gt_idx = 0

    times = []
    output_poses = []
    first_ts = selected[0][0]
    extension = 'png' if args.jpeg_quality <= 0 else 'jpg'
    jpg_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, args.jpeg_quality))]

    for out_idx, (timestamp_ns, left_name) in enumerate(selected):
        right_name = cam1_rows.get(timestamp_ns)
        if right_name is None:
            continue
        left_img = cv2.imread(str(cam0 / 'data' / left_name), cv2.IMREAD_GRAYSCALE)
        right_img = cv2.imread(str(cam1 / 'data' / right_name), cv2.IMREAD_GRAYSCALE)
        if left_img is None or right_img is None:
            continue

        left_rect = cv2.remap(left_img, map0[0], map0[1], cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, map1[0], map1[1], cv2.INTER_LINEAR)
        out_name = f'{out_idx:06d}.{extension}'
        if extension == 'png':
            cv2.imwrite(str(left_out / out_name), left_rect)
            cv2.imwrite(str(right_out / out_name), right_rect)
        else:
            cv2.imwrite(str(left_out / out_name), left_rect, jpg_params)
            cv2.imwrite(str(right_out / out_name), right_rect, jpg_params)

        times.append((timestamp_ns - first_ts) * 1.0e-9)
        t_w_b, gt_idx = nearest_pose(gt, timestamp_ns, gt_idx)
        if t_w_b is not None:
            output_poses.append(t_w_b @ t_b_c0 @ t_c0_rect)

    write_calib(sequence_dir / 'calib.txt', p0, p1)
    with open(sequence_dir / 'times.txt', 'w', encoding='utf-8') as f:
        for value in times:
            f.write(f'{value:.9f}\n')
    with open(poses_dir / f'{args.sequence}.txt', 'w', encoding='utf-8') as f:
        if output_poses:
            first_pose_inv = np.linalg.inv(output_poses[0])
            for pose in output_poses:
                relative_pose = first_pose_inv @ pose
                f.write(' '.join(f'{v:.12g}' for v in relative_pose[:3, :].reshape(-1)) + '\n')

    print(f'Wrote {len(times)} rectified EuRoC stereo frames to {sequence_dir}')
    print(f'Wrote poses to {poses_dir / (args.sequence + ".txt")} ({len(output_poses)} poses)')
    print('Deep VO launch parameters:')
    print(f'  fx: {float(p0[0, 0]):.9f}')
    print(f'  fy: {float(p0[1, 1]):.9f}')
    print(f'  cx: {float(p0[0, 2]):.9f}')
    print(f'  cy: {float(p0[1, 2]):.9f}')
    print(f'  baseline: {baseline:.9f}')


if __name__ == '__main__':
    main()
