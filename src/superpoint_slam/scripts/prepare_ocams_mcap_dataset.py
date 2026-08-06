#!/usr/bin/env python3
"""Convert oCamS interleaved Bayer MCAP recordings to a rectified stereo dataset."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image


def load_calibration(path):
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    return {
        'data': data,
        'width': int(data['image_width']),
        'height': int(data['image_height']),
        'k': np.asarray(data['camera_matrix']['data'], dtype=np.float64).reshape(3, 3),
        'd': np.asarray(data['distortion_coefficients']['data'], dtype=np.float64),
        'r': np.asarray(data['rectification_matrix']['data'], dtype=np.float64).reshape(3, 3),
        'p': np.asarray(data['projection_matrix']['data'], dtype=np.float64).reshape(3, 4),
    }


def make_maps(calibration):
    size = (calibration['width'], calibration['height'])
    return cv2.initUndistortRectifyMap(
        calibration['k'], calibration['d'], calibration['r'],
        calibration['p'][:, :3], size, cv2.CV_16SC2,
    )


def output_projections(left, right, rotate_180):
    left_projection = left['p'].copy()
    right_projection = right['p'].copy()
    baseline = abs(
        (left_projection[0, 3] - right_projection[0, 3])
        / left_projection[0, 0]
    )
    if rotate_180:
        for projection in (left_projection, right_projection):
            projection[0, 2] = left['width'] - 1 - projection[0, 2]
            projection[1, 2] = left['height'] - 1 - projection[1, 2]
        # convert_sequence swaps the rotated pair so that image_0/image_1 keep
        # positive left-minus-right disparity.  Keep calib.txt consistent with
        # that image order.
        left_projection, right_projection = right_projection, left_projection

    # Downstream KITTI-style stereo code expects P0 to be the reference camera
    # and P1 to carry a negative tx with the stereo baseline.  Re-canonicalize
    # after any image-order changes so depth does not depend on stale tx values.
    fx = float(left_projection[0, 0])
    fy = float(left_projection[1, 1])
    cx = float(left_projection[0, 2])
    cy = float(left_projection[1, 2])
    left_out = np.array([
        [fx, 0.0, cx, 0.0],
        [0.0, fy, cy, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float64)
    right_out = left_out.copy()
    right_out[0, 3] = -fx * baseline
    return left_out, right_out


def write_kitti_calibration(path, left, right, rotate_180):
    zero = np.zeros((3, 4), dtype=np.float64)
    left_projection, right_projection = output_projections(
        left, right, rotate_180
    )
    with path.open('w', encoding='utf-8') as output:
        for name, matrix in (
            ('P0', left_projection), ('P1', right_projection),
            ('P2', zero), ('P3', zero)
        ):
            output.write(name + ': ' + ' '.join(f'{value:.12g}' for value in matrix.reshape(-1)) + '\n')


def image_timestamp_ns(message, storage_timestamp):
    stamp = message.header.stamp
    value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    return value if value > 0 else int(storage_timestamp)


def convert_sequence(
    mcap_path, sequence_path, left, right, png_compression,
    max_frames=0, rotate_180=False, resize_to_calibration=False,
    center_crop_to_calibration_aspect=False,
    swap_left_right_channels=False,
):
    left_dir = sequence_path / 'image_0'
    right_dir = sequence_path / 'image_1'
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    incomplete = sequence_path / '.incomplete'
    incomplete.write_text('conversion in progress\n', encoding='utf-8')

    left_maps = make_maps(left)
    right_maps = make_maps(right)
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(mcap_path), storage_id='mcap'),
        rosbag2_py.ConverterOptions('cdr', 'cdr'),
    )
    topics = {item.name: item.type for item in reader.get_all_topics_and_types()}
    if topics.get('/image_raw') != 'sensor_msgs/msg/Image':
        raise RuntimeError(f'{mcap_path} does not contain sensor_msgs/msg/Image /image_raw')

    timestamps = []
    frame_count = 0
    previous_timestamp = None
    image_params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
    while reader.has_next():
        topic, serialized, storage_timestamp = reader.read_next()
        if topic != '/image_raw':
            continue
        message = deserialize_message(serialized, Image)
        if (
            not resize_to_calibration
            and (message.width != left['width'] or message.height != left['height'])
        ):
            raise RuntimeError(
                f'Unexpected image size {message.width}x{message.height}; '
                f'expected {left["width"]}x{left["height"]}. '
                'Use --resize-to-calibration only if the calibration was computed '
                'from images resized to the calibration resolution.'
            )
        expected_size = message.width * message.height * 2
        if len(message.data) != expected_size:
            raise RuntimeError(
                f'Unexpected buffer size {len(message.data)}; expected {expected_size}'
            )
        timestamp = image_timestamp_ns(message, storage_timestamp)
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise RuntimeError(
                f'Non-increasing image timestamp at frame {frame_count}: '
                f'{timestamp} <= {previous_timestamp}'
            )
        previous_timestamp = timestamp

        packed = np.frombuffer(message.data, dtype=np.uint8).reshape(
            message.height, message.width, 2
        )
        if swap_left_right_channels:
            left_bayer = packed[:, :, 0]
            right_bayer = packed[:, :, 1]
        else:
            # oCamS transport: channel 0 is right Bayer, channel 1 is left Bayer.
            right_bayer = packed[:, :, 0]
            left_bayer = packed[:, :, 1]
        right_gray = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2GRAY)
        left_gray = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2GRAY)
        if resize_to_calibration and (
            message.width != left['width'] or message.height != left['height']
        ):
            if center_crop_to_calibration_aspect:
                target_aspect = left['width'] / left['height']
                source_aspect = message.width / message.height
                if source_aspect > target_aspect:
                    crop_width = int(round(message.height * target_aspect))
                    x0 = max(0, (message.width - crop_width) // 2)
                    x1 = x0 + crop_width
                    left_gray = left_gray[:, x0:x1]
                    right_gray = right_gray[:, x0:x1]
                elif source_aspect < target_aspect:
                    crop_height = int(round(message.width / target_aspect))
                    y0 = max(0, (message.height - crop_height) // 2)
                    y1 = y0 + crop_height
                    left_gray = left_gray[y0:y1, :]
                    right_gray = right_gray[y0:y1, :]
            size = (left['width'], left['height'])
            left_gray = cv2.resize(left_gray, size, interpolation=cv2.INTER_AREA)
            right_gray = cv2.resize(right_gray, size, interpolation=cv2.INTER_AREA)
        left_rect = cv2.remap(left_gray, left_maps[0], left_maps[1], cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_gray, right_maps[0], right_maps[1], cv2.INTER_LINEAR)
        if rotate_180:
            # A 180-degree rotation reverses image x, and therefore reverses
            # left-minus-right disparity.  Swap the rotated pair to retain the
            # standard positive disparity expected by the stereo pipeline.
            left_rect = cv2.rotate(left_rect, cv2.ROTATE_180)
            right_rect = cv2.rotate(right_rect, cv2.ROTATE_180)
            left_rect, right_rect = right_rect, left_rect
        filename = f'{frame_count:06d}.png'
        if not cv2.imwrite(str(left_dir / filename), left_rect, image_params):
            raise RuntimeError(f'Failed to write left frame {frame_count}')
        if not cv2.imwrite(str(right_dir / filename), right_rect, image_params):
            raise RuntimeError(f'Failed to write right frame {frame_count}')
        timestamps.append(timestamp)
        frame_count += 1
        if max_frames > 0 and frame_count >= max_frames:
            break
        if frame_count % 100 == 0:
            print(f'  {sequence_path.name}: {frame_count} frames', flush=True)

    if frame_count == 0:
        raise RuntimeError(f'No image frames found in {mcap_path}')
    first_timestamp = timestamps[0]
    relative_times = [(value - first_timestamp) * 1.0e-9 for value in timestamps]
    (sequence_path / 'times.txt').write_text(
        ''.join(f'{value:.9f}\n' for value in relative_times), encoding='utf-8'
    )
    (sequence_path / 'timestamps_ns.txt').write_text(
        ''.join(f'{value}\n' for value in timestamps), encoding='utf-8'
    )
    write_kitti_calibration(
        sequence_path / 'calib.txt', left, right, rotate_180
    )
    metadata = {
        'source_mcap': str(mcap_path),
        'source_topic': '/image_raw',
        'source_encoding': 'yuv422_yuy2_interleaved_bayer',
        'resized_to_calibration': resize_to_calibration,
        'center_crop_to_calibration_aspect': center_crop_to_calibration_aspect,
        'frame_count': frame_count,
        'width': left['width'],
        'height': left['height'],
        'first_timestamp_ns': timestamps[0],
        'last_timestamp_ns': timestamps[-1],
        'duration_sec': relative_times[-1],
        'ground_truth_available': False,
        'orientation': 'upright_rotate_180' if rotate_180 else 'sensor_native',
        'swap_left_right_channels': swap_left_right_channels,
    }
    (sequence_path / 'sequence.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
    )
    incomplete.unlink()
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bag_root', type=Path)
    parser.add_argument('output_root', type=Path)
    parser.add_argument('--left-calibration', type=Path, required=True)
    parser.add_argument('--right-calibration', type=Path, required=True)
    parser.add_argument('--png-compression', type=int, default=3, choices=range(0, 10))
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--max-sequences', type=int, default=0)
    parser.add_argument('--rotate-180', action='store_true')
    parser.add_argument(
        '--swap-left-right-channels',
        action='store_true',
        help=(
            'Interpret interleaved channel 0 as left Bayer and channel 1 as '
            'right Bayer. Use this to diagnose left/right channel assignment.'
        ),
    )
    parser.add_argument(
        '--resize-to-calibration',
        action='store_true',
        help=(
            'Resize raw frames to the calibration image_width/image_height before '
            'rectification. Use only when the calibration was computed at that '
            'resized resolution.'
        ),
    )
    parser.add_argument(
        '--center-crop-to-calibration-aspect',
        action='store_true',
        help=(
            'Before resizing, center-crop raw frames to the calibration aspect '
            'ratio. This avoids squeezing 16:9 recordings into 4:3 calibration.'
        ),
    )
    args = parser.parse_args()

    left = load_calibration(args.left_calibration.expanduser().resolve())
    right = load_calibration(args.right_calibration.expanduser().resolve())
    if (left['width'], left['height']) != (right['width'], right['height']):
        raise RuntimeError('Left and right calibration resolutions differ')

    bag_root = args.bag_root.expanduser()
    bag_paths = sorted({
        *bag_root.glob('*.mcap'),
        *bag_root.glob('*/*.mcap'),
    })
    if args.max_sequences > 0:
        bag_paths = bag_paths[:args.max_sequences]
    if not bag_paths:
        raise RuntimeError(f'No MCAP files found below {args.bag_root}')
    output_root = args.output_root.expanduser()
    sequences_root = output_root / 'sequences'
    calibration_root = output_root / 'calibration'
    output_root.mkdir(parents=True, exist_ok=True)
    calibration_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.left_calibration, calibration_root / 'left.yaml')
    shutil.copy2(args.right_calibration, calibration_root / 'right.yaml')

    rows = []
    for sequence_index, mcap_path in enumerate(bag_paths):
        sequence_id = f'{sequence_index:02d}'
        sequence_path = sequences_root / sequence_id
        if sequence_path.exists():
            if not args.overwrite:
                raise RuntimeError(
                    f'{sequence_path} already exists; use --overwrite to replace it'
                )
            shutil.rmtree(sequence_path)
        print(f'[{sequence_id}] {mcap_path}', flush=True)
        metadata = convert_sequence(
            mcap_path, sequence_path, left, right, args.png_compression,
            max_frames=max(0, args.max_frames),
            rotate_180=args.rotate_180,
            resize_to_calibration=args.resize_to_calibration,
            center_crop_to_calibration_aspect=args.center_crop_to_calibration_aspect,
            swap_left_right_channels=args.swap_left_right_channels,
        )
        rows.append({
            'sequence': sequence_id,
            'recording': mcap_path.parent.name,
            **metadata,
        })

    with (output_root / 'manifest.csv').open('w', newline='', encoding='utf-8') as output:
        fieldnames = (
            'sequence', 'recording', 'frame_count', 'duration_sec', 'width', 'height',
            'first_timestamp_ns', 'last_timestamp_ns', 'ground_truth_available',
            'orientation', 'resized_to_calibration',
            'center_crop_to_calibration_aspect', 'swap_left_right_channels',
            'source_topic', 'source_mcap', 'source_encoding',
        )
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    output_left_projection, output_right_projection = output_projections(
        left, right, args.rotate_180
    )
    baseline = -output_right_projection[0, 3] / output_right_projection[0, 0]
    readme = f'''# oCamS Stereo Dataset 2026-06-24

Rectified monochrome stereo sequences converted from ROS 2 MCAP recordings.

- Sequences: {len(rows)}
- Resolution: {left['width']}x{left['height']}
- Left images: `sequences/<id>/image_0/*.png`
- Right images: `sequences/<id>/image_1/*.png`
- Relative timestamps: `sequences/<id>/times.txt`
- Absolute timestamps: `sequences/<id>/timestamps_ns.txt`
- Rectified focal length: {left['p'][0, 0]:.9f} px
- Principal point: ({output_left_projection[0, 2]:.9f}, {output_left_projection[1, 2]:.9f}) px
- Stereo baseline: {baseline:.9f} m
- Orientation: {'upright 180-degree rotation' if args.rotate_180 else 'sensor native'}
- Left/right channels swapped: {args.swap_left_right_channels}
- Resized to calibration resolution: {args.resize_to_calibration}
- Center-cropped to calibration aspect: {args.center_crop_to_calibration_aspect}
- Ground truth: unavailable
'''
    (output_root / 'README.md').write_text(readme, encoding='utf-8')
    print(f'Dataset written to {output_root}', flush=True)


if __name__ == '__main__':
    main()
