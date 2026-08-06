#!/usr/bin/env python3
"""Create a temporary stereo dataset with image stream order/vertical fixes."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def shift_image_y(image, shift_px):
    if shift_px == 0:
        return image.copy()
    height, width = image.shape[:2]
    matrix = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(shift_px)]])
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def copy_or_link(src, dst):
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def parse_kitti_calibration(path):
    matrices = {}
    if not path.is_file():
        return matrices
    for line in path.read_text(encoding='utf-8').splitlines():
        if ':' not in line:
            continue
        name, values = line.split(':', 1)
        numbers = [float(value) for value in values.split()]
        if len(numbers) == 12:
            matrices[name.strip()] = np.asarray(numbers, dtype=np.float64).reshape(3, 4)
    return matrices


def write_kitti_calibration(path, matrices, swap_left_right):
    if 'P0' not in matrices or 'P1' not in matrices:
        return False

    p0 = matrices['P0'].copy()
    p1 = matrices['P1'].copy()
    if swap_left_right:
        p0, p1 = p1, p0

    baseline = abs((p0[0, 3] - p1[0, 3]) / p0[0, 0]) if p0[0, 0] != 0.0 else 0.0
    left_out = p0.copy()
    left_out[0, 3] = 0.0
    left_out[1, 3] = 0.0
    left_out[2, 3] = 0.0
    right_out = left_out.copy()
    right_out[0, 3] = -left_out[0, 0] * baseline

    output = dict(matrices)
    output['P0'] = left_out
    output['P1'] = right_out
    with path.open('w', encoding='utf-8') as handle:
        for name in ('P0', 'P1', 'P2', 'P3'):
            matrix = output.get(name, np.zeros((3, 4), dtype=np.float64))
            handle.write(name + ': ' + ' '.join(f'{value:.12g}' for value in matrix.reshape(-1)) + '\n')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source_sequence', type=Path)
    parser.add_argument('output_sequence', type=Path)
    parser.add_argument('--shift-right-y', type=int, default=0)
    parser.add_argument('--shift-left-y', type=int, default=0)
    parser.add_argument(
        '--swap-left-right',
        action='store_true',
        help='Write source image_1 as output image_0 and source image_0 as output image_1.',
    )
    parser.add_argument('--png-compression', type=int, default=3, choices=range(0, 10))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    source = args.source_sequence.expanduser()
    output = args.output_sequence.expanduser()
    if output.exists():
        if not args.overwrite:
            raise RuntimeError(f'{output} exists; use --overwrite')
        shutil.rmtree(output)

    left_src = source / 'image_0'
    right_src = source / 'image_1'
    if not left_src.is_dir() or not right_src.is_dir():
        raise RuntimeError(f'Missing image_0/image_1 under {source}')

    left_out = output / 'image_0'
    right_out = output / 'image_1'
    left_out.mkdir(parents=True)
    right_out.mkdir(parents=True)

    image_params = [cv2.IMWRITE_PNG_COMPRESSION, args.png_compression]
    left_files = sorted(left_src.glob('*.png'))
    if not left_files:
        raise RuntimeError(f'No left PNG files found in {left_src}')

    for index, left_path in enumerate(left_files):
        right_path = right_src / left_path.name
        if not right_path.is_file():
            raise RuntimeError(f'Missing right image for {left_path.name}')

        output_left_path = right_path if args.swap_left_right else left_path
        output_right_path = left_path if args.swap_left_right else right_path

        if args.shift_left_y:
            image = cv2.imread(str(output_left_path), cv2.IMREAD_GRAYSCALE)
            shifted = shift_image_y(image, args.shift_left_y)
            cv2.imwrite(str(left_out / left_path.name), shifted, image_params)
        else:
            copy_or_link(output_left_path, left_out / left_path.name)

        if args.shift_right_y:
            image = cv2.imread(str(output_right_path), cv2.IMREAD_GRAYSCALE)
            shifted = shift_image_y(image, args.shift_right_y)
            cv2.imwrite(str(right_out / right_path.name), shifted, image_params)
        else:
            copy_or_link(output_right_path, right_out / right_path.name)

        if index and index % 200 == 0:
            print(f'  shifted {index} frames', flush=True)

    for name in ('times.txt', 'timestamps_ns.txt'):
        src = source / name
        if src.is_file():
            shutil.copy2(src, output / name)

    source_calibration = source / 'calib.txt'
    output_calibration = output / 'calib.txt'
    if source_calibration.is_file():
        matrices = parse_kitti_calibration(source_calibration)
        if not write_kitti_calibration(output_calibration, matrices, args.swap_left_right):
            shutil.copy2(source_calibration, output_calibration)

    metadata = {}
    source_metadata = source / 'sequence.json'
    if source_metadata.is_file():
        metadata = json.loads(source_metadata.read_text(encoding='utf-8'))
    metadata.update({
        'vertical_shift_source_sequence': str(source),
        'shift_left_y_px': args.shift_left_y,
        'shift_right_y_px': args.shift_right_y,
        'swap_left_right': args.swap_left_right,
        'temporary_vertical_shift_experiment': True,
    })
    (output / 'sequence.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote shifted sequence to {output}', flush=True)


if __name__ == '__main__':
    main()
