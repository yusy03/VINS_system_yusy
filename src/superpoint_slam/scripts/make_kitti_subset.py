#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path


def link_or_copy(src: Path, dst: Path, copy_files: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src)


def main():
    parser = argparse.ArgumentParser(
        description='Create a short KITTI odometry sequence subset for quick VO tests.'
    )
    parser.add_argument(
        '--source',
        default='~/datasets/KITTI/odometry/dataset/sequences/00',
        help='Source KITTI sequence directory.',
    )
    parser.add_argument(
        '--output',
        default='~/ros2_ws/results/kitti_seq00_short_0200',
        help='Output subset directory.',
    )
    parser.add_argument('--start', type=int, default=0, help='First source frame index.')
    parser.add_argument('--count', type=int, default=200, help='Number of frames.')
    parser.add_argument(
        '--copy',
        action='store_true',
        help='Copy images instead of creating symlinks.',
    )
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f'Source sequence directory not found: {source}')

    left_dir = source / 'image_0'
    right_dir = source / 'image_1'
    times_path = source / 'times.txt'
    calib_path = source / 'calib.txt'
    for required in (left_dir, right_dir, times_path, calib_path):
        if not required.exists():
            raise SystemExit(f'Missing required KITTI item: {required}')

    with times_path.open('r', encoding='utf-8') as times_file:
        times = [line for line in times_file if line.strip()]

    end = min(args.start + args.count, len(times))
    if args.start < 0 or args.start >= end:
        raise SystemExit(f'Invalid frame range: start={args.start}, count={args.count}')

    output.mkdir(parents=True, exist_ok=True)
    (output / 'image_0').mkdir(exist_ok=True)
    (output / 'image_1').mkdir(exist_ok=True)

    shutil.copy2(calib_path, output / 'calib.txt')
    with (output / 'times.txt').open('w', encoding='utf-8') as subset_times:
        base_time = float(times[args.start].strip())
        for line in times[args.start:end]:
            subset_times.write(f'{float(line.strip()) - base_time:.6f}\n')

    for out_idx, src_idx in enumerate(range(args.start, end)):
        name = f'{src_idx:06d}.png'
        out_name = f'{out_idx:06d}.png'
        link_or_copy(left_dir / name, output / 'image_0' / out_name, args.copy)
        link_or_copy(right_dir / name, output / 'image_1' / out_name, args.copy)

    print(f'Created KITTI subset: {output}')
    print(f'Frames: source {args.start}..{end - 1} -> subset 0..{end - args.start - 1}')


if __name__ == '__main__':
    main()
