#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import numpy as np


ROS_FROM_OPTICAL = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def load_kitti_poses(path, convert_optical_to_ros=True):
    poses = []
    with open(path, "r", encoding="utf-8") as pose_file:
        for line in pose_file:
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            if values.size != 12:
                continue
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :] = values.reshape((3, 4))
            rotation = pose[:3, :3]
            translation = pose[:3, 3]
            if convert_optical_to_ros:
                rotation = ROS_FROM_OPTICAL @ rotation @ ROS_FROM_OPTICAL.T
                translation = ROS_FROM_OPTICAL @ translation
            converted = np.eye(4, dtype=np.float64)
            converted[:3, :3] = rotation
            converted[:3, 3] = translation
            poses.append(converted)
    return poses


def to_float(value):
    if value in (None, ""):
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def load_csv_trajectory(path, backend):
    samples = []
    with open(path, newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        required = {"pose_tx", "pose_ty", "pose_tz"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing pose columns {sorted(missing)}. "
                "Run the comparison node again with the updated code."
            )
        for row in reader:
            if row.get("backend") != backend:
                continue
            frame_index = int(float(row.get("processed_frames", 0))) - 1
            position = np.array([
                to_float(row.get("pose_tx")),
                to_float(row.get("pose_ty")),
                to_float(row.get("pose_tz")),
            ], dtype=np.float64)
            if frame_index < 0 or not np.isfinite(position).all():
                continue
            samples.append((frame_index, position))
    return samples


def umeyama_align(source, target, with_scale=False):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = source_centered.T @ target_centered / source.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = 1.0
    if with_scale:
        variance = np.mean(np.sum(source_centered ** 2, axis=1))
        if variance > 0.0:
            scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    aligned = scale * (source @ rotation.T) + translation
    return aligned, scale


def summarize_errors(name, errors):
    return {
        "name": name,
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "min": float(np.min(errors)),
        "max": float(np.max(errors)),
    }


def print_summary(summary):
    print(
        f"{summary['name']}: "
        f"RMSE={summary['rmse']:.3f} m, "
        f"mean={summary['mean']:.3f} m, "
        f"median={summary['median']:.3f} m, "
        f"max={summary['max']:.3f} m"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate stereo_vo_comparison CSV trajectory against KITTI poses."
    )
    parser.add_argument("csv", help="Metrics CSV from stereo_vo_comparison.")
    parser.add_argument("poses", help="KITTI poses file, for example poses/00.txt.")
    parser.add_argument("--backend", default="deep", choices=["orb", "deep"])
    parser.add_argument(
        "--no-convert-optical",
        action="store_true",
        help="Do not convert KITTI optical frame poses into the ROS frame.",
    )
    args = parser.parse_args()

    gt_poses = load_kitti_poses(args.poses, not args.no_convert_optical)
    samples = load_csv_trajectory(args.csv, args.backend)
    if not samples:
        raise RuntimeError(f"No trajectory samples for backend={args.backend}")

    estimated = []
    target = []
    for frame_index, position in samples:
        if frame_index >= len(gt_poses):
            continue
        estimated.append(position)
        target.append(gt_poses[frame_index][:3, 3])

    estimated = np.asarray(estimated, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if estimated.shape[0] < 3:
        raise RuntimeError("Need at least 3 matched poses for evaluation.")

    raw_errors = np.linalg.norm(estimated - target, axis=1)
    se3_aligned, _ = umeyama_align(estimated, target, with_scale=False)
    se3_errors = np.linalg.norm(se3_aligned - target, axis=1)
    sim3_aligned, scale = umeyama_align(estimated, target, with_scale=True)
    sim3_errors = np.linalg.norm(sim3_aligned - target, axis=1)

    print(f"backend={args.backend}, matched_poses={estimated.shape[0]}")
    print_summary(summarize_errors("raw", raw_errors))
    print_summary(summarize_errors("SE3 aligned", se3_errors))
    print_summary(summarize_errors(f"Sim3 aligned scale={scale:.4f}", sim3_errors))


if __name__ == "__main__":
    main()
