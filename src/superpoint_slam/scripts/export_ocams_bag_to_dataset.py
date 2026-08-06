#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image


LEFT_K = np.array([981.8727364826541, 0.0, 630.6208077161051,
                   0.0, 987.2588308446318, 336.1823199773236,
                   0.0, 0.0, 1.0], dtype=np.float64).reshape(3, 3)
LEFT_D = np.array([-0.4207125953182132, 0.17311201879643634,
                   0.0053899145253142, -0.0013952919278149834, 0.0])
LEFT_R = np.array([0.9999215146528552, 0.012029943081863032, 0.003499286182510159,
                   -0.012015005631123381, 0.9999187475498739, -0.004258865808626374,
                   -0.00355023577020522, 0.004216487606877173, 0.9999848084137264]).reshape(3, 3)
LEFT_P = np.array([947.3188021721304, 0.0, 613.3820495605469, 0.0,
                   0.0, 947.3188021721304, 333.06871795654297, 0.0,
                   0.0, 0.0, 1.0, 0.0]).reshape(3, 4)

RIGHT_K = np.array([973.7849921054398, 0.0, 633.2929084211514,
                    0.0, 979.0786031080752, 331.44512654255027,
                    0.0, 0.0, 1.0], dtype=np.float64).reshape(3, 3)
RIGHT_D = np.array([-0.4236070928183219, 0.17535954394821227,
                    0.0035576438814818884, -0.0011196793256042952, 0.0])
RIGHT_R = np.array([0.9999370256388233, 0.009062224005643592, 0.006619732068198093,
                    -0.009090195906748626, 0.9999498303798916, 0.004207738300215244,
                    -0.006581268491721351, -0.004267647981933891, 0.9999692365696768]).reshape(3, 3)
RIGHT_P = np.array([947.3188021721304, 0.0, 613.3820495605469, -109.23719962591773,
                    0.0, 947.3188021721304, 333.06871795654297, 0.0,
                    0.0, 0.0, 1.0, 0.0]).reshape(3, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sequence", default="00")
    args = parser.parse_args()

    seq_dir = Path(args.out) / "sequences" / args.sequence
    left_dir = seq_dir / "image_0"
    right_dir = seq_dir / "image_1"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    calib = (
        "P0: 947.318802172 0 613.382049561 0 0 947.318802172 333.068717957 0 0 0 1 0\n"
        "P1: 947.318802172 0 613.382049561 -109.237199626 0 947.318802172 333.068717957 0 0 0 1 0\n"
        "P2: 0 0 0 0 0 0 0 0 0 0 0 0\n"
        "P3: 0 0 0 0 0 0 0 0 0 0 0 0\n"
    )
    (seq_dir / "calib.txt").write_text(calib)

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=args.bag, storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )

    size = (1280, 720)
    left_maps = cv2.initUndistortRectifyMap(
        LEFT_K, LEFT_D, LEFT_R, LEFT_P[:, :3], size, cv2.CV_16SC2
    )
    right_maps = cv2.initUndistortRectifyMap(
        RIGHT_K, RIGHT_D, RIGHT_R, RIGHT_P[:, :3], size, cv2.CV_16SC2
    )

    idx = 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != "/image_raw":
            continue

        msg = deserialize_message(data, Image)

        if msg.width != 1280 or msg.height != 720:
            raise RuntimeError(f"Expected 1280x720, got {msg.width}x{msg.height}")

        raw = np.frombuffer(msg.data, dtype=np.uint8)
        img_2ch = raw.reshape((msg.height, msg.width, 2))

        right_bayer = img_2ch[:, :, 0]
        left_bayer = img_2ch[:, :, 1]

        left_gray = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2GRAY)
        right_gray = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2GRAY)

        left_rect = cv2.remap(left_gray, left_maps[0], left_maps[1], cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_gray, right_maps[0], right_maps[1], cv2.INTER_LINEAR)

        name = f"{idx:06d}.png"
        cv2.imwrite(str(left_dir / name), left_rect)
        cv2.imwrite(str(right_dir / name), right_rect)

        idx += 1
        if idx % 100 == 0:
            print(f"saved {idx} stereo frames")

    print(f"done: {idx} stereo frames")
    print(seq_dir)


if __name__ == "__main__":
    main()
