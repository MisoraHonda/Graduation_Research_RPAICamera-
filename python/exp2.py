import argparse
import sys
from functools import lru_cache

import time
from collections import deque
from itertools import groupby

import os
import libcamera
import cv2
import numpy as np

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import (NetworkIntrinsics,
                                      postprocess_nanodet_detection)

last_detections = []

fps_window = deque(maxlen=10)

detection_history = []
smoothed_history = []

decision_window = deque(maxlen=5)

confirm_count = 0
confirmed = False

prev_time = time.time()
frame_count = 0


class Detection:
    def __init__(self, coords, category, conf, metadata):
        self.category = category
        self.conf = conf
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)


def parse_detections(metadata: dict):
    global last_detections
    bbox_normalization = intrinsics.bbox_normalization
    bbox_order = intrinsics.bbox_order
    threshold = args.threshold
    iou = args.iou
    max_detections = args.max_detections

    np_outputs = imx500.get_outputs(metadata, add_batch=True)
    input_w, input_h = imx500.get_input_size()
    if np_outputs is None:
        return last_detections

    if intrinsics.postprocess == "nanodet":
        boxes, scores, classes = \
            postprocess_nanodet_detection(
                outputs=np_outputs[0],
                conf=threshold,
                iou_thres=iou,
                max_out_dets=max_detections
            )[0]
        from picamera2.devices.imx500.postprocess import scale_boxes
        boxes = scale_boxes(boxes, 1, 1, input_h, input_w, False, False)
    else:
        boxes, scores, classes = np_outputs[0][0], np_outputs[1][0], np_outputs[2][0]
        if bbox_normalization:
            boxes = boxes / input_h

        if bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]
        boxes = np.array_split(boxes, 4, axis=1)
        boxes = zip(*boxes)

    last_detections = [
        Detection(box, category, score, metadata)
        for box, score, category in zip(boxes, scores, classes)
        if score > threshold
    ]
    return last_detections


@lru_cache
def get_labels():
    labels = intrinsics.labels
    if intrinsics.ignore_dash_labels:
        labels = [label for label in labels if label and label != "-"]
    return labels


def draw_detections(request, stream="main"):
    detections = last_results
    if detections is None:
        return

    labels = get_labels()
    with MappedArray(request, stream) as m:
        for detection in detections:
            x, y, w, h = detection.box
            label = f"{labels[int(detection.category)]} ({detection.conf:.2f})"

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx, ty = x + 5, y + 15

            overlay = m.array.copy()
            cv2.rectangle(
                overlay,
                (tx, ty - th),
                (tx + tw, ty + baseline),
                (255, 255, 255),
                cv2.FILLED
            )
            cv2.addWeighted(overlay, 0.3, m.array, 0.7, 0, m.array)

            cv2.putText(
                m.array, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
            )

            cv2.rectangle(m.array, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if intrinsics.preserve_aspect_ratio:
            bx, by, bw, bh = imx500.get_roi_scaled(request)
            cv2.putText(m.array, "ROI", (bx + 5, by + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            cv2.rectangle(m.array, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str,
                        default="/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk")
    parser.add_argument("--fps", type=int)
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction)
    parser.add_argument("--bbox-order", choices=["yx", "xy"], default="yx")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--max-detections", type=int, default=10)
    parser.add_argument("--ignore-dash-labels", action=argparse.BooleanOptionalAction)
    parser.add_argument("--postprocess", choices=["", "nanodet"], default=None)
    parser.add_argument("-r", "--preserve-aspect-ratio", action=argparse.BooleanOptionalAction)
    parser.add_argument("--labels", type=str)
    parser.add_argument("--print-intrinsics", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    imx500 = IMX500(args.model)
    intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
    intrinsics.task = "object detection"

    for key, value in vars(args).items():
        if key == "labels" and value:
            with open(value) as f:
                intrinsics.labels = f.read().splitlines()
        elif hasattr(intrinsics, key) and value is not None:
            setattr(intrinsics, key, value)

    if intrinsics.labels is None:
        with open("assets/coco_labels.txt") as f:
            intrinsics.labels = f.read().splitlines()

    intrinsics.update_with_defaults()

    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        controls={"FrameRate": intrinsics.inference_rate},
        buffer_count=12,
        transform=libcamera.Transform(rotation=180)
    )

    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=True)

    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()

    last_results = None
    picam2.pre_callback = draw_detections

    try:
        while True:
            last_results = parse_detections(picam2.capture_metadata())

            # ===== ここで全ボックス座標を出力 =====
            if last_results:
                labels = get_labels()
                print("Detected boxes:")
                for i, det in enumerate(last_results):
                    x, y, w, h = det.box
                    label = labels[int(det.category)]
                    print(
                        f"  [{i}] {label} conf={det.conf:.2f} "
                        f"x={x}, y={y}, w={w}, h={h}"
                    )

            now = time.time()
            frame_count += 1

            detected = 1 if last_results else 0
            detection_history.append(detected)

            dt = now - prev_time
            prev_time = now
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_window.append(inst_fps)
            avg_fps_10 = sum(fps_window) / len(fps_window)

            decision_window.append(detected)
            smoothed_detected = 1 if sum(decision_window) >= 3 else 0
            smoothed_history.append(smoothed_detected)

            if smoothed_detected:
                confirm_count += 1
            else:
                confirm_count = 0
                confirmed = False

            if confirm_count >= 3 and not confirmed:
                confirmed = True
                print("[CONFIRMED] Object detected")

            if frame_count % 30 == 0:
                toggles = sum(
                    smoothed_history[i] != smoothed_history[i - 1]
                    for i in range(1, len(smoothed_history))
                ) if len(smoothed_history) > 1 else 0
                flicker_rate = toggles / max(len(smoothed_history) - 1, 1)

                max_streak = 0
                for v, g in groupby(smoothed_history):
                    if v == 1:
                        max_streak = max(max_streak, len(list(g)))

                print(
                    f"Frame {frame_count:5d} | "
                    f"Det(raw): {detected} | "
                    f"Det(smooth): {smoothed_detected} | "
                    f"Inst FPS: {inst_fps:5.2f} | "
                    f"Avg(10) FPS: {avg_fps_10:5.2f} | "
                    f"Flicker: {flicker_rate:4.3f} | "
                    f"MaxStreak: {max_streak}"
                )

    except KeyboardInterrupt:
        print("\n[INFO] Stopping camera...")
    finally:
        picam2.stop()
        picam2.close()
