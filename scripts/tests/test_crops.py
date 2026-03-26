import sys
sys.path.insert(0, "..")

from ultralytics import YOLO
import cv2
import numpy as np
import os

model = YOLO("yolo26s-pose.pt")
cap = cv2.VideoCapture("combat5.mp4")

os.makedirs("crops", exist_ok=True)

frame_idx = 0
saved = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % 30 != 0:
        frame_idx += 1
        continue

    results = model(frame, conf=0.5, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) < 2:
        frame_idx += 1
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.xy.cpu().numpy()
    kps_conf = result.keypoints.conf.cpu().numpy()

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    top2 = areas.argsort()[::-1][:2].copy()

    for rank, i in enumerate(top2):
        LEFT_HIP, RIGHT_HIP = 11, 12
        LEFT_KNEE, RIGHT_KNEE = 13, 14

        if kps_conf[i][LEFT_HIP] < 0.3 or kps_conf[i][RIGHT_HIP] < 0.3:
            continue

        hip_y = int((kps[i][LEFT_HIP][1] + kps[i][RIGHT_HIP][1]) / 2)

        if kps_conf[i][LEFT_KNEE] > 0.3 and kps_conf[i][RIGHT_KNEE] > 0.3:
            knee_y = int((kps[i][LEFT_KNEE][1] + kps[i][RIGHT_KNEE][1]) / 2)
        else:
            knee_y = hip_y + int((boxes[i][3] - hip_y) * 0.5)

        x1, x2 = int(boxes[i][0]), int(boxes[i][2])
        margin = int((x2 - x1) * 0.1)
        left_x = max(0, x1 + margin)
        right_x = min(frame.shape[1], x2 - margin)

        hip_y = max(0, hip_y)
        knee_y = min(frame.shape[0], knee_y)

        if knee_y - hip_y < 10 or right_x - left_x < 10:
            continue

        crop = frame[hip_y:knee_y, left_x:right_x]
        label = "left" if rank == 0 else "right"
        cv2.imwrite(f"crops/frame{frame_idx:04d}_{label}.png", crop)

    saved += 1
    frame_idx += 1

cap.release()
print(f"Saved {saved} frame pairs in crops/")