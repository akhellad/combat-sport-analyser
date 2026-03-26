import sys
sys.path.insert(0, "..")

from ultralytics import YOLO
from pipeline.fighter_assigner import _extract_color_profile
import cv2
import numpy as np

model = YOLO("yolo26s-pose.pt")
cap = cv2.VideoCapture("combat2.mp4")

total = 0
null_count = 0
null_frames = []

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)
    result = results[0]

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        kps = result.keypoints.xy.cpu().numpy()
        kps_conf = result.keypoints.conf.cpu().numpy()

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        top2 = areas.argsort()[::-1][:2].copy()

        for i in top2:
            total += 1
            profile = _extract_color_profile(boxes[i], frame, kps[i], kps_conf[i])
            if profile is None:
                null_count += 1
                null_frames.append(frame_idx)

    frame_idx += 1

cap.release()

print(f"Total detections: {total}")
print(f"Null profiles: {null_count} ({null_count/total*100:.1f}%)")
print(f"Frames with null profiles: {len(set(null_frames))}/{frame_idx}")

if null_frames:
    groups = []
    start = null_frames[0]
    prev = null_frames[0]
    for f in null_frames[1:]:
        if f - prev <= 2:
            prev = f
        else:
            groups.append((start, prev))
            start = f
            prev = f
    groups.append((start, prev))

    print(f"\nNull profile clusters:")
    for s, e in groups:
        print(f"  frames {s}-{e} ({e-s+1} frames)")