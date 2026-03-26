import sys
sys.path.insert(0, "..")

from ultralytics import YOLO
from pipeline.fighter_assigner import _extract_color_profile, _bbox_center
import cv2
import numpy as np

model = YOLO("yolo26s-pose.pt")
cap = cv2.VideoCapture("combat5.mp4")

profiles_by_position = {"left": [], "right": []}

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % 3 != 0:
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

    detections = []
    for i in top2:
        center_x = (boxes[i][0] + boxes[i][2]) / 2
        profile = _extract_color_profile(boxes[i], frame, kps[i], kps_conf[i])
        if profile is not None:
            detections.append({"center_x": center_x, "profile": profile})

    if len(detections) == 2:
        sorted_dets = sorted(detections, key=lambda d: d["center_x"])
        profiles_by_position["left"].append(sorted_dets[0]["profile"])
        profiles_by_position["right"].append(sorted_dets[1]["profile"])

    frame_idx += 1

cap.release()

left = np.array(profiles_by_position["left"])
right = np.array(profiles_by_position["right"])

print(f"Samples collected: {len(left)}")
print(f"Profile size: {left.shape[1]} values")
print()

left_mean = left.mean(axis=0)
right_mean = right.mean(axis=0)
left_std = left.std(axis=0).mean()
right_std = right.std(axis=0).mean()

inter_distance = np.linalg.norm(left_mean - right_mean)

print(f"Left fighter  - mean std per channel: {left_std:.1f}")
print(f"Right fighter - mean std per channel: {right_std:.1f}")
print(f"Distance between fighters: {inter_distance:.1f}")
print(f"Ratio (inter / avg_intra): {inter_distance / ((left_std + right_std) / 2):.2f}")
print()
print("=> Ratio > 3.0 = colors are very discriminant")
print("=> Ratio 1.5-3.0 = colors help but not enough alone")
print("=> Ratio < 1.5 = colors are not reliable")