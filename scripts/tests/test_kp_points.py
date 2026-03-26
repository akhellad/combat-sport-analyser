import sys
sys.path.insert(0, "..")

from ultralytics import YOLO
import cv2
import numpy as np

KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

REQUIRED = {
    0: "nose",
    5: "left_shoulder",
    6: "right_shoulder",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
}

model = YOLO("yolo26s-pose.pt")
cap = cv2.VideoCapture("combat2.mp4")

conf_sums = {idx: [] for idx in REQUIRED}
below_threshold = {idx: 0 for idx in REQUIRED}
total = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) < 2:
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    kps_conf = result.keypoints.conf.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    top2 = areas.argsort()[::-1][:2].copy()

    for i in top2:
        total += 1
        for idx in REQUIRED:
            conf_sums[idx].append(float(kps_conf[i][idx]))
            if kps_conf[i][idx] < 0.5:
                below_threshold[idx] += 1

cap.release()

print(f"Total detections: {total}")
print(f"\n{'Keypoint':<20} {'Mean conf':>10} {'Below 0.5':>10} {'% below':>10}")
print("-" * 55)
for idx in sorted(REQUIRED.keys()):
    name = REQUIRED[idx]
    mean_conf = np.mean(conf_sums[idx])
    below = below_threshold[idx]
    pct = below / total * 100
    print(f"{name:<20} {mean_conf:>10.3f} {below:>10} {pct:>9.1f}%")