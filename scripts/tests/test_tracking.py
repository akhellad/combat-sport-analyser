import sys
sys.path.insert(0, "..")

from ultralytics import YOLO
from pipeline.fighter_assigner import FighterAssigner, _is_dark_clothing
import cv2
import numpy as np

model = YOLO("yolo26s-pose.pt")
assigner = FighterAssigner()

cap = cv2.VideoCapture("../combat.mp4")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

both_tracked = 0
one_tracked = 0
none_tracked = 0
swaps = 0
prev_a_center = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame, persist=True, tracker="botsort.yaml",
        conf=0.5, imgsz=640, verbose=False,
    )
    result = results[0]

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        kps = result.keypoints.xy.cpu().numpy()
        kps_conf = result.keypoints.conf.cpu().numpy()

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        sorted_idx = areas.argsort()[::-1].copy()

        for i in sorted_idx:
            if _is_dark_clothing(boxes[i], frame):
                continue
            detections.append({
                "bbox": boxes[i],
                "keypoints": kps[i],
                "keypoints_conf": kps_conf[i],
            })
            if len(detections) == 2:
                break

    fighters = assigner.update(detections, frame)

    a = fighters["fighter_a"]
    b = fighters["fighter_b"]

    if a is not None and b is not None:
        both_tracked += 1
        a_center = (a["bbox"][0] + a["bbox"][2]) / 2
        if prev_a_center is not None:
            jump = abs(a_center - prev_a_center)
            if jump > 200 and not assigner.in_cut_cooldown:
                swaps += 1
        prev_a_center = a_center
    elif a is not None or b is not None:
        one_tracked += 1
        prev_a_center = None
    else:
        none_tracked += 1
        prev_a_center = None

cap.release()

print(f"Total frames: {total_frames}")
print(f"Both tracked: {both_tracked} ({both_tracked/total_frames*100:.1f}%)")
print(f"One tracked:  {one_tracked} ({one_tracked/total_frames*100:.1f}%)")
print(f"None tracked: {none_tracked} ({none_tracked/total_frames*100:.1f}%)")
print(f"Potential swaps: {swaps}")
print()
if both_tracked / total_frames > 0.90 and swaps <= 3:
    print("=> GOOD - ready to move on")
elif both_tracked / total_frames > 0.80:
    print("=> OK - minor issues, can proceed with caution")
else:
    print("=> NEEDS WORK - tracking not stable enough")