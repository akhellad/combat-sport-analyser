from ultralytics import YOLO
from pipeline.fighter_assigner import FighterAssigner, _is_dark_clothing
import cv2
import numpy as np
from collections import deque

model = YOLO("models/yolo26s-pose.pt")
assigner = FighterAssigner()

cap = cv2.VideoCapture("videos/combat.mp4")

L_WRIST, R_WRIST = 9, 10
L_ANKLE, R_ANKLE = 15, 16
L_HIP, R_HIP = 11, 12

STRIKE_KPS = {
    L_WRIST: "L-Punch",
    R_WRIST: "R-Punch",
    L_ANKLE: "L-Kick",
    R_ANKLE: "R-Kick",
}

COLORS = {"fighter_a": (0, 120, 255), "fighter_b": (255, 50, 50)}
WINDOW = 5

histories = {
    "fighter_a": {kp: deque(maxlen=WINDOW) for kp in STRIKE_KPS},
    "fighter_b": {kp: deque(maxlen=WINDOW) for kp in STRIKE_KPS},
}

active_strikes = []
STRIKE_DISPLAY_FRAMES = 20
COOLDOWN = 10
last_strike_frame = {
    "fighter_a": {kp: -999 for kp in STRIKE_KPS},
    "fighter_b": {kp: -999 for kp in STRIKE_KPS},
}
strike_count = {"fighter_a": 0, "fighter_b": 0}

def get_opponent_center(fighters, label):
    opp_label = "fighter_b" if label == "fighter_a" else "fighter_a"
    opp = fighters[opp_label]
    if opp is None:
        return None
    kps = opp["keypoints"]
    center = (kps[L_HIP] + kps[R_HIP]) / 2
    if center[0] <= 0 or center[1] <= 0:
        return None
    return center

def detect_strike(history, opp_center, current_pos):
    if len(history) < WINDOW or opp_center is None:
        return False, 0.0, 0.0

    positions = np.array(list(history))

    velocities = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    peak_vel = velocities.max()
    mean_vel = velocities.mean()

    if peak_vel < 25:
        return False, peak_vel, 0.0

    total_displacement = positions[-1] - positions[0]
    total_dist = np.linalg.norm(total_displacement)
    if total_dist < 10:
        return False, peak_vel, 0.0

    dir_to_opp = opp_center - current_pos
    norm_disp = total_displacement / (total_dist + 1e-6)
    norm_dir = dir_to_opp / (np.linalg.norm(dir_to_opp) + 1e-6)
    cos_sim = float(np.dot(norm_disp, norm_dir))

    is_strike = cos_sim > 0.3 and peak_vel > 25 and mean_vel > 12

    return is_strike, peak_vel, cos_sim

frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame, persist=True, tracker="botsort.yaml",
        conf=0.5, imgsz=640, verbose=False,
    )
    result = results[0]
    annotated = frame.copy()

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

    for label, det in fighters.items():
        if det is None:
            continue

        color = COLORS[label]
        x1, y1, x2, y2 = det["bbox"].astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label[-1].upper(), (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        for kp_idx in range(17):
            x, y = int(det["keypoints"][kp_idx][0]), int(det["keypoints"][kp_idx][1])
            if x > 0 and y > 0:
                cv2.circle(annotated, (x, y), 3, color, -1)

        opp_center = get_opponent_center(fighters, label)

        for kp_idx, name in STRIKE_KPS.items():
            pos = det["keypoints"][kp_idx]
            if pos[0] <= 0 or pos[1] <= 0:
                continue

            histories[label][kp_idx].append(pos.copy())

            if frame_idx - last_strike_frame[label][kp_idx] < COOLDOWN:
                continue

            is_strike, peak_vel, cos_sim = detect_strike(
                histories[label][kp_idx], opp_center, pos
            )

            if is_strike:
                strike_count[label] += 1
                last_strike_frame[label][kp_idx] = frame_idx
                active_strikes.append({
                    "frame": frame_idx,
                    "label": label,
                    "name": name,
                    "pos": (int(pos[0]), int(pos[1])),
                    "vel": peak_vel,
                    "cos": cos_sim,
                })

    active_strikes = [s for s in active_strikes if frame_idx - s["frame"] < STRIKE_DISPLAY_FRAMES]

    for s in active_strikes:
        age = frame_idx - s["frame"]
        radius = int(20 + age * 2)
        thickness = max(1, 3 - age // 5)
        cv2.circle(annotated, s["pos"], radius, (0, 0, 255), thickness)
        cv2.putText(annotated, f"{s['name']} v={s['vel']:.0f}",
                    (s["pos"][0] + 20, s["pos"][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    h = annotated.shape[0]
    cv2.rectangle(annotated, (0, h - 60), (300, h), (0, 0, 0), -1)
    cv2.putText(annotated, f"Fighter A: {strike_count['fighter_a']} strikes",
                (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_a"], 2)
    cv2.putText(annotated, f"Fighter B: {strike_count['fighter_b']} strikes",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_b"], 2)

    cv2.imshow("Strike Debug", annotated)
    key = cv2.waitKey(50) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        cv2.waitKey(0)

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

print(f"\nFinal counts:")
print(f"  Fighter A: {strike_count['fighter_a']} strikes")
print(f"  Fighter B: {strike_count['fighter_b']} strikes")