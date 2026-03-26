from ultralytics import YOLO
from pipeline.fighter_assigner import FighterAssigner, _is_dark_clothing
import cv2
import numpy as np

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

prev_positions = {"fighter_a": {}, "fighter_b": {}}
VEL_THRESHOLD = 30.0
MAX_VEL = 150.0
DIRECTION_THRESHOLD = 0.3

active_strikes = []
STRIKE_DISPLAY_FRAMES = 15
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

            prev = prev_positions[label].get(kp_idx)
            if prev is None:
                prev_positions[label][kp_idx] = pos.copy()
                continue

            vel_vec = pos - prev
            vel = np.linalg.norm(vel_vec)
            prev_positions[label][kp_idx] = pos.copy()

            if vel < VEL_THRESHOLD or vel > MAX_VEL or opp_center is None:
                continue

            dir_to_opp = opp_center - pos
            norm_vel = vel_vec / (vel + 1e-6)
            norm_dir = dir_to_opp / (np.linalg.norm(dir_to_opp) + 1e-6)
            cos_sim = float(np.dot(norm_vel, norm_dir))

            if cos_sim > DIRECTION_THRESHOLD:
                strike_count[label] += 1
                active_strikes.append({
                    "frame": frame_idx,
                    "label": label,
                    "name": name,
                    "pos": (int(pos[0]), int(pos[1])),
                    "vel": vel,
                    "cos": cos_sim,
                })

    active_strikes = [s for s in active_strikes if frame_idx - s["frame"] < STRIKE_DISPLAY_FRAMES]

    for s in active_strikes:
        age = frame_idx - s["frame"]
        alpha = 1.0 - (age / STRIKE_DISPLAY_FRAMES)
        color = COLORS[s["label"]]
        radius = int(20 + age * 2)
        thickness = max(1, int(3 * alpha))

        cv2.circle(annotated, s["pos"], radius, (0, 0, 255), thickness)
        cv2.putText(annotated, s["name"], (s["pos"][0] + 20, s["pos"][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    h = annotated.shape[0]
    cv2.rectangle(annotated, (0, h - 60), (300, h), (0, 0, 0), -1)
    cv2.putText(annotated, f"Fighter A strikes: {strike_count['fighter_a']}",
                (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_a"], 2)
    cv2.putText(annotated, f"Fighter B strikes: {strike_count['fighter_b']}",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_b"], 2)

    cv2.imshow("Velocity Debug", annotated)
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