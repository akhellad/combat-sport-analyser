from ultralytics import YOLO
from pipeline.fighter_assigner import FighterAssigner, _is_dark_clothing
import cv2
import numpy as np
from collections import deque

model = YOLO("models/yolo26s-pose.pt")
assigner = FighterAssigner()

cap = cv2.VideoCapture("videos/combat5.mp4")

NOSE = 0
L_WRIST, R_WRIST = 9, 10
L_ANKLE, R_ANKLE = 15, 16
L_HIP, R_HIP = 11, 12
L_SHOULDER, R_SHOULDER = 5, 6

STRIKE_KPS = {
    L_WRIST: "L-Punch",
    R_WRIST: "R-Punch",
    L_ANKLE: "L-Kick",
    R_ANKLE: "R-Kick",
}

COLORS = {"fighter_a": (0, 120, 255), "fighter_b": (255, 50, 50)}

# track proximity over time
proximity_history = {
    "fighter_a": {kp: deque(maxlen=10) for kp in STRIKE_KPS},
    "fighter_b": {kp: deque(maxlen=10) for kp in STRIKE_KPS},
}

COOLDOWN = 15
last_strike_frame = {
    "fighter_a": {kp: -999 for kp in STRIKE_KPS},
    "fighter_b": {kp: -999 for kp in STRIKE_KPS},
}
last_any_strike = {"fighter_a": -999, "fighter_b": -999}
GLOBAL_COOLDOWN = 10

active_strikes = []
STRIKE_DISPLAY_FRAMES = 20
strike_count = {"fighter_a": 0, "fighter_b": 0}

def get_opponent_body(fighters, label):
    opp_label = "fighter_b" if label == "fighter_a" else "fighter_a"
    opp = fighters[opp_label]
    if opp is None:
        return None, None
    kps = opp["keypoints"]
    bbox = opp["bbox"]

    torso = (kps[L_SHOULDER] + kps[R_SHOULDER] + kps[L_HIP] + kps[R_HIP]) / 4
    if torso[0] <= 0 or torso[1] <= 0:
        torso = np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])

    bbox_diag = np.sqrt((bbox[2] - bbox[0]) ** 2 + (bbox[3] - bbox[1]) ** 2)
    return torso, bbox_diag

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

    y_offset = 30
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

        opp_torso, opp_diag = get_opponent_body(fighters, label)
        if opp_torso is None:
            continue

        for kp_idx, name in STRIKE_KPS.items():
            limb_pos = det["keypoints"][kp_idx]
            if limb_pos[0] <= 0 or limb_pos[1] <= 0:
                continue

            dist_to_opp = np.linalg.norm(limb_pos - opp_torso)
            norm_dist = dist_to_opp / (opp_diag + 1e-6)

            proximity_history[label][kp_idx].append(norm_dist)

            # debug display
            prox_color = (0, 0, 255) if norm_dist < 0.3 else (0, 255, 255) if norm_dist < 0.5 else (0, 255, 0)
            cv2.putText(annotated, f"{name}: {norm_dist:.2f}",
                        (10 if label == "fighter_a" else 450, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, prox_color, 1)
            y_offset += 15

            # draw line from limb to opponent torso
            if norm_dist < 0.5:
                cv2.line(annotated, (int(limb_pos[0]), int(limb_pos[1])),
                         (int(opp_torso[0]), int(opp_torso[1])), prox_color, 1)

            # strike detection
            if frame_idx - last_strike_frame[label][kp_idx] < COOLDOWN:
                continue
            if frame_idx - last_any_strike[label] < GLOBAL_COOLDOWN:
                continue

            hist = list(proximity_history[label][kp_idx])
            if len(hist) < 4:
                continue

            # the limb just entered the close zone after being far
            was_far = any(h > 0.5 for h in hist[-4:-1])
            is_close = norm_dist < 0.3

            if was_far and is_close:
                strike_count[label] += 1
                last_strike_frame[label][kp_idx] = frame_idx
                last_any_strike[label] = frame_idx
                active_strikes.append({
                    "frame": frame_idx,
                    "label": label,
                    "name": name,
                    "pos": (int(limb_pos[0]), int(limb_pos[1])),
                })
                print(f"Frame {frame_idx}: {label} {name} dist={norm_dist:.2f}")

    active_strikes = [s for s in active_strikes if frame_idx - s["frame"] < STRIKE_DISPLAY_FRAMES]

    for s in active_strikes:
        age = frame_idx - s["frame"]
        radius = int(20 + age * 2)
        thickness = max(1, 3 - age // 5)
        cv2.circle(annotated, s["pos"], radius, (0, 0, 255), thickness)
        cv2.putText(annotated, s["name"],
                    (s["pos"][0] + 20, s["pos"][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    h = annotated.shape[0]
    cv2.rectangle(annotated, (0, h - 60), (300, h), (0, 0, 0), -1)
    cv2.putText(annotated, f"Fighter A: {strike_count['fighter_a']} strikes",
                (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_a"], 2)
    cv2.putText(annotated, f"Fighter B: {strike_count['fighter_b']} strikes",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["fighter_b"], 2)

    cv2.imshow("Proximity Strike Detection", annotated)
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