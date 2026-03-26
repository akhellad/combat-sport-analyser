import numpy as np
import cv2
from sklearn.cluster import KMeans


class FighterAssigner:

    def __init__(self, position_weight: float = 0.4, color_weight: float = 0.6, warmup_frames: int = 30):
        self.slots = {"fighter_a": None, "fighter_b": None}
        self._initialized = False
        self.position_weight = position_weight
        self.color_weight = color_weight
        self._color_profiles = {"fighter_a": None, "fighter_b": None}
        self._warmup_profiles = {"fighter_a": [], "fighter_b": []}
        self._warmup_frames = warmup_frames
        self._frame_count = 0
        self._warmup_done = False
        self._prev_frame_hist = None
        self._camera_cut_cooldown = 0
        self._cooldown_frames = 15
        self._cut_threshold = 0.85
        self._max_persist_frames = 10
        self._lost_count = {"fighter_a": 0, "fighter_b": 0}

    def update(self, detections: list[dict], frame: np.ndarray) -> dict[str, dict | None]:
        for det in detections:
            det["color_profile"] = _extract_color_profile(
                det["bbox"], frame, det["keypoints"], det["keypoints_conf"]
            )

        if not self._initialized:
            if len(detections) < 2:
                return {"fighter_a": None, "fighter_b": None}
            self._prev_frame_hist = _frame_histogram(frame)
            return self._init_slots(detections)

        camera_cut = self._detect_camera_cut(frame)

        if camera_cut:
            self._camera_cut_cooldown = self._cooldown_frames

        if self._camera_cut_cooldown > 0:
            self._camera_cut_cooldown -= 1
            result = self._assign_by_color_only(detections)
        else:
            result = self._assign_by_similarity(detections)

        for label in ("fighter_a", "fighter_b"):
            if result[label] is not None:
                self._lost_count[label] = 0
            else:
                self._lost_count[label] += 1
                if self._lost_count[label] <= self._max_persist_frames:
                    result[label] = self.slots[label]

        self.slots = dict(result)
        self._frame_count += 1

        if not self._warmup_done:
            for label in ("fighter_a", "fighter_b"):
                if result[label] is not None and result[label].get("color_profile") is not None:
                    self._warmup_profiles[label].append(result[label]["color_profile"])

            if self._frame_count >= self._warmup_frames:
                for label in ("fighter_a", "fighter_b"):
                    profiles = self._warmup_profiles[label]
                    if len(profiles) > 0:
                        self._color_profiles[label] = np.median(profiles, axis=0)
                self._warmup_done = True
                self._warmup_profiles = None

        return result

    @property
    def in_cut_cooldown(self) -> bool:
        return self._camera_cut_cooldown > 0

    def _init_slots(self, detections: list[dict]) -> dict[str, dict | None]:
        if len(detections) < 2:
            self.slots["fighter_a"] = detections[0]
            self._color_profiles["fighter_a"] = detections[0]["color_profile"]
            return {"fighter_a": detections[0], "fighter_b": None}

        sorted_by_x = sorted(detections, key=lambda d: _bbox_center(d["bbox"])[0])
        self.slots["fighter_a"] = sorted_by_x[0]
        self.slots["fighter_b"] = sorted_by_x[1]
        self._color_profiles["fighter_a"] = sorted_by_x[0]["color_profile"]
        self._color_profiles["fighter_b"] = sorted_by_x[1]["color_profile"]
        self._initialized = True
        return dict(self.slots)

    def _detect_camera_cut(self, frame: np.ndarray) -> bool:
        current_hist = _frame_histogram(frame)

        if self._prev_frame_hist is None:
            self._prev_frame_hist = current_hist
            return False

        similarity = cv2.compareHist(self._prev_frame_hist, current_hist, cv2.HISTCMP_CORREL)
        self._prev_frame_hist = current_hist
        return similarity < self._cut_threshold

    def _assign_by_color_only(self, detections: list[dict]) -> dict[str, dict | None]:
        result = {"fighter_a": None, "fighter_b": None}

        if len(detections) == 1:
            cost_a = _color_distance(detections[0]["color_profile"], self._color_profiles["fighter_a"])
            cost_b = _color_distance(detections[0]["color_profile"], self._color_profiles["fighter_b"])
            if cost_a <= cost_b:
                result["fighter_a"] = detections[0]
                result["fighter_b"] = self.slots["fighter_b"]
            else:
                result["fighter_b"] = detections[0]
                result["fighter_a"] = self.slots["fighter_a"]

        elif len(detections) >= 2:
            best_pair = None
            best_cost = float("inf")
            for i in range(len(detections)):
                for j in range(len(detections)):
                    if i == j:
                        continue
                    cost = (
                        _color_distance(detections[i]["color_profile"], self._color_profiles["fighter_a"])
                        + _color_distance(detections[j]["color_profile"], self._color_profiles["fighter_b"])
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (i, j)
            result["fighter_a"] = detections[best_pair[0]]
            result["fighter_b"] = detections[best_pair[1]]

        return result

    def _assign_by_similarity(self, detections: list[dict]) -> dict[str, dict | None]:
        result = {"fighter_a": None, "fighter_b": None}
        slot_a = self.slots["fighter_a"]
        slot_b = self.slots["fighter_b"]

        if len(detections) == 1:
            cost_a = self._cost(detections[0], slot_a, "fighter_a") if slot_a else float("inf")
            cost_b = self._cost(detections[0], slot_b, "fighter_b") if slot_b else float("inf")

            if cost_a <= cost_b:
                result["fighter_a"] = detections[0]
                result["fighter_b"] = slot_b
            else:
                result["fighter_b"] = detections[0]
                result["fighter_a"] = slot_a

        elif len(detections) >= 2:
            best_pair = None
            best_cost = float("inf")
            for i in range(len(detections)):
                for j in range(len(detections)):
                    if i == j:
                        continue
                    cost = 0.0
                    if slot_a:
                        cost += self._cost(detections[i], slot_a, "fighter_a")
                    if slot_b:
                        cost += self._cost(detections[j], slot_b, "fighter_b")
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (i, j)
            result["fighter_a"] = detections[best_pair[0]]
            result["fighter_b"] = detections[best_pair[1]]

        return result

    def _cost(self, detection: dict, slot: dict, slot_label: str) -> float:
        pos_dist = np.linalg.norm(_bbox_center(detection["bbox"]) - _bbox_center(slot["bbox"]))
        pos_norm = pos_dist / 500.0
        color_dist = _color_distance(detection["color_profile"], self._color_profiles[slot_label])
        return self.position_weight * pos_norm + self.color_weight * color_dist


def _bbox_center(bbox: np.ndarray) -> np.ndarray:
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


def _color_distance(profile_a: np.ndarray | None, profile_b: np.ndarray | None) -> float:
    if profile_a is None or profile_b is None:
        return 1.0
    return float(cv2.compareHist(
        profile_a.astype(np.float32),
        profile_b.astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA,
    ))


def _frame_histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _extract_color_profile(
    bbox: np.ndarray, frame: np.ndarray,
    keypoints: np.ndarray, keypoints_conf: np.ndarray,
) -> np.ndarray | None:
    h, w = frame.shape[:2]

    LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
    LEFT_HIP, RIGHT_HIP = 11, 12
    LEFT_KNEE, RIGHT_KNEE = 13, 14

    conf_threshold = 0.3
    shoulders_ok = keypoints_conf[LEFT_SHOULDER] > conf_threshold and keypoints_conf[RIGHT_SHOULDER] > conf_threshold
    hips_ok = keypoints_conf[LEFT_HIP] > conf_threshold and keypoints_conf[RIGHT_HIP] > conf_threshold

    if not (shoulders_ok and hips_ok):
        return None

    shoulder_mid_y = int((keypoints[LEFT_SHOULDER][1] + keypoints[RIGHT_SHOULDER][1]) / 2)
    hip_y = int((keypoints[LEFT_HIP][1] + keypoints[RIGHT_HIP][1]) / 2)

    body_left = int((keypoints[LEFT_SHOULDER][0] + keypoints[LEFT_HIP][0]) / 2)
    body_right = int((keypoints[RIGHT_SHOULDER][0] + keypoints[RIGHT_HIP][0]) / 2)
    center_x = (body_left + body_right) // 2
    body_width = body_right - body_left

    bbox_width = int(bbox[2] - bbox[0])
    min_crop_width = max(30, int(bbox_width * 0.3))
    crop_half_w = max(int(body_width * 0.45), min_crop_width // 2)

    left_x = max(0, center_x - crop_half_w)
    right_x = min(w, center_x + crop_half_w)
    shoulder_mid_y = max(0, shoulder_mid_y)
    hip_y = min(h, hip_y)

    if right_x - left_x < 10 or hip_y - shoulder_mid_y < 10:
        return None

    torso_crop = frame[shoulder_mid_y:hip_y, left_x:right_x]
    upper_color = _dominant_color(torso_crop)

    knees_ok = keypoints_conf[LEFT_KNEE] > conf_threshold and keypoints_conf[RIGHT_KNEE] > conf_threshold
    if knees_ok:
        knee_y = int((keypoints[LEFT_KNEE][1] + keypoints[RIGHT_KNEE][1]) / 2)
        knee_y = min(h, knee_y)
        if knee_y - hip_y > 10:
            shorts_crop = frame[hip_y:knee_y, left_x:right_x]
            lower_color = _dominant_color(shorts_crop)
        else:
            lower_color = None
    else:
        bbox_bottom = int(bbox[3])
        shorts_end = hip_y + int((bbox_bottom - hip_y) * 0.5)
        shorts_end = min(h, shorts_end)
        if shorts_end - hip_y > 10:
            shorts_crop = frame[hip_y:shorts_end, left_x:right_x]
            lower_color = _dominant_color(shorts_crop)
        else:
            lower_color = None

    if upper_color is None:
        return None

    if lower_color is None:
        return np.concatenate([upper_color, upper_color])

    return np.concatenate([upper_color, lower_color])


def _dominant_color(crop: np.ndarray, n_clusters: int = 2) -> np.ndarray | None:
    if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()

    hist = np.concatenate([hist_h, hist_s, hist_v])
    total = hist.sum()
    if total > 0:
        hist = hist / total

    return hist

def _is_dark_clothing(bbox: np.ndarray, frame: np.ndarray, threshold: float = 0.6) -> bool:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    bh = y2 - y1
    bw = x2 - x1
    if bh < 20 or bw < 10:
        return False

    crop = frame[y1 + int(bh * 0.15):y2 - int(bh * 0.15), x1 + int(bw * 0.1):x2 - int(bw * 0.1)]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    dark_mask = hsv[:, :, 2] < 60
    dark_ratio = dark_mask.sum() / dark_mask.size

    return dark_ratio > threshold