import numpy as np
from collections import deque
from scipy.signal import butter, lfilter


def _butter_lowpass(cutoff: float, fs: float, order: int = 2):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low")
    return b, a


class FightAnalyzer:

    def __init__(self, fps: int = 30):
        self.fps = fps
        self.frame_count = 0

        self.positions = {"fighter_a": [], "fighter_b": []}
        self.activity = {"fighter_a": [], "fighter_b": []}
        self.activity_upper = {"fighter_a": [], "fighter_b": []}
        self.activity_lower = {"fighter_a": [], "fighter_b": []}

        self._prev_keypoints = {"fighter_a": None, "fighter_b": None}
        self._trails = {"fighter_a": deque(maxlen=45), "fighter_b": deque(maxlen=45)}

        # raw keypoint history for filtering
        self._kp_buffer_size = 15
        self._kp_history = {
            "fighter_a": deque(maxlen=self._kp_buffer_size),
            "fighter_b": deque(maxlen=self._kp_buffer_size),
        }

        # butterworth filter params
        self._filter_cutoff = 4.0  # Hz — keeps movements slower than 4Hz (eliminates jitter)
        self._b, self._a = _butter_lowpass(self._filter_cutoff, fps)

        self.UPPER_KPS = [5, 6, 7, 8, 9, 10]
        self.LOWER_KPS = [11, 12, 13, 14, 15, 16]
        self.L_HIP, self.R_HIP = 11, 12

    def _get_filtered_keypoints(self, label: str) -> np.ndarray | None:
        history = self._kp_history[label]
        if len(history) < 5:
            return None

        arr = np.array(list(history))  # (T, 17, 2)
        filtered = np.empty_like(arr)
        for kp in range(17):
            for coord in range(2):
                signal = arr[:, kp, coord]
                if np.all(signal == 0):
                    filtered[:, kp, coord] = signal
                else:
                    filtered[:, kp, coord] = lfilter(self._b, self._a, signal)

        return filtered[-1]

    def update(self, fighters: dict, frame_shape: tuple):
        h, w = frame_shape[:2]

        for label in ("fighter_a", "fighter_b"):
            det = fighters[label]
            if det is None:
                self.positions[label].append(None)
                self.activity[label].append(0.0)
                self.activity_upper[label].append(0.0)
                self.activity_lower[label].append(0.0)
                continue

            kps = det["keypoints"]
            self._kp_history[label].append(kps.copy())

            filtered_kps = self._get_filtered_keypoints(label)
            if filtered_kps is None:
                filtered_kps = kps

            hip_center = (filtered_kps[self.L_HIP] + filtered_kps[self.R_HIP]) / 2

            norm_pos = np.array([hip_center[0] / w, hip_center[1] / h])
            self.positions[label].append(norm_pos)
            self._trails[label].append(hip_center.copy())

            prev = self._prev_keypoints[label]
            if prev is not None:
                prev_hip = (prev[self.L_HIP] + prev[self.R_HIP]) / 2
                body_displacement = hip_center - prev_hip

                upper_vel = 0.0
                for i in self.UPPER_KPS:
                    if filtered_kps[i][0] > 0 and prev[i][0] > 0:
                        kp_movement = (filtered_kps[i] - prev[i]) - body_displacement
                        upper_vel += np.linalg.norm(kp_movement)

                lower_vel = 0.0
                for i in self.LOWER_KPS:
                    if filtered_kps[i][0] > 0 and prev[i][0] > 0:
                        kp_movement = (filtered_kps[i] - prev[i]) - body_displacement
                        lower_vel += np.linalg.norm(kp_movement)

                self.activity[label].append(upper_vel + lower_vel)
                self.activity_upper[label].append(upper_vel)
                self.activity_lower[label].append(lower_vel)
            else:
                self.activity[label].append(0.0)
                self.activity_upper[label].append(0.0)
                self.activity_lower[label].append(0.0)

            self._prev_keypoints[label] = filtered_kps.copy()

        self.frame_count += 1

    def reset_trails(self):
        self._trails["fighter_a"].clear()
        self._trails["fighter_b"].clear()
        self._prev_keypoints["fighter_a"] = None
        self._prev_keypoints["fighter_b"] = None
        self._kp_history["fighter_a"].clear()
        self._kp_history["fighter_b"].clear()

    def get_trail(self, label: str) -> list:
        return list(self._trails[label])

    def get_current_activity(self, label: str, window: int = 15) -> float:
        recent = self.activity[label][-window:]
        if not recent:
            return 0.0
        raw = sum(recent) / len(recent)

        long_window = min(len(self.activity[label]), self.fps * 10)
        long_recent = self.activity[label][-long_window:]
        if long_recent:
            baseline = np.percentile(long_recent, 55)
        else:
            baseline = 15.0

        return max(0.0, raw - baseline)

    def get_fight_phase(self, window: int = 15) -> tuple[str, tuple[int, int, int]]:
        activity_a = self.get_current_activity("fighter_a", window)
        activity_b = self.get_current_activity("fighter_b", window)

        threshold_high = 40.0
        threshold_low = 15.0

        a_high = activity_a > threshold_high
        b_high = activity_b > threshold_high
        a_some = activity_a > threshold_low
        b_some = activity_b > threshold_low

        if a_high and b_high:
            return "EXCHANGE", (0, 50, 255)
        elif a_high and not b_some:
            return "A PRESSING", (0, 120, 255)
        elif b_high and not a_some:
            return "B PRESSING", (255, 50, 50)
        elif a_some or b_some:
            return "ACTIVE", (0, 180, 220)
        else:
            return "OBSERVING", (100, 100, 100)

    def get_summary(self) -> dict:
        summary = {}
        for label in ("fighter_a", "fighter_b"):
            positions = [p for p in self.positions[label] if p is not None]
            activities = self.activity[label]
            upper = self.activity_upper[label]
            lower = self.activity_lower[label]

            total_distance = 0.0
            for i in range(1, len(positions)):
                total_distance += np.linalg.norm(positions[i] - positions[i - 1])

            summary[label] = {
                "distance_covered": round(total_distance, 4),
                "avg_activity": round(np.mean(activities), 2) if activities else 0,
                "avg_upper_activity": round(np.mean(upper), 2) if upper else 0,
                "avg_lower_activity": round(np.mean(lower), 2) if lower else 0,
                "max_activity": round(max(activities), 2) if activities else 0,
                "frames_tracked": len(positions),
            }

        summary["fight"] = {
            "total_frames": self.frame_count,
            "duration_seconds": round(self.frame_count / self.fps, 1),
        }

        return summary