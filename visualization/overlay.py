import cv2
import numpy as np


COLORS = {
    "fighter_a": (0, 120, 255),
    "fighter_b": (255, 50, 50),
}

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _scale(value: int, frame_w: int) -> int:
    return max(1, int(value * frame_w / 1280))


def draw_overlay(annotated: np.ndarray, fighters: dict, analyzer, frame_idx: int, skeleton_mode: bool = False):
    h, w = annotated.shape[:2]

    _draw_trails(annotated, analyzer, w)
    _draw_fighters(annotated, fighters, w, skeleton_mode)
    _draw_top_bar(annotated, analyzer, h, w)
    _draw_bottom_bar(annotated, analyzer, frame_idx, h, w)


def _draw_fighters(annotated, fighters, frame_w, skeleton_mode: bool = False):
    line_t = _scale(2, frame_w)
    point_r = _scale(5, frame_w)
    font_scale = frame_w / 1280
    label_t = _scale(2, frame_w)

    for label, det in fighters.items():
        if det is None:
            continue
        color = COLORS[label]
        kps = det["keypoints"]
        kp_conf = det["keypoints_conf"]

        for i, j in SKELETON:
            if kps[i][0] > 0 and kps[j][0] > 0 and kp_conf[i] > 0.3 and kp_conf[j] > 0.3:
                pt1 = (int(kps[i][0]), int(kps[i][1]))
                pt2 = (int(kps[j][0]), int(kps[j][1]))
                cv2.line(annotated, pt1, pt2, color, line_t)

        for idx in range(17):
            x, y = int(kps[idx][0]), int(kps[idx][1])
            if x > 0 and y > 0 and kp_conf[idx] > 0.3:
                cv2.circle(annotated, (x, y), point_r, color, -1)
                cv2.circle(annotated, (x, y), point_r, (255, 255, 255), max(1, line_t // 2))

        # label above bbox
        x1, y1 = int(det["bbox"][0]), int(det["bbox"][1])
        name = f"FIGHTER {label[-1].upper()}"
        cv2.putText(annotated, name, (x1, y1 - _scale(10, frame_w)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, color, label_t)


def _draw_trails(annotated, analyzer, frame_w):
    trail_t = _scale(3, frame_w)

    for label in ("fighter_a", "fighter_b"):
        trail = analyzer.get_trail(label)
        if len(trail) < 2:
            continue

        color = COLORS[label]
        for i in range(1, len(trail)):
            dist = np.linalg.norm(np.array(trail[i]) - np.array(trail[i - 1]))
            if dist > 100:
                continue

            alpha = i / len(trail)
            thickness = max(1, int(alpha * trail_t))
            faded = tuple(int(c * alpha * 0.6) for c in color)
            pt1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
            pt2 = (int(trail[i][0]), int(trail[i][1]))
            cv2.line(annotated, pt1, pt2, faded, thickness)


def _draw_top_bar(annotated, analyzer, h, w):
    s = w / 1280
    bar_h = int(55 * s)

    overlay = annotated[:bar_h, :].copy()
    cv2.rectangle(annotated, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.2, annotated[:bar_h, :], 0.8, 0, annotated[:bar_h, :])

    phase, phase_color = analyzer.get_fight_phase()
    pad = int(15 * s)
    font = 0.5 * s
    font_big = 0.55 * s
    thick = max(1, int(1.5 * s))
    thick_bold = max(1, int(2 * s))

    # fighter A label + bar
    cv2.putText(annotated, "FIGHTER A", (pad, int(20 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, font, COLORS["fighter_a"], thick_bold)

    bar_section_w = int((w - 180 * s) / 2)
    bar_y = int(28 * s)
    bar_inner_h = int(12 * s)

    a_x = pad
    activity_a = analyzer.get_current_activity("fighter_a", window=15)
    fill_a = min(activity_a / 100.0, 1.0)
    cv2.rectangle(annotated, (a_x, bar_y), (a_x + bar_section_w, bar_y + bar_inner_h), (30, 30, 30), -1)
    fill_w_a = int(bar_section_w * fill_a)
    cv2.rectangle(annotated, (a_x + bar_section_w - fill_w_a, bar_y),
                  (a_x + bar_section_w, bar_y + bar_inner_h), COLORS["fighter_a"], -1)
    cv2.rectangle(annotated, (a_x, bar_y), (a_x + bar_section_w, bar_y + bar_inner_h), (50, 50, 50), 1)

    # fighter B label + bar
    b_text = "FIGHTER B"
    b_text_size = cv2.getTextSize(b_text, cv2.FONT_HERSHEY_SIMPLEX, font, thick_bold)[0]
    cv2.putText(annotated, b_text, (w - pad - b_text_size[0], int(20 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, font, COLORS["fighter_b"], thick_bold)

    b_x = w - pad - bar_section_w
    activity_b = analyzer.get_current_activity("fighter_b", window=15)
    fill_b = min(activity_b / 100.0, 1.0)
    cv2.rectangle(annotated, (b_x, bar_y), (b_x + bar_section_w, bar_y + bar_inner_h), (30, 30, 30), -1)
    fill_w_b = int(bar_section_w * fill_b)
    cv2.rectangle(annotated, (b_x, bar_y), (b_x + fill_w_b, bar_y + bar_inner_h), COLORS["fighter_b"], -1)
    cv2.rectangle(annotated, (b_x, bar_y), (b_x + bar_section_w, bar_y + bar_inner_h), (50, 50, 50), 1)

    # phase indicator centered
    phase_text_size = cv2.getTextSize(phase, cv2.FONT_HERSHEY_SIMPLEX, font_big, thick_bold)[0]
    phase_x = w // 2 - phase_text_size[0] // 2
    bg_pad = int(8 * s)
    cv2.rectangle(annotated,
                  (phase_x - bg_pad, bar_y - int(2 * s)),
                  (phase_x + phase_text_size[0] + bg_pad, bar_y + bar_inner_h + int(2 * s)),
                  phase_color, -1)
    cv2.putText(annotated, phase, (phase_x, bar_y + bar_inner_h - int(1 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, font_big, (255, 255, 255), thick_bold)


def _draw_bottom_bar(annotated, analyzer, frame_idx, h, w):
    s = w / 1280
    bar_h = int(58 * s)
    y_start = h - bar_h

    overlay = annotated[y_start:, :].copy()
    cv2.rectangle(annotated, (0, y_start), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.15, annotated[y_start:, :], 0.85, 0, annotated[y_start:, :])

    pad = int(15 * s)
    font = 0.45 * s
    thick = max(1, int(1.5 * s))

    # time
    fps = analyzer.fps if analyzer.fps > 0 else 30
    seconds = frame_idx / fps
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    time_text = f"{minutes}:{secs:02d}"
    time_size = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)[0]
    cv2.putText(annotated, time_text, (w // 2 - time_size[0] // 2, y_start + int(16 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, font, (200, 200, 200), thick)

    # activity graph
    graph_w = w - pad * 2
    graph_h = int(28 * s)
    graph_x = pad
    graph_y = y_start + int(22 * s)

    cv2.rectangle(annotated, (graph_x, graph_y), (graph_x + graph_w, graph_y + graph_h), (20, 20, 20), -1)

    visible_frames = min(300, frame_idx)
    if visible_frames < 2:
        return

    for label in ("fighter_a", "fighter_b"):
        color = COLORS[label]
        raw = analyzer.activity[label]
        start = max(0, len(raw) - visible_frames)
        segment = raw[start:]

        if len(segment) < 2:
            continue

        window = min(8, len(segment))
        smoothed = np.convolve(segment, np.ones(window) / window, mode="same")
        max_val = max(np.max(smoothed), 1.0)

        points = []
        for i, val in enumerate(smoothed):
            px = graph_x + int(i / len(smoothed) * graph_w)
            py = graph_y + graph_h - int((val / max_val) * graph_h * 0.85)
            py = max(graph_y, min(graph_y + graph_h, py))
            points.append((px, py))

        if len(points) >= 2:
            pts = np.array(points, dtype=np.int32)
            faded = tuple(int(c * 0.6) for c in color)
            cv2.polylines(annotated, [pts], False, faded, max(1, int(1.5 * s)), cv2.LINE_AA)

    cv2.rectangle(annotated, (graph_x, graph_y), (graph_x + graph_w, graph_y + graph_h), (35, 35, 35), 1)