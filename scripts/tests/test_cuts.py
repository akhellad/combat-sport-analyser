import cv2
import numpy as np

cap = cv2.VideoCapture("../combat.mp4")
fps_video = int(cap.get(cv2.CAP_PROP_FPS))

prev_hist = None
frame_idx = 0
cuts = []

print(f"FPS: {fps_video}")
print(f"Total frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
print(f"Duration: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps_video:.2f}s")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    if prev_hist is not None:
        similarity = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
        timestamp = frame_idx / fps_video

        if similarity < 0.85:
            cuts.append((frame_idx, timestamp, similarity))
            print(f"🔴 CUT  frame {frame_idx:5d}  t={timestamp:6.2f}s  similarity={similarity:.4f}")
        elif similarity < 0.92:
            print(f"🟡 LOW  frame {frame_idx:5d}  t={timestamp:6.2f}s  similarity={similarity:.4f}")

    prev_hist = hist
    frame_idx += 1

cap.release()

print(f"\nTotal frames: {frame_idx}")
print(f"Cuts detected (< 0.85): {len(cuts)}")
for f, t, s in cuts:
    print(f"  frame {f}, t={t:.2f}s, similarity={s:.4f}")