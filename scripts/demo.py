import sys
import argparse
import subprocess
import imageio

sys.path.insert(0, ".")

from ultralytics import YOLO
from pipeline.fighter_assigner import FighterAssigner, _is_dark_clothing
from pipeline.analyzer import FightAnalyzer
from visualization.overlay import draw_overlay
from visualization.dashboard import generate_dashboard
import cv2
import numpy as np
import time
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, default="videos/combat.mp4")
parser.add_argument("--output", type=str, default="output.mp4")
parser.add_argument("--dashboard", type=str, default="dashboard.png")
parser.add_argument("--live", action="store_true")
parser.add_argument("--save", action="store_true")
parser.add_argument("--skeleton", action="store_true", help="start in skeleton mode")
args = parser.parse_args()

model = YOLO("models/yolo26s-pose.pt")
assigner = FighterAssigner()

cap = cv2.VideoCapture(args.input)
fps_video = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

analyzer = FightAnalyzer(fps=fps_video)

ffmpeg_process = None
if not args.live or args.save:
    ffmpeg_process = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", str(fps_video),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        args.output,
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

# Initialize variables for GIF recording
gif_frames = []
recording_gif = False

start_time = time.time()
frame_count = 0
pbar = tqdm(total=total_frames, desc="Processing", unit="frame") if not args.live else None

skeleton_mode = args.skeleton

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame, persist=True, tracker="botsort.yaml",
        conf=0.5, imgsz=640, verbose=False,
    )
    result = results[0]

    if skeleton_mode:
        annotated = np.zeros_like(frame)
    else:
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

    if assigner.in_cut_cooldown:
        analyzer.reset_trails()

    analyzer.update(fighters, frame.shape)
    draw_overlay(annotated, fighters, analyzer, frame_count, skeleton_mode=skeleton_mode)

    if recording_gif:
        gif_frames.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

    if ffmpeg_process:
        ffmpeg_process.stdin.write(annotated.tobytes())

    frame_count += 1

    if args.live:
        cv2.imshow("Combat Analyzer", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            skeleton_mode = not skeleton_mode
        elif key == ord("r"):
            recording_gif = not recording_gif
            if not recording_gif and gif_frames:
                gif_path = f"recording_{frame_count}.gif"
                imageio.mimsave(gif_path, gif_frames, fps=10)
                print(f"GIF saved: {gif_path}")
                gif_frames = []
    else:
        pbar.update(1)

if ffmpeg_process:
    ffmpeg_process.stdin.close()
    ffmpeg_process.wait()
if pbar:
    pbar.close()
cap.release()
cv2.destroyAllWindows()

elapsed = time.time() - start_time
fps = frame_count / elapsed if elapsed > 0 else 0
print(f"\nFrames: {frame_count}, Average FPS: {fps:.1f}")

if not args.live or args.save:
    print(f"Video saved: {args.output}")
    dashboard_path = generate_dashboard(analyzer, args.dashboard)
    print(f"Dashboard saved: {dashboard_path}")

summary = analyzer.get_summary()
print(f"\n{'='*50}")
print(f"FIGHT SUMMARY")
print(f"{'='*50}")
print(f"Duration: {summary['fight']['duration_seconds']}s")
for label in ("fighter_a", "fighter_b"):
    s = summary[label]
    print(f"\n{label.replace('_', ' ').title()}:")
    print(f"  Avg activity:    {s['avg_activity']}")
    print(f"  Upper body:      {s['avg_upper_activity']}")
    print(f"  Lower body:      {s['avg_lower_activity']}")
    print(f"  Max burst:       {s['max_activity']}")
    print(f"  Distance:        {s['distance_covered']:.3f}")