# Combat Sport Analyzer

Real-time combat sports video analysis pipeline using pose estimation and multi-object tracking. The system identifies, tracks and analyzes two fighters from broadcast footage — extracting movement patterns, fight phases and performance metrics without any training or manual annotation.

![Demo 1](assets/exemple1.gif)
![Demo 2](assets/exemple2.gif)

---

## Motivation

Automated sports analysis is a growing field, but most existing tools target team sports (soccer, basketball) where players are well-separated and camera setups are controlled. Combat sports present unique challenges: frequent occlusions between fighters, rapid limb movements, variable camera angles, and broadcast-quality footage with frequent cuts.

This project explores how far a rule-based pipeline can go — assembling state-of-the-art pretrained models (no custom training) into a system that produces meaningful fight analytics from a single broadcast video. A core design principle is **generalizability**: every component is designed to work across different combat sports (boxing, MMA, kickboxing), different broadcast sources, camera angles and fighter appearances — without any video-specific calibration, manual annotation or retraining.

## What it does

Given a video of a boxing, MMA or kickboxing fight, the pipeline:

1. **Detects and tracks** both fighters across camera cuts
2. **Estimates pose** with 17 COCO keypoints per fighter
3. **Assigns persistent identity** (Fighter A / Fighter B) using color profiling
4. **Filters the referee** automatically based on clothing darkness
5. **Analyzes activity** with signal processing (Butterworth filter + dynamic baseline)
6. **Classifies fight phases** in real-time (Exchange, Pressing, Active, Observing)
7. **Generates a post-fight dashboard** with comparative statistics

---

## Pipeline Architecture

```
Input Video
    │
    ▼
┌─────────────────────────────────────┐
│  YOLO26s-pose                       │
│  Detection + 17 keypoints + BoTSORT │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  Referee Filtering                  │
│  HSV dark-clothing detection (V<60) │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  Fighter Assignment                 │
│  HSV histogram color profiling      │
│  Bhattacharyya distance matching    │
│  Camera cut detection + cooldown    │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  Activity Analysis                  │
│  Butterworth low-pass filter (4Hz)  │
│  Relative motion (body-subtracted)  │
│  Dynamic baseline (percentile 55)   │
└─────────────┬───────────────────────┘
              │
              ▼
┌──────────────────┬──────────────────┐
│  Real-time       │  Post-fight      │
│  Overlay         │  Dashboard       │
│  - Skeletons     │  - Activity plot │
│  - Phase label   │  - Phase timeline│
│  - Activity bars │  - Momentum chart│
│  - Trails        │  - Radar profile │
│  - Timeline      │  - Statistics    │
└──────────────────┴──────────────────┘
```

---

## Technical Decisions

### Detection & Pose: YOLO26-pose

YOLO26 (Ultralytics, January 2026) provides detection and pose estimation in a single forward pass. The NMS-free architecture offers 43% faster CPU inference compared to YOLOv11. We use the `s` (small) variant for real-time performance.

### Tracking: BoTSORT

BoTSORT combines motion prediction with appearance-based re-identification. It is integrated directly into Ultralytics, providing persistent track IDs across frames. However, broadcast footage with frequent camera cuts breaks the tracker — our pipeline handles this with explicit cut detection.

### Fighter Identity Assignment

The core challenge: maintaining consistent Fighter A / Fighter B labels across an entire video despite camera cuts, occlusions and the tracker losing IDs.

**Color profiling approach:**
- Extract torso (shoulders → hips) and shorts (hips → knees) crop for each fighter
- Compute HSV histogram (18 H bins + 8 S bins + 8 V bins = 34 values, normalized)
- Compare profiles using Bhattacharyya distance (`cv2.compareHist`)
- Freeze reference profiles after a 30-frame warmup period

This replaced an earlier KMeans-based approach that suffered from unstable cluster ordering between frames. The histogram method achieved a 6.57 inter/intra distance ratio compared to 1.31 with KMeans.

**Camera cut handling:**
- HSV frame histogram correlation between consecutive frames
- When correlation drops below 0.85: trigger 15-frame cooldown
- During cooldown: assignment uses color-only matching (position ignored)
- Trails and keypoint history are reset

### Referee Filtering

Referees in combat sports wear dark clothing. A simple HSV check filters them out: if more than 60% of the bounding box pixels have V < 60 in HSV space, the detection is discarded. The top 2 remaining detections by area are kept as the fighters.

### Activity Analysis

Raw keypoint velocities are noisy — model jitter, compression artifacts and micro-movements all create false activity signals. The pipeline applies three layers of filtering:

1. **Butterworth low-pass filter** (4Hz cutoff, order 2) on raw keypoint positions over a 15-frame buffer. This removes high-frequency jitter while preserving actual limb movements.

2. **Body-relative motion** — the displacement of the hip center (body translation) is subtracted from each keypoint's movement. Walking or advancing doesn't count as activity; only limb movements relative to the torso are measured.

3. **Dynamic baseline subtraction** — the 55th percentile of activity over the last 10 seconds serves as a baseline. Activity below this level is treated as zero. This adapts to each video's rhythm — a nervous fight with constant footwork has a higher baseline than a slow-paced bout.

### Fight Phase Classification

Based on the filtered activity levels:

| Phase | Condition |
|-------|-----------|
| **EXCHANGE** | Both fighters above high threshold |
| **A PRESSING** | Fighter A high, Fighter B low |
| **B PRESSING** | Fighter B high, Fighter A low |
| **ACTIVE** | At least one fighter above low threshold |
| **OBSERVING** | Both fighters below low threshold |

### Strike Detection — An Open Problem

Multiple approaches were explored for detecting individual strikes:

- **Velocity thresholding** on wrist/ankle keypoints — too many false positives from guard movements
- **Velocity + direction toward opponent** — body displacement still caused false triggers
- **Extension-based** (limb distance from anchor) — fragile across camera angles
- **Proximity-based** (limb enters opponent bbox) — unreliable with perspective changes
- **Peak detection** on extension signal — multiple detections per single strike
- **Bbox width expansion** — too sensitive to leg movements and feints

The literature confirms that monocular 2D strike detection from broadcast footage remains an open research problem. Published approaches that achieve high accuracy rely on multi-camera setups, wearable sensors, or supervised classifiers trained on labeled datasets. This project deliberately focuses on what can be achieved with rule-based analysis.

---

### Design Principle: Generalizability

Every technical choice in this pipeline prioritizes working on **any combat video** rather than being tuned for a specific fight or broadcast. This means:

- **No homography or camera calibration** — metrics are computed in relative terms (normalized by bounding box size, body-relative motion) rather than absolute ring coordinates, making them independent of camera position and angle
- **No hardcoded color values** — fighter identity is learned dynamically during a 30-frame warmup, adapting to any outfit combination
- **No sport-specific rules** — the same pipeline processes boxing, MMA and kickboxing without configuration changes
- **Dynamic baselines** — activity thresholds adapt to each video's rhythm rather than using fixed values that would only work for one style of fighting
- **Camera cut resilience** — the system detects and recovers from broadcast editing rather than assuming a fixed viewpoint

## Dashboard

![Dashboard](assets/dashboard.png)

The post-fight dashboard includes:

- **Activity Timeline** — smoothed activity curves for both fighters with exchange zones highlighted in red
- **Fight Phases Over Time** — horizontal timeline showing phase transitions
- **Phase Distribution** — pie chart of time spent in each phase
- **Upper vs Lower Body** — comparison of arm vs leg activity per fighter
- **Fight Momentum** — cumulative activity differential showing who is dominating over time
- **Fighter Profile** — radar chart comparing distance, activity, upper/lower body and burst capacity
- **Fight Summary** — numerical statistics

---

## Tracking Validation

Tested on 3 different combat videos:

| Video | Both Tracked | One Tracked | Swaps | Verdict |
|-------|-------------|-------------|-------|---------|
| Boxing HD | 95.4% | 0.0% | 5 | Good |
| Kickboxing | 88.9% | 2.6% | 12 | OK |
| MMA | 98.0% | 0.0% | 1 | Good |

---

## Usage

### Requirements

```
ultralytics
opencv-python
numpy
scipy
scikit-learn
matplotlib
```

### Quick Start

```bash
# Real-time display
python scripts/demo.py --input videos/fight.mp4 --live

# Save annotated video + dashboard
python scripts/demo.py --input videos/fight.mp4

# Live + save
python scripts/demo.py --input videos/fight.mp4 --live --save

# Skeleton mode (black background)
python scripts/demo.py --input videos/fight.mp4 --skeleton --live

# Toggle skeleton in live mode: press 's' | Quit: press 'q'
```

### Output

- `output.mp4` — annotated video with overlays (H.264, CRF 18)
- `dashboard.png` — post-fight analysis dashboard

---

## Project Structure

```
combat-sport-analyser/
├── pipeline/
│   ├── fighter_assigner.py    # Detection filtering, color profiling, identity assignment
│   └── analyzer.py            # Activity analysis, Butterworth filter, phase detection
├── visualization/
│   ├── overlay.py             # Real-time video overlay (skeletons, bars, timeline)
│   └── dashboard.py           # Post-fight matplotlib dashboard
├── scripts/
│   ├── demo.py                # Main entry point
│   └── tests/                 # Validation and debugging scripts
├── models/                    # YOLO26-pose weights
├── videos/                    # Test videos
├── assets/                    # Demo GIFs and dashboard screenshot
└── notebooks/                 # Exploration notebooks
```

---

## Limitations

- **2D pose estimation** — depth information is lost, making distance-based metrics unreliable when fighters overlap or are at different depths from the camera
- **Camera-dependent metrics** — position heatmaps and distance measurements are in image space, not ring space
- **Strike detection** — individual punch/kick counting is not implemented due to fundamental limitations of monocular 2D analysis (see Technical Decisions)
- **Referee filtering** — relies on dark clothing assumption; may filter dark-clothed fighters or miss light-clothed referees
- **Color profiling** — fighters with identical outfits would not be distinguishable

## Future Work

- Gradio application for Hugging Face Spaces deployment
- 3D pose lifting (MotionBERT / MotionAGFormer) for depth-aware analysis
- Temporal action recognition (ST-GCN++) for strike classification
- Multi-round analysis with automatic round detection
- Fighter identification from face/body recognition

---

## References

- **YOLO26** — Ultralytics (2026). NMS-free real-time detection and pose estimation.
- **BoTSORT** — Aharon et al. (2022). Bot-SORT: Robust Associations Multi-Pedestrian Tracking.
- **Butterworth filter** — Butterworth, S. (1930). On the Theory of Filter Amplifiers.
- **Bhattacharyya distance** — Bhattacharyya, A. (1943). On a Measure of Divergence Between Two Statistical Populations.
- **Boxing Punch Detection** — Stefański et al. (2024). Boxing Punch Detection with Single Static Camera. *Entropy*, 26(8).
- **Fighting Detection** — Xin et al. (2026). Fighting Detection Based on Individual Keypoints' Motion Trajectories and Motion Direction Entropies. *ICIG 2025*.

---

## Author

Developed as a computer vision portfolio project — demonstrating engineering skills in assembling state-of-the-art models into a functional analysis pipeline, with emphasis on signal processing, robust tracking and clean software architecture.