# Combat Sport Analyzer

A professional video analysis tool for combat sports, leveraging pose detection with YOLO and real-time tracking. This project automatically detects fighters in a video, tracks their movements, and generates a comprehensive activity analysis.

## Features

- **Automatic Fighter Detection**: Identifies and localizes up to two fighters in the video.
- **Pose Estimation**: Extracts 17 keypoints for each fighter.
- **Intelligent Tracking**: Tracks each fighter throughout the video, handling role switches.
- **Activity Analysis**: Measures movement velocity (full body, upper body, and lower body).
- **Camera Cut Detection**: Automatically resets tracking after a video cut.
- **Butterworth Filtering**: Smooths keypoint data to eliminate detection noise.
- **Real-Time Visualization**: Overlays skeletons, movement trails, and statistics on the video.
- **Dashboard Generation**: Provides a comprehensive summary of the analysis.

## Project Structure

```
combat-sport-analyser/
├── models/                      # Pre-trained YOLO models
│   ├── yolo26s-pose.pt         # YOLO Small (recommended for speed)
│   └── yolo26m-pose.pt         # YOLO Medium (more accurate)
├── pipeline/                    # Video processing logic
│   ├── analyzer.py             # Activity and statistics computation
│   ├── fighter_assigner.py     # Fighter assignment and tracking
│   └── __init__.py
├── visualization/              # Visualization generation
│   ├── overlay.py              # Draws overlays on frames
│   ├── dashboard.py            # Generates the final dashboard
│   └── __pycache__/
├── scripts/                     # Executable scripts
│   ├── demo.py                 # Main processing script
│   └── tests/                  # Test suite
├── notebooks/                   # Exploration notebooks
│   └── 01_exploration.ipynb
├── videos/                      # Input video folder
├── utils/                       # Utilities (to be implemented)
├── assets/                      # GIFs and dashboard images
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### Prerequisites
- Python 3.8+
- FFmpeg (for video encoding)

### Steps

1. **Clone the repository**
```bash
git clone <repo-url>
cd combat-sport-analyser
```

2. **Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download YOLO models** (if necessary)
```bash
# Place the models in the models/ directory
# yolo26s-pose.pt (recommended)
# yolo26m-pose.pt (more accurate)
```

## Usage

### Main Script

```bash
python scripts/demo.py --input <video_path> --output <output_path> [OPTIONS]
```

### Arguments

| Argument      | Type   | Default               | Description                          |
|---------------|--------|-----------------------|--------------------------------------|
| `--input`     | str    | `videos/combat.mp4`   | Path to the input video              |
| `--output`    | str    | `output.mp4`         | Path to the output video             |
| `--dashboard` | str    | `dashboard.png`      | Path to the dashboard file           |
| `--live`      | flag   | False                | Display results in real-time         |
| `--save`      | flag   | False                | Save the output video                |
| `--skeleton`  | flag   | False                | Start in skeleton mode (black background) |

### Examples

```bash
# Process a video and save the result
python scripts/demo.py --input combat.mp4 --output result.mp4 --save

# Real-time visualization
python scripts/demo.py --input combat.mp4 --live

# Skeleton mode
python scripts/demo.py --input combat.mp4 --output skeleton.mp4 --save --skeleton
```

## Examples of Results

### Videos

- **Example 1**:
![Example 1](assets/exemple1.gif "loop")

- **Example 2**:
![Example 2](assets/exemple2.gif "loop")

### Dashboard

The generated dashboard provides a visual summary of the analysis:

![Dashboard](assets/dashboard.png)

## Key Components

### `pipeline/analyzer.py` - FightAnalyzer

Responsible for calculating statistics and activity analysis.

**Features:**
- Tracks fighter positions
- Computes overall and segmented activity (upper/lower body)
- Applies Butterworth filtering for smoothing
- Manages movement trails (last 45 frames)

**Initialization:**
```python
analyzer = FightAnalyzer(fps=30)
```

### `pipeline/fighter_assigner.py` - FighterAssigner

Handles the assignment of detected fighters to persistent slots.

**Features:**
- Position and color-based assignment
- Automatic camera cut detection
- Role-switch handling between fighters
- Color profiles for better persistence

### `visualization/overlay.py` - Visualization

Draws information on the video:
- Fighter skeletons
- Keypoints
- Movement trails
- Statistics bars at the top and bottom of the screen

### `visualization/dashboard.py` - Dashboard

Generates a summary image with global statistics of the analysis.

## Output Data

Each processed frame contains:

```python
{
    "fighter_a": {
        "bbox": [x1, y1, x2, y2],           # Bounding box
        "keypoints": [[x, y], ...],         # 17 keypoints (COCO)
        "keypoints_conf": [conf, ...],      # Confidence for each keypoint
    },
    "fighter_b": { ... }
}
```

**Keypoint Format (17 points - COCO):**
```
0: Nose          9: Right Wrist     
1: Left Eye      10: Right Hip
2: Right Eye     11: Left Ankle
3: Left Ear      12: Right Ankle
4: Right Ear     13: Neck
5: Left Shoulder 14: Left Arm
6: Right Shoulder 15: Right Arm
7: Left Elbow    16: Left Leg
8: Right Elbow   17: Right Leg
```

## Testing

```bash
cd scripts/tests
python -m pytest test_*.py -v
```

Available test files:
- `test_tracking.py`: Validates tracking
- `test_velocity.py`: Validates velocity computation
- `test_kp_points.py`: Validates keypoints
- `test_colors.py`: Tests color profiles
- `test_crops.py`: Tests image cropping
- `test_distances.py`: Tests distance computation
- `test_cuts.py`: Tests camera cut detection

## Customization

### Fighter Colors

Modify in `visualization/overlay.py`:
```python
COLORS = {
    "fighter_a": (0, 120, 255),    # Blue
    "fighter_b": (255, 50, 50),    # Red
}
```

### Smoothing Parameters

Modify in `pipeline/analyzer.py`:
```python
self._filter_cutoff = 4.0  # Hz - cutoff frequency
self._kp_buffer_size = 15   # Keypoint buffer size
```

### Tracking Parameters

Modify in `pipeline/fighter_assigner.py`:
```python
position_weight = 0.4   # Position weight
color_weight = 0.6      # Color weight
```

## Dependencies

- **ultralytics**: YOLO for detection and tracking
- **opencv-python**: Image and video processing
- **numpy**: Numerical operations
- **scipy**: Filtering and signal processing
- **scikit-learn**: K-Means for color clustering
- **tqdm**: Progress bars

## Performance

- **Model**: YOLO S-Pose (recommended) or M-Pose
- **Speed**: ~10-15 FPS on GPU (RTX 3060)
- **Resolution**: 1280x720 (adjustable)
- **Tracker**: BotsortP for multi-object tracking

## Troubleshooting

### The output video is empty
- Ensure FFmpeg is installed
- Check write permissions

### Fighters are not detected
- Verify video quality (minimum resolution: 640x480)
- Adjust confidence threshold in `demo.py`: `conf=0.5`

### Tracking switches between fighters
- Increase `position_weight` in `FighterAssigner`
- Decrease `color_weight`

## Metrics

- **Normalized Position**: Coordinates of the hip center (0-1)
- **Overall Activity**: Magnitude of all keypoint movements
- **Upper Body Activity**: Movements of shoulders, arms, head
- **Lower Body Activity**: Movements of hips, legs, ankles
- **Trail**: Position history (last 45 frames)

## Author

Djalil Khelladi

## Support

For questions or issues, open an issue on the repository.

---

**Last updated**: March 2026