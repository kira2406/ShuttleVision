# ShuttleVision: AI-Powered Badminton Analytics

ShuttleVision detects players in badminton match footage, maps their positions onto a top-down view of the court, and generates a player movement heatmap video. It is built to help athletes and coaches see court coverage, positioning, and gameplay tendencies from real match video.

Course project for **CSE 573: Computer Vision and Image Processing**, University at Buffalo. Author: **Kushwanth Parameshwaraiah** (kushwant@buffalo.edu).

## Demo

![ShuttleVision demo: original footage alongside the generated heatmap](Code/output/sample_clip/demo.gif)

*The demo GIF is not in the repo yet. Place the GIF of the final output at `Code/output/sample_clip/demo.gif` and it will render here.*

## What it does

Given a badminton match video, ShuttleVision produces a side-by-side video: the original footage next to a top-down court view with a live heatmap of each player's movement.

- **Input:** badminton match video (frames resized to 640x640)
- **Output:** `heatmap.mp4`, original footage alongside the generated heatmap (1024x768, 30 fps)
- **Intermediate outputs:** player bounding boxes, player positions projected onto a 2D top-view court, and court keypoints detected from the first frame

## How it works

The pipeline has four stages.

### 1. Court keypoint detection (classical computer vision)

The court is found from the first frame of the video:

1. Grayscale conversion
2. Binary thresholding at intensity 180, isolating the white court lines
3. Canny edge detection, with lower and upper thresholds computed dynamically from the median pixel value
4. Hough line transform to detect straight court lines
5. Lines split into horizontal and vertical by slope, then filtered by length and region (bottom half of the frame)
6. Intersections of the surviving lines give candidate keypoints
7. K-means clustering groups duplicate intersections into exactly 15 distinct keypoints on the nearer half of the court
8. Keypoints are sorted top to bottom by Y, then left to right by X within each row, so they line up consistently for the homography

Only the nearer half of the court is used. Perspective distortion leaves the far side with fewer visible or fragmented lines, so detecting all 30 keypoints proved unreliable.

| Grayscale | Canny edges | Hough lines | Vertical lines |
|---|---|---|---|
| ![Grayscale](Code/output/sample_clip/court_detection/step_1_grayscale_image.jpg) | ![Canny edges](Code/output/sample_clip/court_detection/step_2_canny_edges.jpg) | ![Hough lines](Code/output/sample_clip/court_detection/step_3_hough_lines.jpg) | ![Vertical lines](Code/output/sample_clip/court_detection/step_4_vertical_lines.jpg) |
| Horizontal lines | Court lines | Intersections | Final keypoints |
| ![Horizontal lines](Code/output/sample_clip/court_detection/step_5_horizontal_lines.jpg) | ![Court lines](Code/output/sample_clip/court_detection/step_6_court_lines.jpg) | ![Intersection points](Code/output/sample_clip/court_detection/step_7_intersection_points.jpg) | ![Court keypoints](Code/output/sample_clip/court_detection/step_8_court_keypoints.jpg) |

A CNN was tried first for court keypoint detection, but it gave faulty detections under varying lighting and partial occlusions. The classical pipeline above proved more robust and consistent for structured court lines.

### 2. Homography estimation

A homography matrix maps the perspective of the input frame onto a standardized top-down view of the court. The 15 detected keypoints are matched against manually marked reference points on the top-view court image, and the resulting transform projects every detected player position onto the 2D court.

### 3. Player detection (Faster R-CNN)

A Faster R-CNN model (torchvision architecture) was trained from scratch, without pretrained weights, on a badminton player detection dataset with COCO-format bounding box annotations. Two classes are detected: the player in the top half of the court and the player in the bottom half. Augmentation with random flips and brightness adjustments was used to improve generalization.

For each detection above a 0.5 confidence threshold, the bottom-center point of the bounding box, `((x1 + x2) / 2, y2)`, is taken as the player's foot position and projected onto the top-view court through the homography matrix.

![Training and validation loss](Code/plots/player_detection/train_loss_plots.png)

### 4. Heatmap generation

Projected player positions are accumulated frame by frame in a pandas DataFrame. A kernel density estimate (KDE) plot is drawn at each frame over the top-view court, producing a live heatmap of movement intensity. Player 1 is shown in blue (mako colormap) and Player 2 in red (rocket colormap).

![KDE heatmap on the top-view court](Code/output/sample_clip/intermediate/kde_on_court.png)

## Results

Evaluated on the test set, the trained Faster R-CNN detector achieved:

| Metric | Score |
|---|---|
| Average Precision @ IoU 0.50 | **0.993** |
| Average Precision @ IoU 0.75 | **0.798** |

Heatmaps were qualitatively validated by comparing the plotted positions against the actual player motion in the original footage; on manual inspection, the KDE points tracked the players' movements accurately.

Training and evaluation ran on an NVIDIA A100-PCIE-40GB GPU with CUDA support, using PyTorch. Processing takes around 6 minutes for a 20-second clip, so the current system is an offline analysis tool rather than a real-time one.

## Project structure

```
ShuttleVision/
├── README.md
├── .gitignore
└── Code/
    ├── generate_heatmap.py          # Main pipeline: court detection, player detection, heatmap video
    ├── run.sh                       # Runs generate_heatmap.py
    ├── requirements.txt.txt         # Python dependencies
    ├── train_player_detection.ipynb # Training notebook for the Faster R-CNN player detector
    ├── image_augmentation.ipynb     # Augmentation notebook for the training dataset
    ├── readme.txt                   # Original short readme
    ├── utils/
    │   └── CourtDetector/
    │       └── court_detector.py    # Court keypoint detector (grayscale, Canny, Hough, k-means)
    ├── plots/
    │   └── player_detection/
    │       └── train_loss_plots.png
    └── output/
        └── sample_clip/
            ├── court_detection/     # Step-by-step court detection images for the sample clip
            ├── intermediate/        # Intermediate heatmap frames
            │   └── kde_on_court.png
            └── demo.gif             # Demo GIF of the final output (add this file)
```

## Installation

```bash
git clone https://github.com/kira2406/ShuttleVision.git
cd ShuttleVision/Code
pip install -r requirements.txt.txt
```

Dependencies: torch, torchvision, opencv-python, numpy, pillow, matplotlib, seaborn, tqdm, pandas, albumentations, pycocotools, scikit-image. A CUDA GPU is recommended; the pipeline falls back to CPU when CUDA is unavailable.

Note: the requirements file is named `requirements.txt.txt` in this repo. Renaming it to `requirements.txt` is a small cleanup worth doing.

## Usage

1. Place a badminton match video (`.mp4`) in the `input/` folder, or use the existing `sample_clip.mp4`.
2. Run the pipeline:
   ```bash
   cd Code
   sh run.sh
   ```
3. Outputs are written to `output/<video_name>/`:
   - `court_detection/` — the eight step-by-step court detection images
   - `intermediate/` — intermediate heatmap frames
   - `heatmap.mp4` — the final side-by-side video (original footage + heatmap)

## Files you need to provide

The following are intentionally not in the repo and are required to run the pipeline:

- **Model weights** — a trained Faster R-CNN `.pth` file, expected at `model_weights/player_detection/best_weights/`. Weights are excluded by `.gitignore` (`*.pth`). Train with `train_player_detection.ipynb` or obtain the weights separately; do not commit large weight files to git.
- **Top-view court image** — expected at `datasets/badminton_court.png`, used as the reference for the homography and as the heatmap background.
- **Model module** — `generate_heatmap.py` imports `get_model` from a `models` package, which is not in the repo (also gitignored). It must be present for the script to run.
- **Input video** — place your `.mp4` in the `input/` folder.

## Dataset

Player detection training used a publicly available badminton player detection dataset from Roboflow (images pre-processed to 640x640, COCO-format annotations): https://universe.roboflow.com/khangnguyen/badminton-player-object-detection

## Limitations and future work

- **Highlights and close-ups:** the system assumes a full-court view. Highlight reels and close-up shots lack court context and produce incorrect detections. A shot-type filter is needed to skip heatmap generation during those segments.
- **Airborne players:** when a player jumps to hit a shot, the bottom-center of the bounding box projects outside the court boundaries. Distinguishing grounded from airborne states, for example by tracking velocity and vertical motion, or with an action recognition model, would filter out these false projections.
- **Occlusions:** court lines or players hidden behind other players or objects can break keypoint detection or tracking. Pose estimation or tracking that accounts for overlap would help.
- **Speed:** around 6 minutes to process a 20-second clip. A lighter model or optimized inference would be needed for near real-time use, with a possible trade-off in detection accuracy.

## References

- Tennis court detection: https://github.com/mmmmmm44/tennis_court_detection
- Hough transform reference: https://homepages.inf.ed.ac.uk/rbf/HIPR2/hough.htm
- Improving tennis court line detection with machine learning: https://www.ml6.eu/blogpost/improving-tennis-court-line-detection-with-machine-learning
- Court detection: https://github.com/basemprince/court_detection
- Qualitative badminton player analysis: https://github.com/ChaosAdmStudent/qualitative-badminton-player-analysis
- Tennis tracking: https://github.com/ArtLabss/tennis-tracking/tree/main
- Seaborn: https://seaborn.pydata.org/
- PyTorch docs: https://pytorch.org/docs/stable/index.html

## Author

Kushwanth Parameshwaraiah — Master's in Computer Science, University at Buffalo. Contact: kushwant@buffalo.edu
