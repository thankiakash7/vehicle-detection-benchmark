# Vehicle Detection Benchmark

MSc Computer Vision assignment — University of Sussex, 2026.

Benchmarks four car detectors on a real traffic video, comparing classical computer vision methods against a deep learning baseline (YOLOv4). Evaluation uses Intersection over Union (IoU ≥ 0.5) precision and recall, with per-frame and global aggregation, parameter ablation, and automated failure analysis.

## Results

| Detector | Precision | Recall | F1 | ms / frame |
|----------|-----------|--------|----|-----------|
| Threshold | 0.10 | — | 0.10 | fast |
| GMM background subtraction | — | — | 0.49 | moderate |
| **Frame Differencing** | — | — | **0.75** | fast |
| YOLOv4 | — | — | 0.66 | slow |

**Key finding:** Frame differencing outperformed YOLOv4 on this dataset (F1 0.75 vs 0.66). The video is a fixed overhead motorway camera with low scene complexity — a context where temporal change signals are strong and deep learning's object semantics add less marginal value. YOLOv4 also ran at a confidence threshold of 0.5, which suppressed some genuine detections.

![F1 comparison](Code/figures/f1_bar.png)

## Detectors

**1. Threshold** — converts each frame to grayscale and thresholds at a fixed intensity value. Treats any pixel brighter than the threshold as foreground. Simple baseline; sensitive to lighting and shadows.

**2. GMM Background Subtraction** — MATLAB's `vision.ForegroundDetector`, a Gaussian Mixture Model that learns a statistical background model over training frames and flags pixels that deviate from it. More robust to gradual lighting changes.

**3. Frame Differencing** (custom implementation) — computes the absolute pixel difference between consecutive grayscale frames, thresholds the difference map, applies morphological dilation to fill gaps, and extracts bounding boxes from connected components. Fast and effective on static-camera footage.

**4. YOLOv4** — `tiny-yolov4-coco` pre-trained model, filtered to `car` class detections above a confidence threshold. Deep learning baseline.

## Qualitative examples (frame 60)

| Threshold | GMM | Frame Diff | YOLOv4 |
|-----------|-----|-----------|--------|
| ![](Code/figures/Threshold_f060.png) | ![](Code/figures/GMM_f060.png) | ![](Code/figures/FrameDiff_f060.png) | ![](Code/figures/YOLOv4_f060.png) |

Green boxes = ground truth. Blue boxes = detections.

## Evaluation methodology

- **IoU matching:** a detection is a true positive if IoU with the nearest unmatched ground truth box ≥ 0.5
- **Aggregation:** mean per-frame precision and recall, then harmonic mean for F1
- **Global F1:** accumulated TP/FP/FN across the whole video (separate from per-frame mean)
- **Bias check:** metrics recalculated on frames containing at least one ground truth car, to test whether empty frames inflate precision
- **Failure analysis:** 5 worst-performing frames per detector isolated and saved with heuristic cause classification (missed detections, over-detection, dense traffic, poor localisation)

## Parameter ablation

Threshold detector and frame differencing were swept over key parameters to justify default choices:

![Ablation](Code/figures/ablation.png)

## Failure cases

Failure frames for each detector are in `Code/figures/failures/`. Each image shows the worst-performing frames (by F1) with annotated detections and ground truth. The failure classifier labels each frame with a probable cause: all cars missed, severe over-detection, partial recall under dense traffic, or poor IoU localisation.

## How to run

Requires MATLAB with Image Processing Toolbox and Computer Vision Toolbox. YOLOv4 requires the Deep Learning Toolbox Model for YOLO v4 Object Detection add-on (optional — the script logs NaNs and continues without it).

```matlab
cd Code
runProject
```

The script expects `traffic.mj2` and `export_ground_truth.mat` in the `Code/` folder. These are not included in the repository due to file size.

## File structure

```
Code/
├── runProject.m          — top-level benchmark script
├── detectThreshold.m     — threshold detector
├── detectFrameDiff.m     — frame differencing detector (custom)
├── aggregateMetrics.m    — precision/recall/F1 aggregation
├── getGT.m               — ground truth loader
├── saveAnnotatedFrame.m  — annotated figure writer
└── figures/              — generated output images
    └── failures/         — worst-frame failure cases
```

## Tech stack

- MATLAB R2023b+
- Image Processing Toolbox
- Computer Vision Toolbox
- Deep Learning Toolbox (for YOLOv4, optional)

---

*Part of my MSc Data Science portfolio. See more at [github.com/thankiakash7](https://github.com/thankiakash7)*
