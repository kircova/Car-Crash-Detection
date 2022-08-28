# Accident Detection in Traffic Footage

Detects vehicle collisions in CCTV video using **YOLOv3** object detection, **centroid tracking** and three motion‑anomaly signals (acceleration, trajectory and change in angle), following the method of [Ijjina et al. (2019)](https://doi.org/10.1109/icccnt45670.2019.8944469).

<p align="center">
  <img src="docs/images/result-before.jpg" width="32%" alt="Two tracked cars approaching the intersection">
  <img src="docs/images/result-collision.jpg" width="32%" alt="The two cars colliding">
  <img src="docs/images/result-after.jpg" width="32%" alt="The cars after the collision">
</p>
<p align="center"><sub>Before, during and after a detected collision. The pair scored <b>0.67</b> (threshold 0.5).</sub></p>

---

## How it works

<p align="center">
  <img src="docs/images/workflow.jpg" width="420" alt="Flowchart: vehicle overlap, then speed/acceleration and trajectory/angle branches, combined into a final score">
</p>

1. **Split the video into frames** with OpenCV.
2. **Detect vehicles** in each frame with YOLOv3 (pre‑trained on COCO; only cars, trucks and buses are kept). IoU threshold 0.4, NMS threshold 0.6.
3. **Track them** with a centroid tracker, which gives every vehicle an ID and a centroid path across frames.
4. **Find overlaps.** Two vehicles *a* and *b* (centre $x, y$, width $\alpha$, height $\beta$) can only have collided if their boxes overlap:

   $$(2 |a_x - b_x| < a_\alpha + b_\alpha) \land (2 |a_y - b_y| < a_\beta + b_\beta)$$

5. **Score each overlapping pair** on three anomalies, each mapped to $[0, 1]$ (see below).
6. **Decide.** A weighted sum above **0.5** is reported as an accident.

### Speed and acceleration (α)

With frame interval $\tau = 1/\text{FPS}$ and centroids $c_1, c_2$ taken five frames apart:

$$S_g = \frac{c_2 - c_1}{\tau \times \text{Interval}} \qquad S_s = \left(\frac{H - h}{H} + 1\right) S_g \qquad A = \frac{S_s^2 - S_s^1}{\tau \times \text{Interval}}$$

$S_g$ is the gross speed and $S_s$ the speed scaled by the box height $h$ relative to the frame height $H$, so far‑away vehicles aren't under‑counted. **α** compares the maximum acceleration in the 15 frames after the overlap with the average acceleration in the 15 frames before it.

### Trajectory (β)

The direction of travel $\mu$ is the difference between centroids five frames apart, and the angle between two vehicles' paths is

$$\theta = \arccos\left(\frac{\mu_1 \cdot \mu_2}{|\mu_1| |\mu_2|}\right)$$

Angles inside $(-\pi/4, \pi/4)$ (vehicles moving the same way) give a low **β**. Outside that range, $|\theta|$ is scaled by $\pi/2$.

### Change in angle (γ)

The largest frame‑to‑frame change in $\theta$ for a pair is mapped to **γ**, rising quickly and saturating at 1 once the change reaches 0.8 rad.

### Final score

$$\text{score} = 0.2 \alpha + 0.35 \beta + 0.45 \gamma \qquad \text{accident if score} > 0.5$$

---

## Results

**Object detection** with YOLOv3:

<p align="center">
  <img src="docs/images/detection-1.jpg" width="48%" alt="YOLOv3 detections on a street scene">
  <img src="docs/images/detection-2.png" width="48%" alt="YOLOv3 detections of a van and cars">
</p>

**Tracking**: every vehicle keeps its ID through the collision.

<p align="center">
  <img src="docs/images/tracking-before.jpg" width="32%" alt="Tracked vehicles before the collision">
  <img src="docs/images/tracking-collision.jpg" width="32%" alt="Tracked vehicles at the moment of collision">
  <img src="docs/images/tracking-after.jpg" width="32%" alt="Tracked vehicles after the collision, one car flipped">
</p>

| Video | Pair | Score | Detected | Actual accident |
|---|---|---|---|---|
| City street | 1 & 13 | 0.875 | ✅ | ✅ |
| City street | 0 & 4 | 0.775 | ✅ | ❌ false positive |
| Intersection | 0 & 2 | 0.665 | ✅ | ✅ |
| Intersection | 3 & 5 | 0.080 | ❌ | ❌ |

The one false positive (0 & 4) comes from two vehicles hiding each other for most of the clip. Long occlusions look a lot like a crash to these features, and a better camera angle avoids them. In the intersection video, where nothing is occluded for long, there were no false positives.

---

## Running it

```bash
pip install opencv-python imutils numpy matplotlib youtube_dl torch
```

1. Download the pre‑trained YOLOv3 weights (`yolov3.weights`, from the [Darknet site](https://pjreddie.com/darknet/yolo/)) into `accident_detection/weights/`.
2. Split your video into frames in `accident_detection/frames/`:

   ```python
   import cv2
   video = cv2.VideoCapture("your_video.mp4")
   ok, image = video.read()
   count = 0
   while ok:
       cv2.imwrite(f"frames/frame{count}.jpg", image)
       ok, image = video.read()
       count += 1
   ```

3. Open `accident_detection/accident_detector.ipynb` in Jupyter, set `start` (first frame) and `fps` in the tracking cell, and run all cells. Each pair's final score is printed at the end.

Tunable parameters: frames looked at before and after an overlap (`go_back_frame_no`, `go_forward_frame_no`, default 15), the trajectory window $\pm\pi/4$, and the weights 0.2 / 0.35 / 0.45.

### Project layout

```
accident_detection/
├── accident_detector.ipynb    # the full pipeline
├── darknet.py, utils.py       # YOLOv3 (Darknet in PyTorch) and helpers
├── tracker/centroidtracker.py # centroid tracker
├── cfg/yolov3.cfg             # network config
├── coco.names                 # class names
└── weights/                   # put yolov3.weights here
```

---

## References

- Ijjina, E. P., Chand, D., Gupta, S., & Goutham, K. (2019). *Computer vision‑based accident detection in traffic surveillance.* ICCCNT. [doi:10.1109/icccnt45670.2019.8944469](https://doi.org/10.1109/icccnt45670.2019.8944469)
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You only look once: Unified, real‑time object detection.* CVPR. [doi:10.1109/cvpr.2016.91](https://doi.org/10.1109/cvpr.2016.91)
- Redmon, J. (2018). *YOLOv3: An Incremental Improvement.* [pjreddie.com/darknet/yolo](https://pjreddie.com/darknet/yolo/)
- Nascimento, J. C., Abrantes, A. J., & Marques, J. S. (1999). *An algorithm for centroid‑based tracking of moving objects.* ICASSP. [doi:10.1109/icassp.1999.757548](https://doi.org/10.1109/icassp.1999.757548)
- Rosebrock, A. (2018). [Simple object tracking with OpenCV](https://www.pyimagesearch.com/2018/07/23/simple-object-tracking-with-opencv/). PyImageSearch.
- Garima13a (2018). [YOLO Object Detection](https://github.com/Garima13a/YOLO-Object-Detection). The Darknet/PyTorch YOLOv3 code this builds on.
