> **Correction (2026-12-14):** The old tracking results in this file (MOTA 4.78%, IDF1 28.94%, and the recall, density and flow values)
> use a wrong pixel to metre mapping and must not be cited.
> The corrected mapping is in `src/mapping.py`. `src/tracker.py` still uses the old mapping.

# Technical Audit Report: Pedestrian Tracking Pipeline (vision-evac-cpu-tracker)

**Date of Audit:** October 29, 2026  
**Target Dataset:** Jülich 2021 Pedestrian Dynamics Archive (`4D010_w120_l200_h0.mp4`, `4D010_w120_l200_h0.txt`)  
**Execution Environment:** CPU Only (`device='cpu'`)  
**Audit Output Location:** `results/audit/`

---

## SECTION A: Exact Definition of "Tracking Consistency (%)"

### 1. Code Implementation
The columns `Tracking Consistency (%)`, `Unique Tracks`, `Avg Track Length (frames)`, and `Total Detections` in `results/model_comparison_grid.csv` are produced by `run_benchmark_grid()` in `src/tracker.py` (lines 100–149):

```python
track_lengths: Dict[int, int] = {}
total_detections = 0
total_inference_time = 0.0

t_start = time.perf_counter()
for f in frames:
    t0 = time.perf_counter()
    res = model.track(
        f,
        tracker="bytetrack.yaml",
        persist=True,
        imgsz=imgsz,
        device=DEVICE,
        conf=conf_thresh,
        classes=[0],
        verbose=False,
    )
    t_inf = time.perf_counter() - t0
    total_inference_time += t_inf

    boxes = res[0].boxes
    if boxes is not None and len(boxes) > 0:
        total_detections += len(boxes)
        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            for tid in ids:
                track_lengths[tid] = track_lengths.get(tid, 0) + 1

total_elapsed = time.perf_counter() - t_start
fps = len(frames) / total_elapsed
avg_inf_ms = (total_inference_time / len(frames)) * 1000.0
unique_tracks = len(track_lengths)
avg_track_len = (
    np.mean(list(track_lengths.values())) if track_lengths else 0.0
)

# Tracking consistency score: ratio of average track duration to evaluation window
consistency_score = (avg_track_len / len(frames)) * 100.0
```

### 2. Mathematical Definition
Let $F = \{f_1, f_2, \dots, f_T\}$ be the ordered sequence of video frames evaluated in the benchmark window, where $T = |F| = 60$ frames.

- **Total Detections:**
  $$\text{Total Detections} = \sum_{t=1}^T |B_t|$$
  where $B_t$ is the set of all bounding boxes predicted by the detector on frame $f_t$ with confidence score $s \ge \text{conf\_thresh}$ ($0.08$) and class label $c = 0$ (person).

- **Unique Tracks ($|U|$):**
  Let $I_t \subseteq B_t$ denote the subset of detections on frame $f_t$ that have been assigned an active track identifier $\text{id} \in \mathbb{N}$ by ByteTrack. The set of all unique track IDs observed over the window is:
  $$U = \bigcup_{t=1}^T \{ \text{id} \mid \text{id} \in I_t \}$$
  $$\text{Unique Tracks} = |U|$$

- **Track Length ($L_i$):**
  For each unique track ID $i \in U$, its track length is the total number of frames in $F$ in which track $i$ was actively output:
  $$L_i = \sum_{t=1}^T \mathbb{I}(i \in I_t), \quad \text{where } \mathbb{I}(\cdot) \text{ is the indicator function.}$$

- **Average Track Length ($\bar{L}$):**
  $$\bar{L} = \begin{cases} \frac{1}{|U|} \sum_{i \in U} L_i, & \text{if } |U| > 0 \\ 0.0, & \text{if } |U| = 0 \end{cases}$$
  $\bar{L}$ is computed per unique track (averaged across tracks), not per frame.

- **Tracking Consistency Score ($C$):**
  $$C = \left( \frac{\bar{L}}{T} \right) \times 100\% = \left( \frac{\frac{1}{|U|} \sum_{i \in U} L_i}{T} \right) \times 100\%$$
  - **Numerator:** $\bar{L}$, the mean duration (lifespan) of unique confirmed tracks measured in frames.
  - **Denominator:** $T$, the fixed temporal evaluation window size ($T = 60$ frames).
  - If $|U| = 0$, $C = 0.0\%$.

### 3. Exact Video & Benchmark Parameters
- **Video Clip Name:** `4D010_w120_l200_h0.mp4`
- **Full Video Path:** `Data/juelich_2021/videos/4D010_w120_l200_h0.mp4`
- **Video Resolution:** $4000 \times 3000$ pixels
- **Video Frame Rate:** $25.0$ FPS
- **Total Video Length:** $1889$ frames ($75.56$ seconds)
- **Frame Range Evaluated:** Frame index $350$ to Frame index $409$ (inclusive; exactly $60$ frames, representing $2.40$ seconds).
- **Warmup Frame:** Frame index $350$ (1 unmetered warmup pass before the timed benchmark loop).

### 4. Paper-Ready Definition
> "Tracking Consistency ($C$) quantifies the temporal persistence of tracked pedestrians over an evaluation window of $T$ frames. It is defined as $C = (\bar{L} / T) \times 100\%$, where $\bar{L} = \frac{1}{|U|} \sum_{i \in U} L_i$ is the average number of frames that unique confirmed tracks ($i \in U$) remain continuously or intermittently tracked by ByteTrack within the window. A consistency of $0\%$ indicates that no detection satisfied the tracker's activation and confirmation criteria to instantiate a track ID, whereas higher values indicate longer-lived tracklets."

### 5. Audit Check
- **NOT FOUND:** None.

---

## SECTION B: Why YOLOv8-nano @ 416 Produced 0 Tracks (61 Detections, 0 Unique Tracks)

### 1. Tracker & Detector Configuration

#### ByteTrack Configuration (`ultralytics/cfg/trackers/bytetrack.yaml`):
- `tracker_type`: `bytetrack`
- `track_high_thresh`: `0.25` (threshold for first-stage high-confidence matching)
- `track_low_thresh`: `0.10` (threshold for second-stage low-confidence recovery)
- `new_track_thresh`: `0.25` (minimum confidence required to instantiate a new track)
- `track_buffer`: `30` (frames to retain lost tracks in memory)
- `match_thresh`: `0.80` (maximum cost distance / IoU assignment threshold)
- `fuse_score`: `True`

#### Detector Configuration (`src/tracker.py`):
- `conf`: `0.08`
- `iou`: `0.70` (Ultralytics default NMS threshold)
- `classes`: `[0]` (person)
- `device`: `'cpu'`

#### Confirmation Rule (`ultralytics/trackers/byte_tracker.py`):
In ByteTrack:
1. When a new candidate track is initiated in frame $T > 1$, `track.activate(kalman, frame_id)` sets `track.is_activated = False` (only frame 1 sets `is_activated = True`).
2. Candidate tracks are held in `unconfirmed`.
3. In frame $T+1$, `_unconfirmed_association` attempts to match `unconfirmed` tracks with remaining detections using linear assignment with threshold $0.7$.
4. A track becomes confirmed (`is_activated = True`) **only after matching a detection in the subsequent frame**.
5. `_format_output()` filters: `[x.result for x in self.tracked_stracks if x.is_activated]`. Any detection not assigned to an activated track is output with no `track_id` (`boxes.id is None`).

### 2. Diagnosis Table Across Comparison Grid (Frames 350–409)
The diagnostic run was executed on the exact 60 benchmark frames ($350$ to $409$). Results are logged in `results/audit/nano_diagnosis.csv`.

| Configuration | Input Resolution | Detector Conf | Frames $\ge 1$ Det | Total Dets | Unique Tracks | Mean Dets/Frame | Max Dets/Frame | Conf Min | Conf Median | Conf Max | Dets Conf $<0.10$ | Dets $0.10 \le \text{Conf} < 0.25$ | Dets $\text{Conf} \ge 0.25$ (`new_track_thresh`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **nano-416** | $416 \times 416$ | 0.08 | 36 | 61 | **0** | 1.02 | 4 | 0.0801 | 0.1089 | **0.2177** | 19 | 42 | **0** |
| **nano-640** | $640 \times 640$ | 0.08 | 48 | 99 | **3** | 1.65 | 8 | 0.0809 | 0.1090 | 0.4639 | 39 | 52 | **8** |
| **small-416** | $416 \times 416$ | 0.08 | 54 | 100 | **3** | 1.67 | 4 | 0.0841 | 0.2260 | 0.5290 | 4 | 54 | **42** |
| **small-640** | $640 \times 640$ | 0.08 | 60 | 174 | **12** | 2.90 | 5 | 0.1003 | 0.2673 | 0.6545 | 0 | 85 | **89** |
| **nano-416 (conf=0.05)** | $416 \times 416$ | 0.05 | 55 | 153 | **0** | 2.55 | 6 | 0.0503 | 0.0687 | **0.2177** | 111 | 42 | **0** |

### 3. Bounding Box Dimensions (Original vs Resized)

| Configuration | Original Width Median (px) | Original Height Median (px) | Resized Width Median (px) | Resized Height Median (px) |
| :--- | :---: | :---: | :---: | :---: |
| **nano-416** | 169.2 | 236.8 | **17.6** | **24.6** |
| **nano-640** | 147.7 | 223.7 | **23.6** | **35.8** |
| **small-416** | 178.9 | 223.3 | **18.6** | **23.2** |
| **small-640** | 142.7 | 239.2 | **22.8** | **38.3** |
| **nano-416 (conf=0.05)** | 171.5 | 255.9 | **17.8** | **26.6** |

*Note: Resized dimensions correspond to original $4000 \times 3000$ pixels letterboxed to model input width ($s = \text{imgsz} / 4000$).*

### 4. Consecutive Detection Analysis for nano-416
An analysis of all 61 detections produced by YOLOv8-nano @ 416 revealed:
- Detections appearing in consecutive frames: **47 out of 61** ($77.0\%$).
- Detections with consecutive inter-frame $\text{IoU} \ge 0.50$: **34 out of 61** ($55.7\%$).
- Detections with consecutive inter-frame $\text{IoU} \ge 0.70$: **34 out of 61** ($55.7\%$).
- Detections with consecutive inter-frame $\text{IoU} \ge 0.80$ (`match_thresh`): **29 out of 61** ($47.5\%$).

#### Explicit Blocking Rule in Code:
In `ultralytics/trackers/byte_tracker.py`, method `_init_new_tracks()`:
```python
def _init_new_tracks(self, u_detection, detections, activated, refind=None):
    for inew in u_detection:
        track = detections[inew]
        if track.score < self.args.new_track_thresh:
            continue
        track.activate(self.kalman_filter, self.frame_id)
        activated.append(track)
```
- `self.args.new_track_thresh` is strictly $0.25$.
- The maximum detection score produced by YOLOv8-nano @ 416 across all 60 frames was **$0.2177$**.
- Because every detection score was $< 0.25$, the tracker executed `continue` on every iteration.
- `track.activate()` was called **0 times**. No track hypothesis was ever initialized, rendering subsequent inter-frame IoU matching completely inactive.

### 5. Nano-416 Run with Lowered Confidence (`conf = 0.05`)
- When detector confidence was reduced to `0.05` while keeping all other parameters identical:
  - Total detections increased from **$61$ to $153$**.
  - Confidence range: $\text{min} = 0.0503$, $\text{median} = 0.0687$, $\text{max} = 0.2177$.
  - Detections with $\text{conf} \ge 0.25$: **0 out of 153**.
  - Unique tracks produced: **0**.

### 6. Evidence-Backed Conclusion
> "YOLOv8-nano @ 416 produced zero tracks because every one of its 61 detections had a confidence score strictly below ByteTrack's track initiation threshold ($\max(\text{conf}) = 0.2177 < \text{new\_track\_thresh} = 0.25$), preventing candidate track creation in `_init_new_tracks()` despite 29 detections exhibiting consecutive inter-frame $\text{IoU} \ge 0.80$."

### 7. Audit Check
- **NOT FOUND:** None.

---

## SECTION C: Why Predictions Are Empty in the Approach Zone ($x < 0$ m)

### 1. Code Inspection for Crops, Masks, ROIs, or Coordinate Filters
- `src/tracker.py` line 192: `res = model.track(frame, ...)` passes the full uncropped frame ($4000 \times 3000$) directly to Ultralytics. No ROI, masking, or cropping is applied to the frame before or during inference.
- `src/tracker.py` lines 224–241: All bounding boxes returned by YOLOv8 with assigned track IDs are appended to `records` without spatial filtering on $x$ or $y$.
- `src/evaluation.py` lines 53–54: Filters $x \in [-0.5, 2.2]$ m for the MOT accumulator; this filter occurs *downstream* in metric computation and does not affect raw trajectory generation in `predictions_best.csv`.

### 2. Spatial Distribution of Detections in `predictions_best.csv`
Counts computed across all $990$ saved bounding boxes in `results/predictions_best.csv` (frames 300–549):

| Spatial Region | Coordinate Range (m) | Coordinate Range (px) | Detection Count | Percentage of Total |
| :--- | :---: | :---: | :---: | :---: |
| **Approach Zone** | $x < 0.0\text{ m}$ | $y_{px} > 625.0\text{ px}$ | **5** | **$0.51\%$** |
| **Corridor Zone** | $0.0 \le x \le 2.0\text{ m}$ | $81.0 \le y_{px} \le 625.0\text{ px}$ | **843** | **$85.15\%$** |
| **Beyond Exit Zone** | $x > 2.0\text{ m}$ | $y_{px} < 81.0\text{ px}$ | **142** | **$14.34\%$** |
| **Total** | $-8.355 \le x \le 2.223\text{ m}$ | $20.2 \le y_{px} \le 2897.6\text{ px}$ | **990** | **$100.00\%$** |

Distribution percentiles for longitudinal position $x$:
- Minimum: $-8.355\text{ m}$
- 25th Percentile: $+0.758\text{ m}$
- 50th Percentile (Median): $+1.428\text{ m}$
- 75th Percentile: $+1.929\text{ m}$
- Maximum: $+2.223\text{ m}$

### 3. Field of View and Homography Calibration Bounds
- **Frame Pixel Dimensions:** Width $= 4000\text{ px}$, Height $= 3000\text{ px}$ ($x_{px} \in [0, 4000]$, $y_{px} \in [0, 3000]$).
- **Coordinate Transformation:**
  $$x_m = \frac{625.0 - y_{px}}{272.0}, \quad y_m = \frac{2035.0 - x_{px}}{272.0}$$
  $$y_{px} = 625.0 - (272.0 \cdot x_m), \quad x_{px} = 2035.0 - (272.0 \cdot y_m)$$
- **Pixel Range Mapping to Approach Zone ($x < 0\text{ m}$):**
  $$x_m < 0 \iff y_{px} > 625.0\text{ px}$$
  Because the frame height extends to $y_{px} = 3000\text{ px}$, the image captures world coordinates from $x = 0.0\text{ m}$ ($y_{px} = 625$) down to $x = -8.73\text{ m}$ ($y_{px} = 3000$).
- **Ground Truth Coverage in Approach Zone:**
  Across frames 300, 400, and 500, ground-truth pedestrians in the approach zone occupy:
  - Frame 300: $x_m \in [-6.65, -0.14]\text{ m} \implies y_{px} \in [663.0, 2433.9]\text{ px}, \quad x_{px} \in [1235.7, 3019.8]\text{ px}$
  - Frame 400: $x_m \in [-6.42, -0.15]\text{ m} \implies y_{px} \in [666.3, 2372.4]\text{ px}, \quad x_{px} \in [1314.3, 3007.1]\text{ px}$
  - Frame 500: $x_m \in [-6.30, -0.20]\text{ m} \implies y_{px} \in [680.4, 2339.3]\text{ px}, \quad x_{px} \in [1401.9, 2956.1]\text{ px}$
- The approach zone is **entirely inside the camera field of view**.

### 4. Visual Inspection of Approach Zone Frames
Audit frames with ground-truth positions (magenta circles) and YOLOv8 detections (green circles) were generated and saved to:
- `results/audit/approach_zone_frames/frame_300_audit.jpg`
- `results/audit/approach_zone_frames/frame_400_audit.jpg`
- `results/audit/approach_zone_frames/frame_500_audit.jpg`

#### Quantitative Breakdown on Inspected Frames:
| Frame Index | GT Total (Scene) | GT in Approach ($x < 0$) | GT in Corridor ($0 \le x \le 2$) | Preds in `predictions_best.csv` (Approach) | Preds in `predictions_best.csv` (Corridor) | Raw YOLOv8s at $\text{conf}=0.01$ (Approach) | Raw YOLOv8s at $\text{conf}=0.01$ (Corridor) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **300** | 116 | **110** | 6 | **0** | 5 | 30 | 63 |
| **400** | 107 | **102** | 5 | **0** | 4 | 22 | 50 |
| **500** | 99 | **94** | 5 | **0** | 5 | 8 | 45 |

#### Confidence Analysis of Raw Detections in Approach vs Corridor:
- **Frame 400 Approach Zone ($y > 625$):** 22 raw candidate boxes detected at $\text{conf} \ge 0.01$; $\text{conf}_{\min} = 0.010$, $\text{conf}_{\text{median}} = 0.018$, $\text{conf}_{\max} = \mathbf{0.068}$. Detections with $\text{conf} \ge 0.08$: **0**.
- **Frame 500 Approach Zone ($y > 625$):** 8 raw candidate boxes detected at $\text{conf} \ge 0.01$; $\text{conf}_{\min} = 0.010$, $\text{conf}_{\text{median}} = 0.025$, $\text{conf}_{\max} = \mathbf{0.076}$. Detections with $\text{conf} \ge 0.08$: **0**.
- **Frame 400 Corridor Zone ($81 \le y \le 625$):** 50 raw boxes; $\text{conf}_{\text{median}} = 0.036$, $\text{conf}_{\max} = \mathbf{0.309}$. Detections with $\text{conf} \ge 0.08$: **10**, with $\text{conf} \ge 0.25$: **1**.

### 5. Measured Cause
> "Pedestrians in the approach zone are fully visible within the camera field of view ($x_{px} \in [1235, 3020]$, $y_{px} \in [663, 2434]$) but remain undetected because pre-trained COCO YOLOv8 assigns confidence scores below the detector threshold ($\text{conf} < 0.08$) to dense, overhead top-down views of pedestrians wearing ArUco marker hats, whereas isolated pedestrians inside the corridor reach confidences up to $0.508$."

### 6. Audit Check
- **NOT FOUND:** None.

---

## SECTION D: Consistency of the Numbers

### 1. Side-by-Side Evaluation: YOLOv8-small @ 416 vs YOLOv8-small @ 640
Both models evaluated against the identical ground-truth trajectory file (`4D010_w120_l200_h0.txt`) on the identical 250 evaluation frames ($300$ to $549$, representing $10.0$ seconds at $25.0$ FPS).

| Metric | YOLOv8-small @ 416 | YOLOv8-small @ 640 (EXP-01 in `experiment_logs.csv`) |
| :--- | :---: | :---: |
| **Model Architecture** | YOLOv8-small | YOLOv8-small |
| **Input Resolution** | $416 \times 416$ | $640 \times 640$ |
| **Execution Device** | CPU | CPU |
| **CPU FPS (Throughput)** | **10.72** | **5.77** |
| **Inference Latency (ms/frame)** | **93.2** | **173.3** |
| **Evaluation Frame Range** | Frames 300–549 (250 frames) | Frames 300–549 (250 frames) |
| **Total Predicted Bounding Boxes** | **503** | **990** |
| **Unique Track IDs** | **20** | **43** |
| **MOTA (%)** | **-6.63%** | **4.78%** |
| **MOTP (m)** | **0.449 m** | **0.513 m** |
| **IDF1 (%)** | **5.26%** | **28.94%** |
| **ID Switches** | **32** | **10** |
| **False Positives** | **268** | **417** |
| **Misses** | **2611** | **2342** |
| **Ground Truth Corridor Density ($\rho_{GT}$, peds/m$^2$)** | **2.07** | **2.05** |
| **Predicted Corridor Density ($\rho_{pred}$, peds/m$^2$)** | **0.16** | **0.62** |
| **Density MAE (peds/m$^2$)** | **1.92** | **1.43** |
| **Ground Truth Exit Flow Rate ($J_{GT}$, peds/s)** | **2.10** | **2.10** |
| **Predicted Exit Flow Rate ($J_{pred}$, peds/s)** | **4.20** | **1.30** |
| **Flow Rate MAE (peds/s)** | **4.50** | **0.80** |

*Small-416 predictions saved to [results/audit/small_416_predictions.csv](file:///c:/vision-evac-cpu-tracker/results/audit/small_416_predictions.csv); comparison logged to [results/audit/small_416_vs_640_comparison.csv](file:///c:/vision-evac-cpu-tracker/results/audit/small_416_vs_640_comparison.csv).*

### 2. Origin of Artifacts
- **`results/predictions_best.csv`:**
  - Configuration: YOLOv8-small (`yolov8s.pt`), input size $640 \times 640$, ByteTrack (`bytetrack.yaml`), `conf=0.08`, `device='cpu'`.
  - Frame Range: Frame $300$ to Frame $549$ (inclusive; exactly $250$ frames).
  - Yields $990$ rows and $43$ unique track IDs.
- **`results/plots/density_heatmap.png`:**
  - Generated by `plot_density_heatmap()` in `src/visualizations.py` from `predictions_best.csv` and `4D010_w120_l200_h0.txt` over frames $300$–$549$.
- **`results/plots/flow_rate_comparison.png`:**
  - Generated by `plot_flow_rate_comparison()` in `src/visualizations.py` from flow series across frames $300$–$549$ crossing line $x = 1.0\text{ m}$.
- **`results/plots/trajectory_comparison.png`:**
  - Generated by `plot_trajectory_comparison()` in `src/visualizations.py` from trajectories in `predictions_best.csv` and `4D010_w120_l200_h0.txt` over frames $300$–$549$.

### 3. Hardware, Software, Ground Truth, and FPS Measurement Scope

#### Ground-Truth Pedestrian Count:
- **Full Trajectory File (`4D010_w120_l200_h0.txt`):** $136$ unique pedestrians, $123,937$ total observations ($1820$ frames).
- **Scene-Wide Count in Frames 300–549:** $116$ unique pedestrians, $26,270$ point observations.
- **MOT Evaluation Zone ($-0.5 \le x \le 2.2\text{ m}$, Frames 300–549):**
  - Unique pedestrians: **$32$**
  - Ground-truth point-observations: **$2,908$**

#### System & Platform Specifications:
- **CPU Model:** `Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz`
- **Physical Cores:** $4$
- **Logical Processors:** $8$
- **System Memory (RAM):** $7.86\text{ GB}$ ($8,437,399,552\text{ bytes}$)
- **Operating System:** Windows 10 Home / Pro ($10.0.19045$, 64-bit AMD64)
- **Python Version:** `3.12.10` (`tags/v3.12.10:0cc8128`, 64-bit)
- **Ultralytics Version:** `8.4.191`
- **PyTorch Version:** `2.15.0+cpu`

#### Measurement Scope of CPU FPS:
- **Included:**
  1. Ultralytics preprocessing (letterbox resizing, pixel normalization, tensor conversion).
  2. PyTorch neural network forward pass on CPU.
  3. Non-Maximum Suppression (NMS).
  4. ByteTrack association (`BYTETracker.update` Kalman filter prediction, distance matrix computation, linear assignment matching).
  5. Python track ID extraction (`boxes.id.int().cpu().tolist()`).
- **Excluded:**
  1. Disk file reading / OpenCV video stream decoding (`cap.read()` executed beforehand; frames held in RAM).
  2. Video encoding and disk writing (`imageio.mimwrite` / `cv2.VideoWriter`).
  3. CSV logging and plot generation.

### 4. Audit Check
- **NOT FOUND:** None.

