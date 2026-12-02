# GPS-Denied UAV Visual Geo-Localization (Coarse-to-Fine)

Two-stage cross-view visual geo-localization pipeline that estimates the geographic coordinates `(lat, lon)` of an unmanned aerial vehicle (UAV) frame against a geo-referenced satellite map **without GPS**, combining a fine-tuned multi-task **DINOv2 ViT-B/14** global retriever with rotation-aware **SuperPoint + LightGlue** keypoint matching and **USAC_MAGSAC** homography estimation.

Evaluated on the held-out **UAV-VisLoc** test sequence (Scene `06`, `344` aerial frames), the system narrows down full-map search to Top-5 candidate regions at **59.01% recall** and achieves **1.41–2.93 m** localization accuracy on structured terrain.

**Pre-Trained Checkpoints:** [GitHub Release v1.0.0 (`uav_multitask_best.pth`)](https://github.com/Rich182182/UAV-Visual-GeoLocalization/releases/tag/v1.0.0)

**Live Interactive Demo:** [Hugging Face Spaces - `Rich182/UAV_Visual_Geo-Localization`](https://huggingface.co/spaces/Rich182/UAV_Visual_Geo-Localization) 

---

## Qualitative Localization Results

> **Panel Layout:** **Left** = Query UAV Frame (aligned to best tested yaw) | **Center** = Retrieved Top-5 Satellite Tile with **Green** LightGlue Inlier Correspondences | **Right** = Ground Truth Satellite Tile

### 1. Structured Terrain — Road & Building Intersections (`06_0301.JPG`)
**1.41 m Error** | **559 LightGlue Matches** | `0°` Yaw | Top-5 Hit

![Structured Terrain Localization](assets/best_match.png)

*Dense structural keypoints along roads, intersections, and building footprints lock the projective homography to within **1.41 meters** of ground truth.*

### 2. Failure Mode — Perceptual Aliasing Across Similar Settlements (`06_0310.JPG`)
**4475.28 m Error** | **49 Spurious Matches** | `0°` Yaw | Outside Top-5

![Perceptual Aliasing Failure Mode](assets/failure_case.png)

*When global retrieval misses the true region (`Not in Top-5`) and surfaces a visually similar rural settlement `4.48 km` away, `SuperPoint + LightGlue` aligns `49` structural keypoints onto analogous road and building geometry, producing a false coordinate lock.*

---

## Executive Summary & Key Engineering Findings

- **Coarse-to-Fine Localization Performance:** Across all `344` test frames in Scene `06`, global embedding retrieval achieves **24.71% Top-1** and **59.01% Top-5** accuracy, with a **364.67 m Median Haversine Error** (`725.61 m` Mean MHE, `1329.33 m` P90). Whenever the true tile is retrieved in Top-5 over structured terrain, local geometric refinement reduces positioning error to **1.41–2.93 m**.- **Multi-Task Orientation Supervision (`+15%` Gain):** Jointly supervising `DINOv2 ViT-B/14` to output a 256-d L2-normalized embedding (`TripletMarginLoss`) alongside continuous cyclic camera yaw $(\sin\kappa, \cos\kappa)$ (`MSELoss`) forced the backbone to learn rotation-aware spatial representations—outperforming a single-head embedding baseline by **~15%**, while avoiding the compounding errors observed when training two separate retrieval and rotation models.
- **UAV-Centered Positive Cropping & Spatial Semi-Hard Mining:** Cropping `2048×2048` positive satellite tiles centered directly on each frame's ground-truth GPS coordinates (rather than snapping to a static grid) kept key landmarks centered during training. Pairing each positive with a radially displaced negative (`2048–6144 px` offset within the same map) outperformed in-batch `InfoNCE` loss under a `batch_size=32` GPU VRAM constraint, while stitching Scene `09` from four sub-maps recovered **700+ additional training triplets**.
- **8-Direction `SuperPoint + LightGlue` vs. `LoFTR` (`+20–25%` Gain):** Dense `LoFTR` lacked rotational invariance and was computationally restricted to 4 cardinal checks (`90°` step). Replacing it with `SuperPoint + LightGlue` enabled fast **8-orientation matching (`45°` step)** across all Top-5 candidates, boosting localization accuracy by **20–25%**.
- **Sliding-Window Overlap Trade-off (`stride=512`):** Slicing `satellite06.tif` into `2048×2048` candidate tiles with `stride=512` increased Top-1/Top-5 retrieval recall by **+10–15%** by preventing true coordinates from being clipped at tile borders. Further reducing stride yielded negligible Top-1 gains (`+1–3%`) while degrading Top-5 recall (`-5–20%`) due to near-duplicate tiles saturating the top candidates.

---

## Tech Stack & Pipeline Architecture

- **Deep Learning & Metric Learning:** PyTorch, `DINOv2 ViT-B/14` (`torch.hub`), Mixed Precision (`torch.amp`), `AdamW` + `CosineAnnealingLR`
- **Local Feature Matching & Geometry:** `SuperPoint` (`4096` keypoints), `LightGlue`, OpenCV (`cv2.findHomography` with `USAC_MAGSAC`, affine rotation warping)
- **Geospatial & Data Processing:** NumPy, Pandas, Pillow (`PIL`), Haversine geodesic distance evaluation, `gdown` automated dataset distribution

```mermaid
flowchart LR
    A[UAV Query Frame] --> B[Fine-Tuned DINOv2 ViT-B/14<br/>Multi-Task Backbone]
    B --> C[256-d L2 Embedding]
    B --> D[Cyclic Yaw Head<br/>sin κ, cos κ]
    E[Satellite Map<br/>2048×2048, stride=512] --> F[Offline Satellite<br/>Embedding Index]
    C --> G[Cosine Similarity<br/>Top-5 Candidate Tiles]
    F --> G
    G --> H[SuperPoint + LightGlue<br/>8 Rotations × 45° Step]
    A --> H
    H --> I[Best Tile, Angle &<br/>USAC_MAGSAC Homography]
    I --> J[Center Projection →<br/>Global Pixel → GPS Lat/Lon]
```

---

## Quantitative Benchmarks & Error Analysis

All experiments were trained on `UAV-VisLoc` scenes `01–11` (excluding `06`, with Scene `09` stitched into a single composite map) and evaluated on all **344 frames** of held-out Scene `06`.

### 1. Overall Sequence Metrics (Scene `06`, 344 Frames)

| Metric | Value | Operational Interpretation |
| :--- | :---: | :--- |
| **Top-1 Retrieval Accuracy** | **24.71%** | Exact ground-truth coordinate falls inside the #1 ranked satellite tile |
| **Top-5 Retrieval Accuracy** | **59.01%** | True region is captured within the Top-5 candidates passed to Stage 2 |
| **Median Haversine Error (MHE)** | **364.67 m** | Median geodesic error across the full test sequence |
| **Mean Haversine Error (MHE)** | **725.61 m** | Skewed by a single degenerate homography outlier (`69.47 km`) on featureless canopy |
| **P90 Haversine Error** | **1329.33 m** | 90th percentile error bound across all 344 test queries |
| **Structured-Terrain Precision** | **1.41–2.93 m** | Sub-3-meter accuracy when `50–559` LightGlue inliers are established |

### 2. Frame-Level Breakdown (Best vs. Failure Regimes)

| Regime | Frame | Ground Truth `(Lat, Lon)` | Predicted `(Lat, Lon)` | LightGlue Matches | Error (m) | Diagnostic Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Best #1** | `06_0301.JPG` | `32.367881, 109.642968` | `32.367870, 109.642975` | `559` | **1.41 m** | Dense road & building network (`0°` yaw; recovered from Top-5) |
| **Best #2** | `06_0048.JPG` | `32.369692, 109.638820` | `32.369708, 109.638821` | `87` | **1.78 m** | Top-1 retrieval hit with clean structural alignment (`0°` yaw) |
| **Best #3** | `06_0332.JPG` | `32.358296, 109.644458` | `32.358315, 109.644449` | `50` | **2.30 m** | `180°` UAV rotation; recovered from Top-5 retrieval |
| **Best #4** | `06_0029.JPG` | `32.359820, 109.642189` | `32.359845, 109.642183` | `193` | **2.85 m** | Top-1 hit on rural road & field geometry (`0°` yaw) |
| **Best #5** | `06_0060.JPG` | `32.364787, 109.638740` | `32.364770, 109.638764` | `132` | **2.93 m** | `180°` UAV rotation; Top-1 retrieval hit along road corridor |
| **Worst #5** | `06_0099.JPG` | `32.350750, 109.655837` | `32.362134, 109.637592` | `30` | **2130.56 m** | Missed by Top-5 retrieval; false match on similar terrain |
| **Worst #4** | `06_0017.JPG` | `32.353580, 109.644298` | `32.373875, 109.649463` | `30` | **2308.21 m** | Homogeneous forest/water shoreline outside Top-5 |
| **Worst #3** | `06_0100.JPG` | `32.351277, 109.655699` | `32.368791, 109.640662` | `42` | **2405.76 m** | Repetitive vegetation texture mismatch (`42` false matches) |
| **Worst #2** | `06_0310.JPG` | `32.369732, 109.640562` | `32.407030, 109.658470` | `49` | **4475.28 m** | False global candidate with ambiguous settlement layout |
| **Worst #1** | `06_0097.JPG` | `32.339193, 109.661406` | `31.958042, 109.076694` | `30` | **69472.93 m** | Missed by Top-5 + degenerate homography extrapolation |

---

## Ablation Studies & Design Iterations

1. **Multi-Task vs. Single-Head vs. Dual-Model Design:**
   - Freezing early `DINOv2 ViT-B/14` layers and fine-tuning only `blocks[-2:]` + `norm` (`lr=1e-5` backbone, `lr=1e-4` heads) preserved general visual representations while adapting to nadir-to-oblique aerial views.
   - Training with only the 256-d embedding head degraded overall localization metrics by **~15%** compared to the multi-task model.
   - Splitting retrieval and yaw estimation into two separate networks performed worst: the standalone rotation regressor failed to generalize across unseen terrain, and noisy yaw estimates degraded downstream matching.
2. **UAV-Centered Positive Cropping & Spatial Semi-Hard Triplets vs. InfoNCE:**
   - Cropping positive training tiles centered directly on each UAV frame's GPS coordinates (rather than matching against pre-sliced grid tiles) kept salient landmarks centered during representation learning.
   - Pairing each positive with a hard negative displaced by `2048–6144 px` on the same map outperformed `InfoNCE` loss, which suffered from insufficient negative diversity at the hardware-constrained `batch_size=32`.
3. **8-Angle `SuperPoint + LightGlue` vs. `LoFTR` & Hybrid Fallback:**
   - Initial experiments with dense `LoFTR` (4 rotations at `90°` steps) underperformed under arbitrary drone headings due to weak rotational invariance and slow inference.
   - A hybrid fallback pipeline (invoking `LoFTR` when `LightGlue` returned low match counts) slightly degraded accuracy due to false-positive dense matches on vegetation.
   - Pure `SuperPoint` (`4096` keypoints) + `LightGlue` across **8 orientations (`45°` step)** delivered a **+20–25%** accuracy boost over `LoFTR` while keeping runtime practical (~20–40 min for full sequence evaluation).

---

## Honest Limitations & Failure Modes

- **Global Retrieval Bottleneck on Textureless Terrain:** Stage 2 geometric refinement only evaluates the Top-5 tiles returned by Stage 1. When a UAV flies over large, homogeneous forest canopies or open water (`~33.7%` of Scene `06`), global embeddings lack distinctive landmarks, resulting in multi-kilometer errors (`1.8–2.8 km`) that heavily skew mean and P90 metrics.
- **Ambiguous Keypoint Matches in Repetitive Canopy:** Even when the true tile enters Top-5 (e.g., `06_0005.JPG`), repetitive tree-crown textures can yield `40–65` false keypoint correspondences on an adjacent forest tile, outscoring the true tile.
- **Compute vs. Search Budget Trade-off:** Expanding Stage 2 search from Top-5 to Top-10 candidates or increasing angular resolution from 8 (`45°`) to 12+ (`30°`) directions improves recall on edge cases, but scales local matching latency linearly. Future improvements include larger-batch `InfoNCE` training on multi-GPU setups and direct sub-tile offset regression.

---

## Repository Structure

```text
UAV-Visual-GeoLocalization/
├── src/
│   ├── dataset.py             # PyTorch Dataset for (anchor, positive, negative, sin/cos yaw)
│   ├── model.py               # Multi-task DINOv2 ViT-B/14 embedder & cyclic yaw head
│   ├── train.py               # Dataset download, semi-hard triplet mining & training loop
│   └── evaluate.py            # Overlapping tiling, embedding index, 8-angle SuperPoint+LightGlue & MHE metrics
├── notebooks/
│   └── cross_view_uav_localization.ipynb  # End-to-end Google Colab & local inference walkthrough
├── assets/
├── requirements.txt           # Project dependencies
└── .gitignore                 # Excludes datasets, satellite .tif imagery, and .pth checkpoints
```

---

## Reproducibility & Quickstart

### 1. Environment Setup

```bash
git clone [https://github.com/Rich182182/UAV-Visual-GeoLocalization.git](https://github.com/Rich182182/UAV-Visual-GeoLocalization.git)
cd UAV-Visual-GeoLocalization
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pre-Trained Weights

Download `uav_multitask_best.pth` from **[GitHub Release v1.0.0](https://github.com/Rich182182/UAV-Visual-GeoLocalization/releases/tag/v1.0.0)** and place it into `weights/uav_multitask_best.pth` *(if omitted, `evaluate.py` will automatically fetch the checkpoint and dataset via `gdown` on first run)*.

### 3. Run Evaluation & Metric Generation

```bash
# Builds tile index, runs coarse-to-fine localization on Scene 06, and saves metrics
python src/evaluate.py --save-plots
```

### 4. (Optional) Retrain Multi-Task DINOv2 Embedder

```bash
python src/train.py --epochs 30 --batch-size 32
```

---

## Dataset & Acknowledgments

- **Benchmark Dataset:** All experiments use the publicly available **[UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc)** cross-view aerial-satellite geo-localization dataset.
- **Pretrained Backbones & Matchers:** Built upon Meta AI's **[DINOv2](https://github.com/facebookresearch/dinov2)** and CVG's **[LightGlue / SuperPoint](https://github.com/cvg/LightGlue)**.
