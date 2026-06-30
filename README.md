# Biohub Cell Tracking Pipeline

An optimized, high-performance 3D cell detection, tracking, and division-detection pipeline designed for the **Biohub Cell Tracking During Development** competition. This pipeline processes large-scale 3D timelapse microscopy volumes (stored in `.zarr` format) using motion-aware linear assignment tracking, physical Non-Maximum Suppression (NMS), and rigorous runtime validation.

---

## 📌 Key Features

1. **3D Cell Detection**
   - **Pre-processing**: XY spatial pooling (downsampling) and Gaussian smoothing.
   - **Adaptive Thresholding**: Dynamic, slice-wise thresholding regularized by global variance to handle signal attenuation along the Z-axis.
   - **Local Maxima Detection**: Local peak identification with sub-voxel center-of-mass refinement.
   - **Physical 3D NMS**: 3D distance-based Non-Maximum Suppression utilizing a `cKDTree` to filter overlapping centroids in real physical space (µm).

2. **Motion-Aware Cell Linking**
   - **Bipartite Matching**: Distance-gated linear assignment (Hungarian algorithm) mapping cells frame-to-frame.
   - **Velocity Prediction**: Computes cell motion vectors from past frames to predict positions in the current frame, reducing tracking errors during active migration.
   - **Scalability Fallback**: Automatically switches to a fast KDTree-based link search for extremely large datasets.

3. **High-Precision Division Detection**
   - **Geometric Constraints**: Restricts division candidates based on parent-to-daughter and sister-to-sister distances.
   - **Symmetry Analysis**: Verifies that the parent cell lies in the middle of the daughters using 3D angular alignment (obtuse angles).
   - **Track Persistence**: Suppresses noise by requiring daughter cells to persist for a minimum number of frames.

4. **Resilient Data Loading**
   - **Zarr Reader**: Streams individual frames into memory.
   - **Blosc2 Fallback**: Seamlessly falls back to direct Blosc2 chunk decompression if the standard `zarr` library fails.

5. **Validation Harness**
   - **Proxy Metrics**: Fast evaluation of detection F1, linkage F1, and division F1.
   - **Traccuracy Evaluation**: Fully integrated with the `traccuracy` library to calculate standard tracking metrics (Node F1, Edge F1, and **CHOTA**).

---

## ⚙️ Architecture & Pipeline Workflow

```mermaid
graph TD
    A[Zarr Frame / Blosc2 Chunk] --> B[XY Pooling & Gaussian Filter]
    B --> C[Adaptive Z-Slice & Otsu Thresholding]
    C --> D[Local Maxima Peaks Detection]
    D --> E[Sub-Voxel Centroid Refinement]
    E --> F[3D Physical NMS via cKDTree]
    
    F --> G[Centroids Detected]
    G --> H{Timepoint t > 0?}
    H -- No --> I[Initialize Cell Tracks]
    H -- Yes --> J[Apply Motion-Aware Hungarian Matching]
    
    J --> K[Update Velocity / Motion Vectors]
    K --> L[Generate Track Graph]
    L --> M[Post-Processing: Division Detection Pass]
    M --> N[Prune Isolated Track Nodes]
    N --> O[Save Results / Evaluate Metrics]
```

---

## 🛡️ Data Integrity & Robustness Checks

To ensure submission compatibility and prevent pipeline failures during inference, several validation checks are performed automatically:

### 1. Output Schema Validation
The final dataframe output is verified against the official competition requirements before write:
* **Column Match**: The schema must strictly match: `["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]`.
* **Zero-Leak Padding**: 
  - For rows designated as `"node"`, connection attributes (`source_id`, `target_id`) are padded with `-1` to prevent shape corruption.
  - For rows designated as `"edge"`, spatial attributes (`node_id`, `t`, `z`, `y`, `x`) are padded with `-1` to ensure correct database parsing.

### 2. Graph Connectivity Check
* **Dangling Edge Prevention**: The script scans the generated lineage graph to confirm that every link's `source_id` and `target_id` references a valid node within the same dataset. If a reference error is found, it raises a warning immediately.

### 3. Safe Data Fallbacks & Assertions
* **Decompression Safety**: When loading raw Blosc2 frames, the array's expected dimensions (`shape`) and data type (`dtype`) are retrieved from `zarr.json` first. The pipeline asserts metadata matching (`assert isinstance(shape, tuple)`) prior to reshaping buffer arrays to prevent memory-corruption issues.

---

## 📂 Project Structure

```text
Biohub/
├── .gitignore          # Version control ignore patterns
├── requirements.txt    # Python dependencies
├── pyproject.toml      # Config file for interpreter path and type checkers
├── tracker.py          # Main detection, tracking, and evaluation script
└── data/               # Local data folder (Git ignored)
    ├── train/          # Ground truth (.geff and .zarr files)
    └── test/           # Test datasets (.zarr files)
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.8+** installed.

### 2. Installation
Install the required scientific packages and dependencies:
```bash
pip install -r requirements.txt
```

### 3. Setup Dataset Directories
Create a `data/` folder in the root directory and organize your datasets as follows:
* Place training datasets (e.g., `*.zarr` and `.geff` files) inside `data/train/`.
* Place test datasets (e.g., `*.zarr` files) inside `data/test/`.

### 4. Running the Pipeline
Run the script to execute tracking on the datasets, evaluate metrics against training data (if available), and generate a competition-ready submission:
```bash
python tracker.py
```
This writes the output tracking graph directly to `submission.csv` in the project root.

---

## 🔧 Configuration Parameters

You can tune the tracking behavior by editing the `Config` properties and the `STRATEGY_PARAMS` dictionary within [tracker.py](file:///d:/Dhanush/Projects/Biohub/tracker.py):

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `scale` | `np.ndarray` | `[1.625, 0.40625, 0.40625]` | Physical voxel dimensions in (Z, Y, X) µm. |
| `xy_ds` | `int` | `4` | XY spatial pooling downsampling factor. |
| `smooth_sigma` | `float` | `1.0` | Sigma value for Gaussian smoothing filter. |
| `nms_radius_um` | `float` | `3.85` | Centroid distance threshold in physical µm for NMS. |
| `thresh_rel` | `float` | `0.31` | Detection threshold relative to background-foreground difference. |
| `max_link_dist_um` | `float` | `11.25` | Maximum distance (in physical µm) allowed between tracked centroids frame-to-frame. |
| `use_motion` | `bool` | `True` | Whether to predict current cell position using velocity from previous frames. |
| `detect_divisions` | `bool` | `True` | Enable division detection post-processing. |
| `div_sister_dist_um`| `float` | `9.0` | Maximum distance allowed between two sister cells. |
| `div_min_angle_cos` | `float` | `-0.4` | Cosine angle limit for division symmetry (obtuse angle >= ~113°). |

---

## 📊 Evaluation Metrics

The tracking pipeline measures performance using two frameworks:
1. **Proxy Metrics**: Fast local metrics evaluating:
   - **Detection F1**: Quality of cell identification.
   - **Link F1**: Correctness of cell tracks frame-to-frame.
   - **Division F1**: Accuracy of lineage branch point detection.
2. **Traccuracy Metrics**: A rigorous benchmarking library producing:
   - **CHOTA** (Cell Tracking Accuracy): Combined measure of detection, association, and division accuracy.
   - **Node F1** and **Edge F1**: Graph representation match rates.
