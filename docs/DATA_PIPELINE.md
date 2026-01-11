# TAWRA Data Pipeline Documentation

> **Complete Guide to Dataset Generation and Loading**
>
> This document describes how to generate, structure, and load training data for the TAWRA project.

---

## Table of Contents

1. [Dataset Structure](#1-dataset-structure)
2. [Data Generation Pipeline](#2-data-generation-pipeline)
3. [Dataset Loading](#3-dataset-loading)
4. [View Configurations](#4-view-configurations)
5. [Section Views (New)](#5-section-views-new)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Dataset Structure

### Directory Layout

Each asset in the dataset follows this structure:

```
data/processed/
├── asset_001/
│   ├── silhouettes/
│   │   ├── front.png      # 6 orthographic silhouettes
│   │   ├── back.png
│   │   ├── left.png
│   │   ├── right.png
│   │   ├── top.png
│   │   └── bottom.png
│   ├── sections/          # NEW: Cross-section views
│   │   ├── section_xy.png # Horizontal slice (Z=0)
│   │   ├── section_xz.png # Vertical slice (Y=0)
│   │   └── section_yz.png # Vertical slice (X=0)
│   ├── voxels_64.npy      # Ground truth voxel grid
│   ├── rl_data.npz        # RL-ready packed format
│   └── metadata.json      # Asset statistics
├── asset_002/
│   └── ...
└── generation_report.json  # Pipeline execution summary
```

### File Formats

| File            | Format        | Shape        | Description                             |
| --------------- | ------------- | ------------ | --------------------------------------- |
| `*.png`         | Grayscale PNG | (H, W)       | Binary masks (0=background, 255=object) |
| `voxels_64.npy` | NumPy         | (64, 64, 64) | Ground truth voxel grid [0, 1]          |
| `rl_data.npz`   | NumPy archive | -            | Packed format with voxels and metadata  |
| `metadata.json` | JSON          | -            | Statistics and configuration            |

---

## 2. Data Generation Pipeline

### Quick Start

```python
from src.data.generation import DatasetGenerator, GenerationConfig

# Configure generation
config = GenerationConfig(
    image_resolution=256,      # Silhouette/section resolution
    voxel_resolution=64,       # Voxel grid resolution
    generate_sections=True,    # Enable section view generation
)

# Create generator
generator = DatasetGenerator(config)

# Process mesh directory
report = generator.process_mesh_directory(
    input_dir="path/to/meshes",
    output_dir="data/processed"
)
```

### Command Line Usage

```bash
python -m src.data.generation.pipeline \
    path/to/meshes \
    data/processed \
    --image-resolution 256 \
    --voxel-resolution 64 \
    --verbose
```

### Configuration Options

| Parameter              | Default | Description                                    |
| ---------------------- | ------- | ---------------------------------------------- |
| `image_resolution`     | 256     | Output resolution for silhouettes and sections |
| `voxel_resolution`     | 64      | Voxel grid resolution                          |
| `generate_silhouettes` | True    | Generate 6 orthographic silhouettes            |
| `generate_sections`    | True    | Generate 3 cross-section views                 |
| `convert_y_up_to_z_up` | False   | Convert Y-up meshes to Z-up                    |
| `repair_meshes`        | True    | Attempt to fix mesh issues                     |
| `save_normalized_mesh` | True    | Save normalized OBJ file                       |
| `save_rl_data`         | True    | Save RL-ready NPZ format                       |
| `save_metadata`        | True    | Save statistics JSON                           |

### Processing Pipeline

1. **Load Mesh**: Read OBJ/STL/PLY file
2. **Repair**: Fix normals, fill holes, remove degenerates
3. **Normalize**: Scale to unit cube [-0.5, 0.5]³ centered at origin
4. **Render Silhouettes**: Ray-cast 6 orthographic views
5. **Generate Sections**: Mesh-plane intersection at 3 planes
6. **Voxelize**: Convert to binary voxel grid
7. **Save**: Write all outputs to asset directory

---

## 3. Dataset Loading

### Basic Usage

```python
from src.data import TAWRADataset

# Load dataset
dataset = TAWRADataset(data_dir="data/processed")

# Get random sample (silhouettes + voxels)
silhouettes, voxels = dataset.get_random_sample()
# silhouettes: (6, 64, 64) float32 array
# voxels: (64, 64, 64) float32 array

# Get sample with section views
silhouettes, sections, voxels = dataset.get_random_sample(include_sections=True)
# sections: (3, 64, 64) float32 array or None
```

### Train/Test Split

```python
# Deterministic 80/20 split
train_dataset = TAWRADataset(data_dir="data/processed", split='train')
test_dataset = TAWRADataset(data_dir="data/processed", split='test')
```

### Batch Loading

```python
# Get batch without sections
sil_batch, vox_batch = dataset.get_batch(batch_size=32)

# Get batch with sections
sil_batch, sec_batch, vox_batch = dataset.get_batch(
    batch_size=32,
    include_sections=True
)
```

### Iteration

```python
for silhouettes, voxels in dataset.iter_samples(shuffle=True):
    # Process sample
    pass

# With sections
for silhouettes, sections, voxels in dataset.iter_samples(include_sections=True):
    # Process sample with cavity information
    pass
```

---

## 4. View Configurations

### Silhouette Views

The 6 orthographic silhouettes capture the exterior envelope:

| View   | Camera Direction | Up Vector | Projection Axis |
| ------ | ---------------- | --------- | --------------- |
| Front  | +Z               | +Y        | Z (XY image)    |
| Back   | -Z               | +Y        | Z (XY image)    |
| Left   | -X               | +Y        | X (YZ image)    |
| Right  | +X               | +Y        | X (YZ image)    |
| Top    | +Y               | -Z        | Y (XZ image)    |
| Bottom | -Y               | +Z        | Y (XZ image)    |

### Coordinate System

```
        +Y (up)
         │
         │
         │
         └────────── +X (right)
        /
       /
      +Z (forward/camera)
```

### Rendering Algorithm

Silhouettes are generated using orthographic ray casting:

1. Create a grid of parallel rays perpendicular to camera direction
2. Cast rays from a plane in front of the object toward the origin
3. Mark pixels where rays intersect the mesh

---

## 5. Section Views (New)

### Purpose

Section views address the Visual Hull limitation by exposing internal structure:

- **Cavities**: Hollow interiors invisible from exterior
- **Through-holes**: Handle-like features
- **Wall thickness**: Distinguishing thin shells from solid objects

### Section Planes

| Section      | Plane     | Normal    | Reveals                        |
| ------------ | --------- | --------- | ------------------------------ |
| `section_xy` | XY at Z=0 | (0, 0, 1) | Horizontal structure           |
| `section_xz` | XZ at Y=0 | (0, 1, 0) | Vertical cross-section (front) |
| `section_yz` | YZ at X=0 | (1, 0, 0) | Vertical cross-section (side)  |

### Generation Algorithm

1. Define cutting plane with normal $\mathbf{n}$ passing through origin
2. Compute mesh-plane intersection using `trimesh.section()`
3. Convert 3D intersection path to 2D planar coordinates
4. Fill closed polygons to create binary mask

### Cavity Ratio Metric

The cavity ratio quantifies how "hollow" an object is:

$$\rho_{cavity} = \frac{A_{silhouette} - A_{section}}{A_{silhouette}}$$

Values:

- $\rho = 0$: Solid object (section fills silhouette)
- $\rho > 0.5$: Highly hollow (e.g., thin-walled container)

---

## 6. Troubleshooting

### Common Issues

**Empty silhouettes**

- Check mesh is properly normalized to unit cube
- Verify mesh is watertight (`mesh.is_watertight`)
- Increase ray grid extent if mesh is smaller than expected

**Empty sections**

- Section plane may not intersect mesh (e.g., thin object)
- Try generating multi-slice sections at different positions

**Misaligned silhouettes/voxels**

- Ensure consistent coordinate system (Y-up vs Z-up)
- Check flip flags match between rendering and Visual Hull

**Memory issues**

- Reduce `voxel_resolution` (32 instead of 64)
- Process meshes in smaller batches
- Disable `cache_in_memory` in dataset loader

### Validation

```python
from src.data import TAWRADataset

dataset = TAWRADataset(data_dir="data/processed")

# Check dataset has samples
print(f"Dataset size: {len(dataset)}")

# Check section availability
print(f"Has sections: {dataset.has_sections()}")

# Validate sample
sil, sec, vox = dataset.get_random_sample(include_sections=True)
print(f"Silhouettes: {sil.shape}, range [{sil.min():.2f}, {sil.max():.2f}]")
print(f"Sections: {sec.shape if sec is not None else 'None'}")
print(f"Voxels: {vox.shape}, active: {(vox > 0.5).sum()}")
```

---

## References

- [METHODOLOGY.md](METHODOLOGY.md) - Theoretical foundations
- [src/data/generation/](../src/data/generation/) - Generation pipeline source
- [src/data/dataset.py](../src/data/dataset.py) - Dataset loader source
