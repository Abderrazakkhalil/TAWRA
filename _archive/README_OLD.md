# TAWRA - 3D Reconstruction via Reinforcement Learning

> **Two-Stage RL Pipeline for Voxel Reconstruction from Silhouettes**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)

---

## Overview

TAWRA reconstructs 3D shapes from 6 orthographic silhouette views using a **two-stage reinforcement learning** approach:

| Stage  | Agent        | Task                           | Method              |
| ------ | ------------ | ------------------------------ | ------------------- |
| **N1** | Smart Packer | Predict tight bounding box     | Curriculum Learning |
| **N2** | Sculptor     | Refine voxels from Visual Hull | Boundary Carving    |

```
┌────────────────────────────────────────────────────────────────────┐
│                         TAWRA PIPELINE                             │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│   6 Silhouettes ──► Visual Hull ──► N1 (OBB) ──► N2 (Carve) ──►   │
│   (128×128 PNG)     (64³ voxels)    (curriculum)  (boundary)       │
│                                                                    │
│                                              Final 64³ Voxels      │
└────────────────────────────────────────────────────────────────────┘
```

---

## Dataset

TAWRA uses **real 3D objects from the ABC Dataset** (not synthetic data):

- **5000+ assets** processed from ABC Dataset meshes
- **Silhouettes generated from voxel projections** (guaranteed 100% alignment)
- **64³ voxel resolution** with 128×128 silhouette images
- **6 orthographic views**: front, back, left, right, top, bottom

### Dataset Location

```
D:\TAWRA_Dataset_V2\          # External dataset (5000+ assets)
```

### Dataset Structure

```
D:\TAWRA_Dataset_V2\
├── 00000002_xxxxx_trimesh_001\
│   ├── silhouettes\
│   │   ├── front.png
│   │   ├── back.png
│   │   ├── left.png
│   │   ├── right.png
│   │   ├── top.png
│   │   └── bottom.png
│   ├── slices\               # Z-axis slices for visualization
│   └── rl_data.npz           # voxel_grid (64,64,64)
├── 00000003_xxxxx_trimesh_002\
└── ... (5000+ assets)
```

### Validate Dataset

```bash
# Verify dataset quality (should show 100% coverage)
python scripts/validate_dataset.py --samples 30 --resolution 64
```

Expected output:

```
Average Coverage: 100.0%
Average IoU: 0.520
Assets with >90% coverage: 30/30
✓ EXCELLENT - Visual Hull contains >90% of GT
```

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd project_TAWRA

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate       # Windows
source .venv/bin/activate      # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## Training

### Train N1 (Smart Packer)

```bash
# Quick test (5 minutes)
python scripts/train_n1.py --data_dir D:/TAWRA_Dataset_V2 --debug

# Full training with curriculum (2-4 hours)
python scripts/train_n1.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 100000
```

### Train N2 (Sculptor)

```bash
# Quick test
python scripts/train_n2.py --data_dir D:/TAWRA_Dataset_V2 --debug

# Full training (4-8 hours)
python scripts/train_n2.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 200000
```

---

## Project Structure

```
project_TAWRA/
├── core/                     # Core modules
│   ├── envs/                 # Gymnasium environments
│   │   ├── n1_smart_packer.py
│   │   └── n2_sculptor.py
│   ├── geometry/             # 3D geometry utilities
│   │   ├── projections.py    # Differentiable projections
│   │   ├── visual_hull.py    # Visual Hull computation
│   │   └── transformations.py
│   └── rewards.py            # N1 & N2 reward calculators
│
├── scripts/                  # Training & utility scripts
│   ├── train_n1.py           # N1 training with curriculum
│   ├── train_n2.py           # N2 training with boundary mask
│   ├── prepare_dataset_abc.py # Generate dataset from ABC
│   └── validate_dataset.py   # Validate Visual Hull quality
│
├── configs/                  # Configuration files
│   ├── n1_config.yaml
│   ├── n2_config.yaml
│   └── env_config.yaml
│
├── tests/                    # Unit tests
├── utils/                    # Utilities (logging, visualization)
├── docs/                     # Documentation
│   └── REWARD_MECHANISM.md   # Detailed reward explanation
│
├── checkpoints/              # Saved models
├── logs/                     # TensorBoard logs
├── outputs/                  # Inference results
│
├── requirements.txt
└── README.md
```

---

## Key Concepts

### Visual Hull

The Visual Hull is the intersection of all silhouette back-projections:

```
VH = ∩ silhouette_i  for i ∈ {front, back, left, right, top, bottom}
```

**Key property**: `VH ⊇ Ground Truth` (Visual Hull always contains the object)

This means N2 can only **remove** voxels, never add them - making the problem tractable.

### N1 Curriculum Learning

N1 progressively learns more degrees of freedom:

| Phase | Active Parameters       | Frozen          |
| ----- | ----------------------- | --------------- |
| A     | Translation (x, y, z)   | Scale, Rotation |
| B     | + Scale (w, h, d)       | Rotation        |
| C     | + Rotation (θx, θy, θz) | None            |

### N2 Boundary Masking

N2 only acts on **boundary voxels** (silhouette edges), reducing the action space from 262,144 to ~1000 voxels per step.

---

## Reward Functions

See [docs/REWARD_MECHANISM.md](docs/REWARD_MECHANISM.md) for detailed explanation.

### N1 Reward (Containment + Volume)

```
R_N1 = -λ × (P_out)² + (1 - V_ratio^0.5) × gate
```

- `P_out`: proportion of object pixels not covered by OBB
- `gate`: volume reward only active when `P_out < 5%`
- `λ = 10.0`: quadratic penalty weight

### N2 Reward (Carving)

```
+1.0  → Correctly carved background voxel (True Positive)
-5.0  → Destroyed object voxel (CRITICAL ERROR!)
-0.1  → Wasted action (already carved)
```

---

## Metrics

| Metric   | Description                               | Target |
| -------- | ----------------------------------------- | ------ |
| Coverage | % of GT voxels inside Visual Hull         | 100%   |
| IoU      | Intersection over Union (predicted vs GT) | > 0.80 |
| P_out    | % of object pixels uncovered by OBB       | < 1%   |

---

## Hardware Requirements

| Component | Recommended      | Minimum         |
| --------- | ---------------- | --------------- |
| GPU       | NVIDIA RTX 3060+ | CPU only (slow) |
| RAM       | 16 GB            | 8 GB            |
| Storage   | 20 GB SSD        | 10 GB           |

---

## Troubleshooting

| Issue                | Solution                                              |
| -------------------- | ----------------------------------------------------- |
| Low coverage (<100%) | Regenerate silhouettes with `prepare_dataset_abc.py`  |
| CUDA OOM             | Reduce batch size or voxel resolution                 |
| Slow training        | Use GPU, increase batch_size                          |
| N2 IoU stuck         | Verify Visual Hull quality with `validate_dataset.py` |

---

## Regenerate Dataset

If you need to regenerate the dataset from ABC meshes:

```bash
# Prepare 5000 assets from ABC Dataset
python scripts/prepare_dataset_abc.py \
    --source D:/telechargement/retrieve_extracted \
    --output D:/TAWRA_Dataset_V2 \
    --target 5000 \
    --workers 4
```

---

## License

MIT License

---

**Version**: 4.0  
**Last Updated**: December 2025
