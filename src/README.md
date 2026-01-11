# TAWRA Source Code Documentation

This directory contains the core implementation of the TAWRA framework. This document provides a mathematical and algorithmic overview of each module.

---

## Directory Structure

```
src/
├── core/               # Core geometric and reward computations
│   ├── visual_hull.py  # Visual Hull algorithm
│   ├── projections.py  # Orthographic projection utilities
│   ├── transformations.py  # 3D transformation matrices
│   └── rewards.py      # N1 and N2 reward functions
│
├── models/             # Neural network architectures
│   ├── n1_network.py   # N1 Policy (OBB prediction)
│   └── n2_network.py   # N2 Policy (Voxel sculpting)
│
├── data/               # Dataset management
│   └── dataset.py      # TAWRADataset loader
│
└── utils/              # Visualization and logging
    └── visualization.py
```

---

## Core Modules

### 1. Visual Hull Computation (`core/visual_hull.py`)

The Visual Hull is a geometric construct representing the **maximal volume consistent with all silhouette observations**. Given $K$ orthographic projections, the Visual Hull $\mathcal{V}$ is defined as:

$$\mathcal{V} = \bigcap_{k=1}^{K} \mathcal{C}_k(S_k)$$

where $\mathcal{C}_k(S_k)$ is the back-projection cone of silhouette $S_k$ along viewing direction $\mathbf{d}_k$.

**Algorithm (Discrete Approximation):**

For a voxel grid of resolution $N^3$:

```
for each voxel v at position (x, y, z):
    occupied = True
    for each camera k in {Front, Back, Left, Right, Top, Bottom}:
        (u, v) = project(x, y, z, camera_k)
        if silhouette_k[u, v] == 0:
            occupied = False
            break
    visual_hull[x, y, z] = occupied
```

**Properties:**

- **Guaranteed Over-Approximation**: $\text{GT} \subseteq \mathcal{V}$ (GT is always inside VH)
- **Conservative**: Never removes true object voxels
- **Complexity**: $O(N^3 \cdot K)$ for $K$ views

---

### 2. Reward Functions (`core/rewards.py`)

#### N1 Reward (Smart Packer)

The N1 reward balances two objectives: **minimizing volume** while **guaranteeing containment**.

$$R_{N1} = R_{\text{fit}} + R_{\text{volume}} + R_{\text{aspect}}$$

**Containment Penalty (Priority):**
$$R_{\text{fit}} = -\lambda_{\text{safety}} \cdot P_{\text{out}}^2$$

where $P_{\text{out}}$ is the ratio of silhouette pixels **not covered** by the projected OBB:

$$P_{\text{out}} = \frac{|S_{\text{GT}} \setminus S_{\text{proj}}|}{|S_{\text{GT}}|}$$

The quadratic penalty ensures containment is non-negotiable.

**Volume Reward (Secondary):**

$$
R_{\text{volume}} = \begin{cases}
1 - \left(\frac{V_{\text{box}}}{V_{\text{max}}}\right)^{0.5} & \text{if } P_{\text{out}} < 0.05 \\
0 & \text{otherwise}
\end{cases}
$$

The volume reward only activates when containment is satisfied.

#### N2 Reward (Sculptor)

The N2 reward is designed for **IoU maximization** through voxel-level feedback:

$$R_{N2} = R_{\text{action}} + R_{\text{IoU}} + R_{\text{completion}}$$

**Per-Action Reward:**

$$
R_{\text{action}} = \sum_{v \in \text{carved}} \begin{cases}
+1.0 + 0.5 \cdot d_{\text{surface}}(v) & \text{if } v \in \text{Excess} \\
-10.0 & \text{if } v \in \text{GT (False Positive!)} \\
-0.1 & \text{if } v \text{ already empty}
\end{cases}
$$

The surface distance bonus $d_{\text{surface}}(v)$ encourages **outside-in carving**.

**IoU Improvement Reward:**
$$R_{\text{IoU}} = \lambda_{\text{IoU}} \cdot (\text{IoU}_{\text{after}} - \text{IoU}_{\text{before}})$$

**Completion Bonus:**

$$
R_{\text{completion}} = \begin{cases}
100 & \text{if IoU} \geq 0.90 \\
200 & \text{if IoU} \geq 0.95
\end{cases}
$$

---

### 3. Projections (`core/projections.py`)

Orthographic projection of a 3D point $(x, y, z)$ onto a 2D plane:

**Front/Back (Z-axis):**
$$\pi_{\text{front}}(x, y, z) = (x, y)$$

**Left/Right (X-axis):**
$$\pi_{\text{left}}(x, y, z) = (z, y)$$

**Top/Bottom (Y-axis):**
$$\pi_{\text{top}}(x, y, z) = (x, z)$$

For voxel grids, projection is implemented as max-pooling along the projection axis.

---

## Neural Network Architectures

### N1 Policy Network (`models/n1_network.py`)

**Input:**

- 6 silhouette images: $(6 \times H \times W)$
- Current OBB parameters: $(9,)$ → `[center(3), extents(3), rotation(3)]`

**Architecture:**

```
Silhouettes → Conv2D Stack → Flatten → FC(256)
                                         ↓
OBB Params → FC(64) → LayerNorm → ReLU   │
                                         ↓
                        Concatenate ────→ Combined(320)
                                         ↓
                           MLP(128, 128) → Actor(9)
                                         → Critic(1)
```

**Output:**

- Action: 9D vector (delta to OBB parameters)
- Value: Scalar state value estimate

### N2 Policy Network (`models/n2_network.py`)

**Input:**

- Current voxel state: $(32^3)$
- Boundary mask: $(32^3)$
- Silhouettes: $(6 \times H \times W)$
- Surface distance field: $(32^3)$
- OBB parameters: $(9,)$

**Architecture:**

```
Voxels + Boundary → Conv3D Stack → Flatten → VoxFeat(8192)
Silhouettes → Conv2D Stack → Flatten → SilFeat(1024)
OBB → FC(64) → OBBFeat
                    ↓
            Concatenate → GlobalFeat(9280)
                    ↓
               FC(256) → LayerNorm → ReLU
                    ↓
    ┌───────────────┴───────────────┐
    ↓                               ↓
Value Head(1)              Candidate Scorer
                                    ↓
                           Logits over N candidates
```

**Candidate Selection:**
N2 operates on **boundary voxels** only (voxels adjacent to empty space). This reduces the action space from $32^3 = 32768$ to typically ~500-2000 candidates.

---

## Data Module

### TAWRADataset (`data/dataset.py`)

Loads multi-view silhouette data with corresponding ground-truth voxels.

**Format:**

```python
dataset = TAWRADataset(root_dir, split='train')
silhouettes, voxels = dataset[idx]
# silhouettes: np.ndarray (6, H, W), float32 [0, 1]
# voxels: np.ndarray (64, 64, 64), float32 [0, 1]
```

**Splits:**

- `train`: 80% of data
- `test`: 20% of data

---

## Mathematical Notation Reference

| Symbol               | Description                          |
| -------------------- | ------------------------------------ |
| $\mathcal{V}$        | Visual Hull volume                   |
| $S_k$                | Silhouette from camera $k$           |
| $\text{OBB}$         | Oriented Bounding Box (9 parameters) |
| $P_{\text{out}}$     | Uncovered pixel ratio                |
| $\text{IoU}$         | Intersection over Union              |
| $d_{\text{surface}}$ | Distance transform from surface      |
| $\lambda$            | Reward weight hyperparameters        |

---

## References

1. Laurentini, A. (1994). _The Visual Hull Concept for Silhouette-Based Image Understanding_. IEEE TPAMI.
2. Schulman, J. et al. (2017). _Proximal Policy Optimization Algorithms_. arXiv:1707.06347.
3. Mildenhall, B. et al. (2020). _NeRF: Neural Radiance Fields_. ECCV.
