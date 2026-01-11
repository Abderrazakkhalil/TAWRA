# TAWRA Reward Mechanism

## Overview

TAWRA uses a **two-stage reinforcement learning** approach for 3D reconstruction from 2D silhouettes. Each stage has its own carefully designed reward function that guides the agent towards optimal behavior.

```
┌─────────────────────────────────────────────────────────────────┐
│                      TAWRA PIPELINE                             │
├─────────────────────────────────────────────────────────────────┤
│  Input: 6 Orthographic Silhouettes (front, back, left, right,  │
│         top, bottom)                                            │
│                                                                 │
│  Stage 1: N1 (Smart Packer) → Oriented Bounding Box (OBB)       │
│  Stage 2: N2 (Sculptor) → Voxel Grid refinement                 │
│                                                                 │
│  Output: 64³ Voxel reconstruction                               │
└─────────────────────────────────────────────────────────────────┘
```

---

## N1 Reward: The Smart Packer

### Goal

Learn to predict an **Oriented Bounding Box (OBB)** that:

1. **CONTAINS** the entire object (hard constraint)
2. **MINIMIZES** volume (soft objective)

### Mathematical Formulation

```
R_N1 = R_fit + R_volume + R_aspect
```

#### 1. Containment Reward (R_fit) - PRIORITY

```
R_fit = coverage_bonus × coverage - λ_safety × (P_out)²
```

Where:

- `P_out` = ratio of object pixels NOT covered by the projected OBB
- `coverage` = 1 - P_out (ratio of covered pixels)
- `λ_safety = 2.0` (configurable penalty weight)
- `coverage_bonus = 1.0` (bonus for high coverage)

**Key Properties:**

- **Positive reward** when coverage is high (encourages improvement)
- **Quadratic penalty** for uncovered pixels (discourages leaving pixels out)
- When `P_out = 0.05` (5% uncovered): `R_fit = 1.0 × 0.95 - 2.0 × 0.0025 = 0.945`
- When `P_out = 0.5` (50% uncovered): `R_fit = 1.0 × 0.5 - 2.0 × 0.25 = 0.0`
- When `P_out = 1.0` (100% uncovered): `R_fit = 0 - 2.0 × 1.0 = -2.0`

This makes containment **rewarding** - the agent learns that covering the object gives positive reward.

#### 2. Volume Reward (R_volume)

```
R_volume = (1 - (V_box / V_max)^0.5) × gate
```

Where:

- `V_box` = current OBB volume
- `V_max` = maximum reference volume
- `gate = 1.0 if P_out < 0.05, else 0.0`

**Key Properties:**

- Only activated when containment is satisfied (P_out < 5%)
- Encourages tight boxes: smaller volume = higher reward
- The sqrt function (`^0.5`) provides diminishing returns for very small boxes

#### 3. Aspect Regularization (R_aspect) - Optional

```
R_aspect = -w_aspect × Var(normalized_dims)
```

Penalizes extreme aspect ratios (e.g., very thin/elongated boxes).

### Curriculum Learning

N1 uses **curriculum learning** to progressively unlock more degrees of freedom:

| Phase | Parameters               | Target Coverage |
| ----- | ------------------------ | --------------- |
| A     | Translation (cx, cy, cz) | 95%             |
| B     | + Scale (w, h, d)        | 98%             |
| C     | + Rotation (θx, θy, θz)  | 99%             |

---

## N2 Reward: The Sculptor

### Goal

Starting from the **Visual Hull** (intersection of silhouette projections), learn to **carve away excess voxels** to approximate the true object shape.

### Key Insight

> The Visual Hull is a **superset** of the object - it contains the entire object plus some extra volume. N2's job is to remove the excess while **never removing object voxels**.

```
Visual Hull ⊇ Ground Truth Object

Initial state: Visual Hull (coverage = 100%)
Goal: Carve to approximate GT (maximize IoU)
```

### Mathematical Formulation

For each voxel carving action:

```
R_carve(v) =
   +1.0   if v ∈ Background ∩ Not_Carved    (True Positive)
   -5.0   if v ∈ Object ∩ Not_Carved        (False Positive - CRITICAL!)
   -0.1   if v ∈ Already_Carved             (No Effect)
```

### Reward Components Explained

#### 1. True Positive (+1.0)

- Agent correctly identified and removed a **background voxel**
- This improves IoU by reducing false positives in the reconstruction
- Encouraged behavior

#### 2. False Positive (-5.0) ⚠️ CRITICAL

- Agent **destroyed part of the object**
- This is **irrecoverable** - once an object voxel is carved, it's gone
- Heavy penalty to strongly discourage this behavior
- The 5:1 penalty-to-reward ratio teaches extreme caution near object boundaries

#### 3. No Effect (-0.1)

- Agent tried to carve an already-carved voxel
- Small penalty to discourage wasted actions
- Encourages efficient exploration

### IoU-Based Reward (Alternative)

For smoother gradients, N2 can also use delta-IoU rewards:

```
R_ΔIoU = (IoU_after - IoU_before) × 10.0
```

This directly rewards actions that improve the reconstruction quality.

### Boundary Masking Strategy

To make learning more efficient, N2 uses **boundary masking**:

```python
# Only allow carving at silhouette boundaries
boundary_mask = compute_silhouette_edges(current_state)
valid_actions = current_state * boundary_mask
```

This focuses the agent's attention on the most informative regions.

---

## Training Configuration

### N1 Default Hyperparameters

```yaml
n1_reward:
  lambda_safety: 10.0
  containment_threshold: 0.05
  volume_power: 0.5
  aspect_weight: 0.1
```

### N2 Default Hyperparameters

```yaml
n2_reward:
  reward_true_positive: 1.0
  penalty_false_positive: -5.0
  penalty_no_effect: -0.1
```

---

## Implementation

The reward calculators are implemented in `core/rewards.py`:

```python
from core.rewards import N1RewardCalculator, N2RewardCalculator

# N1 Example
n1_calc = N1RewardCalculator(config=N1RewardConfig())
reward, metrics = n1_calc.compute_total_reward(
    silhouettes_gt=gt_silhouettes,
    silhouettes_projected=projected_silhouettes,
    box_volume=current_volume,
    max_volume=max_volume
)

# N2 Example
n2_calc = N2RewardCalculator(config=N2RewardConfig())
reward, action_type = n2_calc.compute_carve_reward(
    voxel_position=(x, y, z),
    ground_truth=gt_voxels,
    current_state=current_voxels
)
```

---

## Reward Shaping Philosophy

### Why Quadratic Penalties for N1?

Linear penalties treat all violations equally. Quadratic penalties:

- Allow small temporary violations during exploration
- Severely punish large violations
- Create a smooth gradient towards perfect containment

### Why Asymmetric Rewards for N2?

Object destruction is **irreversible**. The 5:1 penalty ratio:

- Teaches conservative carving near boundaries
- Encourages high confidence before removing voxels
- Prevents the agent from being too aggressive

### Why Curriculum Learning?

Full 9-DoF OBB optimization is hard. Breaking it into phases:

- Reduces search space complexity
- Builds skills progressively
- Improves sample efficiency

---

## Metrics to Monitor

### During N1 Training

- `coverage`: % of object pixels covered (target: >99%)
- `p_out`: % of uncovered pixels (target: <1%)
- `volume_ratio`: current/max volume (lower is better)
- `r_fit`: containment reward (should approach 0)

### During N2 Training

- `iou`: Intersection over Union with ground truth (target: >0.8)
- `true_positives`: correctly carved background voxels
- `false_positives`: destroyed object voxels (should be ~0)
- `coverage`: % of GT voxels still present (should stay at 100%)

---

## Common Issues and Solutions

### N1: Agent shrinks box too much

- **Cause**: Over-optimizing volume, sacrificing containment
- **Solution**: Increase `lambda_safety` (e.g., 15.0 or 20.0)

### N1: Agent doesn't minimize volume

- **Cause**: Containment never satisfied (P_out > 5%)
- **Solution**: Check silhouette alignment, extend Phase A training

### N2: Agent is too aggressive (false positives > 0)

- **Cause**: Penalty not severe enough
- **Solution**: Increase `penalty_false_positive` (e.g., -10.0)

### N2: Agent is too conservative (IoU stagnates)

- **Cause**: Agent afraid to carve anything
- **Solution**: Decrease `penalty_false_positive`, use boundary masking

---

## References

- Reward function design: `core/rewards.py`
- N1 environment: `core/envs/n1_smart_packer.py`
- N2 environment: `core/envs/n2_sculptor.py`
- Training scripts: `scripts/train_n1.py`, `scripts/train_n2.py`
