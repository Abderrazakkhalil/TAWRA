# TAWRA Methodology: Privileged Learning for 3D Reconstruction

> **Deep-Dive Technical Documentation**
>
> This document explains the theoretical foundations of TAWRA's "Semantic Hallucination" approach and why traditional 2D consistency is insufficient for recovering 3D geometry.

---

## Table of Contents

1. [The Visual Hull Paradox](#1-the-visual-hull-paradox)
2. [Section Views: Exposing Internal Structure](#2-section-views-exposing-internal-structure)
3. [Privileged Learning: The Hybrid Reward](#3-privileged-learning-the-hybrid-reward)
4. [Asymmetric Safety: Why $w_{crit} >> w_{cor}$](#4-asymmetric-safety)
5. [Mathematical Formulation](#5-mathematical-formulation)
6. [Sim-to-Real Transfer](#6-sim-to-real-transfer)

---

## 1. The Visual Hull Paradox

### The Problem of Concavities

The **Visual Hull** is defined as the maximal volume consistent with all silhouette observations. Mathematically, it is the intersection of all back-projected silhouette cones:

$$\mathcal{V}_{VH} = \bigcap_{i=1}^{N} \text{BackProject}(S_i)$$

Where $S_i$ is the silhouette from camera $i$.

**The Fundamental Limitation**: While the Visual Hull guarantees that:

- Every object voxel is contained within $\mathcal{V}_{VH}$ (perfect **recall**)
- The hull is the tightest possible fit given only silhouette data

It cannot capture **concavities** or **internal structure**. Consider a coffee mug:

```
GROUND TRUTH (Top View)         VISUAL HULL (Top View)
     ┌─────────┐                    ┌─────────┐
     │ ●●●●●●●●│                    │●●●●●●●●●│
     │●●●    ●●│                    │●●●●●●●●●│  ← Handle cavity filled!
     │●●      ●│                    │●●●●●●●●●│
     │●●      ●│                    │●●●●●●●●●│
     │●●●    ●●│                    │●●●●●●●●●│
     │ ●●●●●●●●│                    │●●●●●●●●●│
     └─────────┘                    └─────────┘
```

The concavity between the handle and the cup body is **invisible** from all viewing angles—it projects onto filled regions from every orthographic view.

### Why 2D Consistency is Insufficient

Any voxel inside the Visual Hull, by definition, projects onto filled pixels in all silhouettes. Therefore:

- **2D-consistent voxels include both object AND excess (cavity) voxels**
- There is no 2D signal to distinguish them
- Classical methods cannot recover this lost information

**This is the "Visual Hull Paradox"**: Perfect 2D consistency ≠ Correct 3D geometry.

---

## 2. Section Views: Exposing Internal Structure

### The Limitation of Exterior Views

The six orthographic silhouettes capture the **exterior** envelope of an object, but provide no direct information about:

- Internal cavities (cups, bowls, containers)
- Through-holes (handles, loops)
- Wall thickness (thin vs. solid objects)
- Nested structures (objects within objects)

### The Section View Solution

To address this limitation, we extend the input representation by adding **section views** (cross-sections or "coupes"). These are not captured by physical cameras but generated geometrically:

**Definition**: A section view is a binary mask showing where a cutting plane intersects solid material.

**Algorithm**:

1. Define a cutting plane passing through the object's centroid (at $Z=0$ in camera coordinates)
2. Compute the mesh-plane intersection to obtain 2D contours
3. Fill closed regions to produce a binary mask

**Mathematical Formulation**:

For a mesh $\mathcal{M}$ and a plane $\Pi$ with normal $\mathbf{n}$ passing through origin:

$$\mathcal{S}_{\Pi} = \{ \mathbf{p} \in \Pi : \mathbf{p} \in \text{Interior}(\mathcal{M}) \}$$

The section view reveals the interior structure at the slicing depth.

### Standard Section Planes

We generate three orthogonal section views:

| Section Name | Plane     | Normal Vector | Description                      |
| ------------ | --------- | ------------- | -------------------------------- |
| `section_xy` | XY at Z=0 | $(0, 0, 1)$   | Horizontal slice (top-down view) |
| `section_xz` | XZ at Y=0 | $(0, 1, 0)$   | Vertical slice (front view)      |
| `section_yz` | YZ at X=0 | $(1, 0, 0)$   | Vertical slice (side view)       |

### Cavity Ratio Metric

We define the **cavity ratio** to quantify how "hollow" an object is:

$$\rho_{cavity} = \frac{A_{silhouette} - A_{section}}{A_{silhouette}}$$

Where:

- $A_{silhouette}$ is the filled area in the exterior silhouette
- $A_{section}$ is the filled area in the corresponding section view

A high cavity ratio indicates significant internal voids that the Visual Hull cannot capture.

### Example: Coffee Mug Cross-Section

```
EXTERIOR SILHOUETTE              SECTION VIEW (XY at Z=0)
     ┌─────────┐                    ┌─────────┐
     │●●●●●●●●●│                    │ ●●●●●●●●│
     │●●●●●●●●●│                    │●●●    ●●│ ← Cavity visible!
     │●●●●●●●●●│   → Section →      │●●      ●│
     │●●●●●●●●●│                    │●●      ●│
     │●●●●●●●●●│                    │●●●    ●●│
     │●●●●●●●●●│                    │ ●●●●●●●●│
     └─────────┘                    └─────────┘
   Cavity invisible                Cavity exposed
```

### Integration into Training

The section views provide explicit supervision for internal structure:

1. **Input Enhancement**: Concatenate section views with silhouettes as additional input channels
2. **Auxiliary Task**: Train a decoder to predict section views from learned features
3. **Cavity-Aware Reward**: Weight carving decisions by proximity to section boundaries

This additional representation enables the model to:

- Learn that hollow regions should be carved
- Recognize wall thickness from section contours
- Reason about internal connectivity

---

## 3. Privileged Learning: The Hybrid Reward

### The Core Insight

We cannot recover concavities from 2D alone, but we **can** learn to predict them if we train with 3D supervision. The key insight is:

> **Training uses "privileged" 3D information to teach geometric priors. Inference relies only on 2D observations, trusting the learned priors.**

This is analogous to how humans learn: we see many 3D objects during development (privileged learning), then recognize 3D structure from 2D images (inference).

### The Hybrid Reward Function

The N2 Sculptor receives a reward signal that combines three components:

$$R_{total} = R_{semantic} + R_{consistency} + R_{sparsity}$$

#### 3.1 $R_{semantic}$: The Teacher (Privileged)

This component uses ground truth voxels—available only during training:

$$R_{semantic}(v) = \begin{cases} +w_{cor} & \text{if } v \in \mathcal{V}_{excess} \text{ (carving background)} \\ -w_{crit} & \text{if } v \in \mathcal{V}_{GT} \text{ (carving object)} \end{cases}$$

Where:

- $\mathcal{V}_{excess} = \mathcal{V}_{VH} \setminus \mathcal{V}_{GT}$ (Visual Hull minus Ground Truth)
- $w_{cor} = 1.0$ (reward for correct carving)
- $w_{crit} = 5.0$ (penalty for critical error)

**Why this works**: The agent learns to recognize visual patterns (surface texture, local geometry, silhouette features) that correlate with "excess" vs "object" voxels. At inference, these learned patterns guide decisions without needing GT.

#### 3.2 $R_{consistency}$: The Constraint

This component discourages breaking silhouette consistency:

$$R_{consistency}(v) = \begin{cases} -w_{sil} & \text{if } v \in \mathcal{S}_{VH} \text{ (VH surface voxel)} \\ 0 & \text{otherwise} \end{cases}$$

Where:

- $\mathcal{S}_{VH}$ is the set of Visual Hull surface voxels
- $w_{sil} = 0.5$ (silhouette breaking penalty)

**Rationale**: Surface voxels are visible in silhouettes. Removing them changes the silhouette projection. This penalty makes the agent hesitant to remove surface voxels unless the semantic reward strongly indicates they are excess.

#### 3.3 $R_{sparsity}$: Occam's Razor

A small activity bonus encourages exploration:

$$R_{sparsity} = +w_{act} = +0.1$$

**Rationale**: Without this, the agent might learn to do nothing (zero risk = zero penalty). The activity bonus encourages trying actions, which combined with the asymmetric semantic reward, leads to careful but active sculpting.

---

## 4. Asymmetric Safety: Why $w_{crit} >> w_{cor}$

### The Irreversibility Problem

Voxel carving is a **one-way operation**:

- Once a voxel is removed, it cannot be restored
- A single critical error (removing an object voxel) permanently damages the reconstruction
- Multiple correct carvings (removing excess) can be "undone" by stopping early

This asymmetry demands an asymmetric reward structure.

### The Safety Ratio

We define the **safety ratio** as:

$$\rho = \frac{w_{crit}}{w_{cor}} = \frac{5.0}{1.0} = 5$$

This means:

- One critical error requires 5 correct carvings to break even
- The agent is incentivized to be **conservative**
- When uncertain, the optimal strategy is to NOT carve

### Empirical Justification

Consider two policies:

1. **Aggressive Policy**: Carves whenever $P(\text{excess}) > 0.5$
2. **Conservative Policy**: Carves only when $P(\text{excess}) > 0.9$

For a voxel with $P(\text{excess}) = 0.6$:

- Aggressive: Expected reward = $0.6 \times 1.0 - 0.4 \times 5.0 = -1.4$ (BAD)
- Conservative: Does not carve (neutral)

The asymmetric weights naturally induce conservative behavior without explicit thresholding.

### The Optimal Threshold

Given the reward structure, the optimal carving threshold is:

$$P^*(\text{excess}) = \frac{w_{crit}}{w_{crit} + w_{cor}} = \frac{5.0}{6.0} \approx 0.833$$

The agent should only carve when it's >83% confident the voxel is excess.

---

## 5. Mathematical Formulation

### Complete Reward Equation

For a batch of $K$ carving actions at timestep $t$:

$$R_t = \frac{1}{K} \sum_{k=1}^{K} \left[ R_{semantic}(v_k) + R_{consistency}(v_k) + R_{sparsity} \right] + \Delta_{IoU} \cdot \lambda_{IoU}$$

Where:

- $v_k$ is the $k$-th carved voxel
- $\Delta_{IoU} = \text{IoU}_{t} - \text{IoU}_{t-1}$ is the IoU improvement
- $\lambda_{IoU} = 10.0$ is the IoU improvement scale

### Expanded Form

$$R_t = \frac{1}{K} \sum_{k=1}^{K} \left[ \underbrace{w_{cor} \cdot \mathbb{1}_{excess}(v_k)}_{\text{Correct}} - \underbrace{w_{crit} \cdot \mathbb{1}_{GT}(v_k)}_{\text{Critical}} - \underbrace{w_{sil} \cdot \mathbb{1}_{surface}(v_k)}_{\text{Consistency}} + \underbrace{w_{act}}_{\text{Activity}} \right] + \lambda_{IoU} \cdot \Delta_{IoU}$$

### Hyperparameter Summary

| Parameter                | Symbol          | Value | Description                     |
| ------------------------ | --------------- | ----- | ------------------------------- |
| Correct Carve Reward     | $w_{cor}$       | 1.0   | Reward for carving excess voxel |
| Critical Carve Penalty   | $w_{crit}$      | 5.0   | Penalty for carving GT voxel    |
| Silhouette Break Penalty | $w_{sil}$       | 0.5   | Penalty for carving VH surface  |
| Activity Bonus           | $w_{act}$       | 0.1   | Bonus per action                |
| IoU Improvement Scale    | $\lambda_{IoU}$ | 10.0  | Multiplier for IoU delta        |
| Completion Bonus         | -               | 50.0  | Bonus for reaching IoU > 0.95   |

---

## 6. Sim-to-Real Transfer

### Training vs Inference

| Aspect         | Training (Privileged) | Inference (Real)     |
| -------------- | --------------------- | -------------------- |
| GT Voxels      | ✅ Used for reward    | ❌ Not available     |
| Boundary Mask  | Honest (all surface)  | Honest (all surface) |
| Silhouettes    | Same                  | Same                 |
| Policy Network | Learning              | Frozen               |

### What the Agent "Learns"

During training, the agent observes correlations between:

- **Local 3D structure** (boundary shape, distance from surface)
- **2D silhouette features** (edge locations, curvature)
- **Correct carving locations** (from privileged reward)

These correlations form **geometric priors** that persist at inference:

- Convex regions near boundaries → likely excess
- Concave indentations visible in silhouettes → likely object
- Flat surfaces with consistent silhouette edges → uncertain, be conservative

### The "Semantic Hallucination"

We call this **Semantic Hallucination** because the agent learns to "imagine" 3D structure beyond what 2D data strictly implies. The hallucination is grounded by:

1. Statistical regularities in the training distribution
2. Physical plausibility encoded in the reward
3. Conservative safety margins from asymmetric weights

---

## Conclusion

TAWRA's Privileged Learning approach solves the Visual Hull Paradox by:

1. Acknowledging that 2D consistency alone cannot recover concavities
2. Using 3D supervision during training to teach geometric priors
3. Deploying a policy that uses only 2D observations but applies learned 3D intuition
4. Ensuring safety through asymmetric rewards that favor conservative reconstruction

This **Sim-to-Real** capability enables the trained model to work on real-world images, even though it learned from synthetic data with ground truth supervision.

---

## References

1. Laurentini, A. (1994). "The Visual Hull Concept for Silhouette-Based Image Understanding."
2. Schulman, J. et al. (2017). "Proximal Policy Optimization Algorithms."
3. Chen, Y. et al. (2020). "Learning to Carve: Self-Supervised 3D Shape Completion."
