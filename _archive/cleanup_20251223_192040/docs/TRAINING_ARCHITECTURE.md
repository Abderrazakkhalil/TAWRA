# TAWRA - Architecture et Apprentissage des Agents

> Documentation technique détaillée du pipeline d'apprentissage par renforcement

---

## Table des Matières

1. [Vue d'Ensemble](#vue-densemble)
2. [Agent N1 - Smart Packer](#agent-n1---smart-packer)
3. [Agent N2 - Sculptor](#agent-n2---sculptor)
4. [Visual Hull](#visual-hull)
5. [Fonctions de Reward](#fonctions-de-reward)
6. [Problèmes Connus et Solutions](#problèmes-connus-et-solutions)

---

## Vue d'Ensemble

TAWRA utilise une approche **deux étages** pour reconstruire des objets 3D à partir de 6 silhouettes orthographiques :

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            PIPELINE TAWRA                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                │
│  │ 6 Silhouettes│────►│ Visual Hull  │────►│   Agent N1   │                │
│  │  (64×64 PNG) │     │  (64³ voxels)│     │ Smart Packer │                │
│  │   RÉELLES    │     └──────────────┘     └──────┬───────┘                │
│  └──────────────┘                                 │                         │
│         │                        OBB (Oriented Bounding Box)                │
│         │                                         │                         │
│         │                                         ▼                         │
│         │                        ┌────────────────────────────┐            │
│         │                        │     Visual Hull ∩ OBB      │            │
│         │                        │   (Masquage par sortie N1) │            │
│         │                        └────────────┬───────────────┘            │
│         │                                     │                             │
│         │                                     ▼                             │
│         │                        ┌──────────────────────────────┐          │
│         └───────────────────────►│         Agent N2             │          │
│              (contexte)          │         Sculptor             │          │
│                                  │  Entrée: Silhouettes + OBB   │          │
│                                  │   + VH masqué par OBB        │          │
│                                  └──────────────┬───────────────┘          │
│                                                 │                           │
│                                                 ▼                           │
│                                  ┌──────────────────────────────┐          │
│                                  │    Voxels Finaux 64³         │          │
│                                  │    (Reconstruction 3D)       │          │
│                                  └──────────────────────────────┘          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Pourquoi Deux Étages ?

1. **N1 (Macro)** : Trouve rapidement une approximation grossière (OBB)
2. **N2 (Micro)** : Affine les détails en sculptant voxel par voxel

Cette décomposition réduit la complexité : au lieu d'apprendre 262,144 voxels directement, N1 apprend 9 paramètres et N2 travaille sur ~1000 voxels de bordure.

### Pipeline N2 avec sortie N1

N2 reçoit en entrée:

- **Silhouettes réelles** (6 × 64 × 64) du dataset
- **OBB prédit par N1** (9 paramètres: center, extents, rotation)
- **Visual Hull masqué** = VH ∩ OBB (état initial à sculpter)

---

## Agent N1 - Smart Packer

### Objectif

N1 apprend à prédire un **OBB (Oriented Bounding Box)** qui :

- ✅ **Couvre** au maximum les silhouettes GT (ground truth)
- ✅ **Minimise** le dépassement hors des silhouettes

### Architecture Neurale

```
┌────────────────────────────────────────────────────────────────┐
│                      N1Policy (Actor-Critic)                    │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Entrée: 6 silhouettes (6, 64, 64) + OBB params (9,)           │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ CNN Encoder (4 couches convolutionnelles)               │   │
│  │                                                         │   │
│  │  Conv2d(6, 32, 3) → ReLU → MaxPool                     │   │
│  │  Conv2d(32, 64, 3) → ReLU → MaxPool                    │   │
│  │  Conv2d(64, 128, 3) → ReLU → MaxPool                   │   │
│  │  Conv2d(128, 256, 3) → ReLU → AdaptiveAvgPool          │   │
│  │                                                         │   │
│  │  Output: feature_dim = 256                              │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           │                                     │
│                           ▼                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ MLP Head                                                │   │
│  │                                                         │   │
│  │  features (256) + OBB params (9) = 265                 │   │
│  │  Linear(265, 128) → ReLU                               │   │
│  │  Linear(128, 128) → ReLU                               │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           │                                     │
│               ┌───────────┴───────────┐                        │
│               ▼                       ▼                        │
│  ┌─────────────────────┐  ┌─────────────────────┐              │
│  │ Actor (Policy)      │  │ Critic (Value)      │              │
│  │                     │  │                     │              │
│  │ mean = Linear(9)    │  │ V(s) = Linear(1)   │              │
│  │ log_std = param     │  │                     │              │
│  │                     │  │                     │              │
│  │ π(a|s) = N(mean,σ²) │  │ Estime la valeur   │              │
│  └─────────────────────┘  └─────────────────────┘              │
│                                                                 │
│  Sortie: action (9,) = [Δcx, Δcy, Δcz, Δex, Δey, Δez, Δrx, Δry, Δrz]  │
│                        translation   scale      rotation       │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

### Espace d'Action (9D)

| Dimension | Paramètre                | Description     | Scale |
| --------- | ------------------------ | --------------- | ----- |
| 0-2       | Translation (cx, cy, cz) | Centre de l'OBB | 0.05  |
| 3-5       | Scale (ex, ey, ez)       | Demi-dimensions | 0.02  |
| 6-8       | Rotation (rx, ry, rz)    | Angles d'Euler  | 0.02  |

### Observation

```python
observation = {
    'silhouettes': np.array((6, 64, 64)),  # 6 vues binaires
    'obb_params': np.array((9,))           # [center, extents, rotation]
}
```

### Algorithme : PPO (Proximal Policy Optimization)

```
Pour chaque itération:
    1. Collecter N steps avec la politique actuelle π_old
    2. Calculer les avantages avec GAE (Generalized Advantage Estimation)
    3. Pour K époques:
        a. Calculer le ratio r = π(a|s) / π_old(a|s)
        b. Clipper: r_clip = clip(r, 1-ε, 1+ε)
        c. Loss = -min(r·A, r_clip·A) + c1·L_value + c2·L_entropy
        d. Gradient descent
```

### Hyperparamètres N1 (Optimisés)

```python
@dataclass
class HyperParams:
    # PPO
    lr: float = 1e-4              # Learning rate (réduit pour stabilité)
    gamma: float = 0.99           # Discount factor
    gae_lambda: float = 0.95      # GAE lambda
    clip_epsilon: float = 0.2     # PPO clip

    # Stabilité
    max_grad_norm: float = 0.5    # Gradient clipping
    patience: int = 10            # Épisodes sans amélioration avant LR decay
    lr_decay_factor: float = 0.5  # Facteur de réduction du LR

    # Action scales
    action_scale_translation: float = 0.05
    action_scale_scale: float = 0.02
    log_std_init: float = -3.0    # Exploration réduite
```

### Mécanismes de Stabilisation

1. **Best Model Tracking** : Sauvegarde le meilleur modèle (coverage max)
2. **LR Decay** : Réduit le LR si pas d'amélioration pendant `patience` épisodes
3. **Restore Best** : Restaure le meilleur modèle si la coverage chute de >20%

---

## Agent N2 - Sculptor

### Objectif

N2 apprend à **sculpter** le Visual Hull pour obtenir la forme finale :

- ✅ **Retirer** les voxels excédentaires (background)
- ❌ **Ne jamais retirer** les voxels de l'objet (GT)

### Concept Clé : Visual Hull

Le Visual Hull est l'intersection de toutes les silhouettes rétro-projetées :

```
                    Silhouette Front          Silhouette Left
                         │                         │
                         ▼                         ▼
                    ┌─────────┐               ┌─────────┐
                    │ ███████ │               │   ███   │
                    │ ███████ │               │   ███   │
                    │ ███████ │               │   ███   │
                    └─────────┘               └─────────┘
                         │                         │
                         │   Rétro-projection      │
                         ▼                         ▼
                    ┌─────────────────────────────────┐
                    │                                 │
                    │    Visual Hull = Intersection   │
                    │    de toutes les projections    │
                    │                                 │
                    └─────────────────────────────────┘
```

**Propriété fondamentale** : `Visual Hull ⊇ Ground Truth`

Cela signifie que le VH contient toujours 100% de l'objet GT. N2 doit seulement **enlever** l'excès.

### Architecture Neurale

```
┌────────────────────────────────────────────────────────────────┐
│                      N2Policy (Actor-Critic)                    │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Entrées:                                                       │
│  - Voxels actuels (32³ ou 64³)                                 │
│  - Boundary mask (voxels de bordure)                           │
│  - Silhouettes (6, 64, 64)                                     │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 3D CNN Encoder                                          │   │
│  │                                                         │   │
│  │  Conv3d(2, 16, 3) → ReLU    # (voxels, boundary_mask)  │   │
│  │  Conv3d(16, 32, 3) → ReLU                              │   │
│  │  Conv3d(32, 64, 3) → ReLU                              │   │
│  │  AdaptiveAvgPool3d(2,2,2)                              │   │
│  │                                                         │   │
│  │  Output: 512 features                                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           │                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 2D CNN Encoder (silhouettes)                            │   │
│  │                                                         │   │
│  │  Conv2d(6, 16, 3) → ReLU                               │   │
│  │  Conv2d(16, 32, 3) → ReLU                              │   │
│  │  AdaptiveAvgPool2d(4,4)                                │   │
│  │                                                         │   │
│  │  Output: 512 features                                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           │                                     │
│               ┌───────────┴───────────┐                        │
│               ▼                       ▼                        │
│  ┌─────────────────────┐  ┌─────────────────────┐              │
│  │ Actor               │  │ Critic              │              │
│  │                     │  │                     │              │
│  │ Categorical over    │  │ V(s) = Linear(1)   │              │
│  │ valid_voxels        │  │                     │              │
│  └─────────────────────┘  └─────────────────────┘              │
│                                                                 │
│  Sortie: indices des voxels à sculpter (8 actions/step)       │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

### Smart Masking (Boundary Only)

Au lieu d'agir sur les 262,144 voxels, N2 ne peut agir que sur les **voxels de bordure** (~1000-5000 voxels) :

```python
def compute_boundary_mask(voxels, silhouettes):
    """
    Trouve les voxels à la frontière entre objet et background.

    Un voxel est sur la bordure si:
    1. Il est actuellement actif (voxel = 1)
    2. Au moins un de ses voisins est inactif
    3. Sa projection est sur le bord d'une silhouette
    """
    # Dilation - Erosion = Boundary
    dilated = binary_dilation(voxels)
    eroded = binary_erosion(voxels)
    boundary = dilated & ~eroded

    return boundary
```

### Coarse-to-Fine (C2F)

N2 utilise un scheduler qui augmente progressivement la résolution :

```
┌───────────────────────────────────────────────────────────────┐
│                    Coarse-to-Fine Schedule                     │
├───────────────────────────────────────────────────────────────┤
│                                                                │
│  Phase 1: 16³ résolution                                       │
│           ↓ (quand IoU > 0.6)                                 │
│  Phase 2: 32³ résolution                                       │
│           ↓ (quand IoU > 0.7)                                 │
│  Phase 3: 64³ résolution finale                               │
│                                                                │
└───────────────────────────────────────────────────────────────┘
```

### Espace d'Action

```python
action_space = MultiDiscrete([max_valid_voxels] * actions_per_step)
# Exemple: 8 voxels sculptés par step
```

---

## Visual Hull

### Calcul du Visual Hull

```python
def compute_visual_hull(silhouettes, resolution=64):
    """
    Calcule le Visual Hull depuis 6 silhouettes orthographiques.

    Convention des axes (IMPORTANTE !):
    - front/back:  axis=2 (projection sur XY)
    - left/right:  axis=0 (projection sur YZ)
    - top/bottom:  axis=1 (projection sur XZ)

    Les flips sont appliqués pour correspondre au dataset.
    """
    visual_hull = ones(resolution, resolution, resolution)

    for view_name, sil in silhouettes.items():
        # Annuler les flips appliqués lors de la génération
        if view_name == 'back':
            sil = flip(sil, axis=1)  # flip horizontal
        elif view_name == 'right':
            sil = flip(sil, axis=1)
        elif view_name == 'bottom':
            sil = flip(sil, axis=0)  # flip vertical

        # Rétro-projection (extrusion le long de l'axe)
        back_proj = extrude_along_axis(sil, project_axis[view_name])

        # Intersection
        visual_hull = visual_hull * (back_proj > 0.5)

    return visual_hull
```

### Métriques du Visual Hull

| Métrique     | Description                  | Valeur Attendue |
| ------------ | ---------------------------- | --------------- |
| **Coverage** | % du GT contenu dans le VH   | 100%            |
| **IoU**      | Intersection / Union         | 20-50%          |
| **Excess**   | Voxels VH qui ne sont pas GT | Variable        |
| **Missing**  | Voxels GT absents du VH      | 0               |

**Si Missing > 0** : Il y a un problème d'alignement des axes !

---

## Fonctions de Reward

### N1 Reward : Coverage + Penalty

```python
def compute_n1_reward(gt_silhouettes, obb_projections):
    """
    Reward N1 = Coverage_bonus × coverage - Lambda_safety × P_out²

    où:
    - coverage = intersection(GT, OBB) / area(GT)
    - P_out = area(OBB hors GT) / area(OBB)
    """
    coverage_scores = []
    p_out_scores = []

    for view in range(6):
        gt = gt_silhouettes[view] > 0.5
        proj = obb_projections[view] > 0.5

        # Coverage: combien du GT est couvert par l'OBB
        intersection = (gt & proj).sum()
        coverage = intersection / gt.sum()

        # P_out: combien de l'OBB dépasse du GT
        outside = (proj & ~gt).sum()
        p_out = outside / proj.sum()

        coverage_scores.append(coverage)
        p_out_scores.append(p_out)

    avg_coverage = mean(coverage_scores)
    avg_p_out = mean(p_out_scores)

    # Reward final
    reward = COVERAGE_BONUS * avg_coverage - LAMBDA_SAFETY * (avg_p_out ** 2)

    return reward * 100  # Scale for PPO
```

### N2 Reward : Carve Correct vs Incorrect

```python
def compute_n2_reward(carved_voxels, gt_voxels):
    """
    Reward N2:
    - +1.0 pour chaque voxel background correctement sculpté
    - -5.0 pour chaque voxel GT incorrectement sculpté (CRITIQUE!)
    - -0.1 pour les actions no-op
    """
    reward = 0

    for voxel in carved_voxels:
        if voxel in background:  # VH - GT
            reward += 1.0    # Correct!
        else:  # voxel in GT
            reward -= 5.0    # ERREUR! Pénalité forte

    return reward
```

---

## Problèmes Connus et Solutions

### Problème 1 : Dégradation de N1 pendant l'entraînement

**Symptôme** : La coverage chute brutalement après de bonnes performances.

**Cause** : Learning rate trop élevé, instabilité du gradient.

**Solution** :

```python
# Paramètres stabilisés
lr = 1e-4                    # Réduit de 3e-4
patience = 10                # Épisodes avant LR decay
restore_best_threshold = 0.2  # Restaure si drop > 20%
```

### Problème 2 : IoU faible pour N2

**Symptôme** : IoU stagne autour de 10-20%.

**Causes possibles** :

1. Visual Hull mal aligné (corrigé ✓)
2. Pas assez d'épisodes
3. Reward trop pénalisante

**Solution proposée** :

```python
# Augmenter les timesteps
python scripts/train_n2.py --timesteps 50000

# Ou ajuster la reward
reward_correct_carve = 1.0
reward_incorrect_carve = -2.0  # Réduire de -5.0
```

### Problème 3 : Visual Hull ne contient pas le GT

**Symptôme** : `Missing > 0` dans le diagnostic.

**Cause** : Convention d'axes différente entre dataset et Visual Hull.

**Solution** : Appliquer les flips inverses avant rétro-projection (corrigé ✓).

---

## Commandes Utiles

```bash
# Entraîner N1 (stabilisé)
python scripts/train_n1_direct.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 15000 --output_dir outputs/n1_stable

# Diagnostiquer le Visual Hull
python debug_visual_hull.py

# Entraîner N2 AVEC sortie de N1 (recommandé)
# N2 utilise: silhouettes réelles + OBB prédit par N1
python scripts/train_n2_with_n1.py \
    --n1_checkpoint outputs/n1_stable/n1_final.pt \
    --data_dir D:/TAWRA_Dataset_V2 \
    --timesteps 50000 \
    --output_dir outputs/n2_with_n1

# Visualiser les résultats N1
python show_n1_results.py --checkpoint outputs/n1_stable/n1_final.pt --n_samples 3

# Visualiser le pipeline complet N1+N2 sur données RÉELLES
python visualize_n2_real.py \
    --n1_checkpoint outputs/n1_stable/n1_final.pt \
    --n2_checkpoint outputs/n2_with_n1/n2_best.pt \
    --data_dir D:/TAWRA_Dataset_V2 \
    --n_samples 5
```

---

## Résultats Actuels

| Agent | Métrique      | Valeur | Statut         |
| ----- | ------------- | ------ | -------------- |
| N1    | Best Coverage | 100%   | ✅ Excellent   |
| N1    | Avg Coverage  | 95.2%  | ✅ Stable      |
| N2    | Final IoU     | 14%    | ⚠️ À améliorer |
| VH    | Coverage      | 100%   | ✅ Aligné      |
| VH    | Missing       | 0      | ✅ Correct     |

---

## Références

- **PPO** : Schulman et al., "Proximal Policy Optimization Algorithms", 2017
- **Visual Hull** : Laurentini, "The Visual Hull Concept for Silhouette-Based Image Understanding", 1994
- **ABC Dataset** : Koch et al., "ABC: A Big CAD Model Dataset For Geometric Deep Learning", 2019
