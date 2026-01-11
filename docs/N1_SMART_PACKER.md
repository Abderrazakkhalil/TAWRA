# N1 Smart Packer : Documentation Technique Complète

> **Agent de Reinforcement Learning pour la prédiction d'Oriented Bounding Box (OBB)**

---

## 📋 Table des Matières

1. [Vue d'Ensemble](#1-vue-densemble)
2. [Objectif de l'Agent N1](#2-objectif-de-lagent-n1)
3. [Architecture du Réseau de Politique](#3-architecture-du-réseau-de-politique)
4. [Algorithme PPO (Proximal Policy Optimization)](#4-algorithme-ppo-proximal-policy-optimization)
5. [Fonction de Récompense](#5-fonction-de-récompense)
6. [Espace d'Actions et d'Observations](#6-espace-dactions-et-dobservations)
7. [Hyperparamètres](#7-hyperparamètres)
8. [Entraînement](#8-entraînement)
9. [Résultats](#9-résultats)
10. [Justifications Techniques](#10-justifications-techniques)

---

## 1. Vue d'Ensemble

### Qu'est-ce que N1 ?

**N1 (Smart Packer)** est le premier agent dans le pipeline TAWRA. Son rôle est de prédire une **Oriented Bounding Box (OBB)** qui englobe parfaitement l'objet 3D à partir de 6 silhouettes 2D.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PIPELINE TAWRA                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   6 Silhouettes           N1 Smart Packer              N2 Sculptor          │
│   ┌─────────┐            ┌─────────────┐            ┌─────────────┐        │
│   │ ▓▓▓▓▓▓▓ │            │             │            │             │        │
│   │ ▓▓▓▓▓▓▓ │ ─────────► │  OBB (9D)   │ ─────────► │   Voxels    │        │
│   │ ▓▓▓▓▓▓▓ │            │  Prédiction │            │   Sculptés  │        │
│   └─────────┘            └─────────────┘            └─────────────┘        │
│                                 │                                           │
│                                 ▼                                           │
│                          ┌───────────────┐                                  │
│                          │ center (3D)   │                                  │
│                          │ extents (3D)  │                                  │
│                          │ rotation (3D) │                                  │
│                          │ = 9 paramètres│                                  │
│                          └───────────────┘                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Pourquoi un OBB ?

| Approche | Avantages | Inconvénients |
|----------|-----------|---------------|
| **AABB** (Axis-Aligned) | Simple | Inefficace pour objets tournés |
| **OBB** (Oriented) ✓ | Adapté à l'orientation | 9 paramètres à optimiser |
| **Convex Hull** | Précis | Trop complexe, non-paramétrique |

L'OBB réduit l'espace de recherche pour N2 de **~50%** en éliminant l'espace vide autour de l'objet.

---

## 2. Objectif de l'Agent N1

### Contrainte Dure : Containment (Couverture)

> **L'OBB DOIT contenir 100% de l'objet**

C'est une contrainte NON-NÉGOCIABLE. Si l'OBB ne couvre pas l'objet, N2 ne pourra jamais reconstruire les parties manquantes.

### Objectif Souple : Minimisation du Volume

Une fois la couverture garantie (>95%), l'agent cherche à **minimiser le volume** de l'OBB pour réduire le travail de N2.

```
┌────────────────────────────────────────────────────────────────────────┐
│                    HIÉRARCHIE DES OBJECTIFS                            │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   PRIORITÉ 1 (OBLIGATOIRE):                                            │
│   ┌─────────────────────────────────────────────────────────────┐     │
│   │  Coverage ≥ 95%                                              │     │
│   │  (L'OBB couvre au moins 95% des pixels de l'objet)          │     │
│   └─────────────────────────────────────────────────────────────┘     │
│                                                                        │
│   PRIORITÉ 2 (OPTIMISATION):                                           │
│   ┌─────────────────────────────────────────────────────────────┐     │
│   │  Minimiser V_box / V_max                                     │     │
│   │  (Volume de l'OBB par rapport au volume maximum)             │     │
│   └─────────────────────────────────────────────────────────────┘     │
│                                                                        │
│   PRIORITÉ 3 (RÉGULARISATION):                                         │
│   ┌─────────────────────────────────────────────────────────────┐     │
│   │  Éviter les boîtes trop allongées (aspect ratio)             │     │
│   └─────────────────────────────────────────────────────────────┘     │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Architecture du Réseau de Politique

### Vue d'Ensemble

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    N1 POLICY NETWORK                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ENTRÉES:                                                               │
│  ┌───────────────┐     ┌───────────────┐                               │
│  │ 6 Silhouettes │     │  OBB Params   │                               │
│  │ (6, 64, 64)   │     │    (9,)       │                               │
│  └───────┬───────┘     └───────┬───────┘                               │
│          │                     │                                        │
│          ▼                     ▼                                        │
│  ┌───────────────┐     ┌───────────────┐                               │
│  │  CNN Encoder  │     │  MLP Encoder  │                               │
│  │  (4 layers)   │     │  (64 units)   │                               │
│  └───────┬───────┘     └───────┬───────┘                               │
│          │                     │                                        │
│          └─────────┬───────────┘                                        │
│                    ▼                                                    │
│            ┌───────────────┐                                            │
│            │   Backbone    │                                            │
│            │  (128 units)  │                                            │
│            └───────┬───────┘                                            │
│                    │                                                    │
│          ┌─────────┴─────────┐                                          │
│          ▼                   ▼                                          │
│  ┌───────────────┐   ┌───────────────┐                                 │
│  │    Actor      │   │    Critic     │                                 │
│  │  (μ, σ) × 9   │   │   V(s) × 1    │                                 │
│  └───────────────┘   └───────────────┘                                 │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Détail des Composants

#### 3.1 Encodeur de Silhouettes (CNN)

```python
self.conv = nn.Sequential(
    nn.Conv2d(6, 32, 3, stride=2, padding=1),   # (6, 64, 64) → (32, 32, 32)
    nn.ReLU(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1),  # (32, 32, 32) → (64, 16, 16)
    nn.ReLU(),
    nn.Conv2d(64, 128, 3, stride=2, padding=1), # (64, 16, 16) → (128, 8, 8)
    nn.ReLU(),
    nn.Conv2d(128, 256, 3, stride=2, padding=1),# (128, 8, 8) → (256, 4, 4)
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((2, 2))                # (256, 4, 4) → (256, 2, 2)
)
# Output: 256 × 4 = 1024 features → Linear → 256 features
```

**Pourquoi 4 couches Conv ?**
- Champ réceptif progressif : 3×3 → 7×7 → 15×15 → 31×31
- Capture des détails fins ET de la structure globale
- Grid search a montré que 4 layers > 3 layers

#### 3.2 Encodeur OBB (MLP)

```python
self.obb_encoder = nn.Sequential(
    nn.Linear(9, 64),      # 9 params OBB → 64 features
    nn.LayerNorm(64),
    nn.ReLU()
)
```

Encode l'état actuel de l'OBB (centre, extents, rotation).

#### 3.3 Backbone

```python
self.backbone = nn.Sequential(
    nn.Linear(256 + 64, 128),  # Concat silhouettes + OBB
    nn.LayerNorm(128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.LayerNorm(128),
    nn.ReLU()
)
```

Fusionne les features visuelles et l'état OBB.

#### 3.4 Têtes Actor-Critic

```python
# Actor : prédit la moyenne des actions
self.actor_mean = nn.Linear(128, 9)  # 9 dimensions d'action

# Log std : paramètre appris (exploration)
self.actor_log_std = nn.Parameter(torch.tensor([-3.0] * 9))

# Critic : estime la valeur de l'état
self.critic = nn.Linear(128, 1)
```

---

## 4. Algorithme PPO (Proximal Policy Optimization)

### Pourquoi PPO ?

| Algorithme | Avantages | Inconvénients |
|------------|-----------|---------------|
| **DQN** | Simple | Actions discrètes uniquement |
| **A3C** | Parallélisable | Instable, variance élevée |
| **DDPG** | Actions continues | Off-policy, instable |
| **SAC** | Exploration auto | Complexe, 2 Q-networks |
| **PPO** ✓ | Stable, simple, efficace | Légèrement moins sample-efficient |

**PPO** est l'algorithme standard pour les problèmes à actions continues en robotique et contrôle.

### Formulation Mathématique

#### 4.1 Objectif PPO (Clipped)

$$L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$

Où :
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ : ratio de probabilité
- $\hat{A}_t$ : avantage estimé (GAE)
- $\epsilon = 0.2$ : paramètre de clipping

#### 4.2 Generalized Advantage Estimation (GAE)

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

Où $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ est l'erreur TD.

#### 4.3 Perte Totale

$$L = L^{CLIP} + c_1 L^{VF} - c_2 H[\pi]$$

- $L^{VF} = (V_\theta(s) - V_{target})^2$ : perte du Critic
- $H[\pi]$ : entropie (encourage l'exploration)
- $c_1 = 0.5$, $c_2 = 0.01$

### Implémentation

```python
class PPOTrainer:
    def update(self, buffer):
        # Normaliser les avantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        for _ in range(self.hp.n_epochs):  # 4 epochs
            for batch in batches:
                # Calculer le ratio
                log_probs, entropy, values = policy.evaluate_actions(...)
                ratio = torch.exp(log_probs - old_log_probs)
                
                # Clipped surrogate loss
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1-ε, 1+ε) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = 0.5 * (values - returns).pow(2).mean()
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total
                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss
                
                # Backprop avec gradient clipping
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
```

---

## 5. Fonction de Récompense

### Formule Principale

$$R_{N1} = R_{fit} + R_{volume} + R_{aspect}$$

### 5.1 Récompense de Couverture (R_fit)

$$R_{fit} = \text{bonus}_{coverage} \times \text{coverage} - \lambda_{safety} \times P_{out}^2$$

| Variable | Définition | Valeur par défaut |
|----------|------------|-------------------|
| $coverage$ | Ratio pixels couverts / pixels objet | - |
| $P_{out}$ | Ratio pixels NON couverts | - |
| $\lambda_{safety}$ | Poids de la pénalité | 2.0 |
| $\text{bonus}_{coverage}$ | Bonus pour couverture | 1.0 |

**Exemples de calcul :**

| Coverage | P_out | R_fit |
|----------|-------|-------|
| 100% | 0.00 | 1.0 × 1.0 - 2.0 × 0 = **1.0** |
| 95% | 0.05 | 1.0 × 0.95 - 2.0 × 0.0025 = **0.945** |
| 80% | 0.20 | 1.0 × 0.80 - 2.0 × 0.04 = **0.72** |
| 50% | 0.50 | 1.0 × 0.50 - 2.0 × 0.25 = **0.0** |
| 0% | 1.00 | 1.0 × 0.0 - 2.0 × 1.0 = **-2.0** |

**Pourquoi quadratique ?**
- Petites violations (5%) : pénalité faible → exploration permise
- Grandes violations (50%) : pénalité sévère → découragé
- Gradient lisse vers la solution optimale

### 5.2 Récompense de Volume (R_volume)

$$R_{volume} = \left(1 - \left(\frac{V_{box}}{V_{max}}\right)^{0.5}\right) \times \text{gate}$$

| Variable | Définition |
|----------|------------|
| $V_{box}$ | Volume actuel de l'OBB |
| $V_{max}$ | Volume maximum de référence |
| $\text{gate}$ | 1 si $P_{out} < 0.05$, sinon 0 |

**Le gate est CRITIQUE** : la récompense de volume n'est activée QUE si la couverture est satisfaite (>95%). Cela garantit que l'agent ne sacrifie pas la couverture pour minimiser le volume.

### 5.3 Régularisation d'Aspect (R_aspect)

$$R_{aspect} = -w_{aspect} \times \text{Var}(\text{dims}_{normalisées})$$

Pénalise les boîtes très allongées (ratio d'aspect extrême).

### Visualisation de la Récompense

```
      R_fit
        │
    1.0 ┤ ━━━━━━━━━━╸  ← Coverage = 100%
        │           ╲
    0.5 ┤            ╲
        │             ╲
    0.0 ┤──────────────┼────────── P_out
        │              ╲
   -0.5 ┤               ╲
        │                ╲
   -1.0 ┤                 ╲
        │                  ╲
   -2.0 ┤                   ╲  ← Coverage = 0%
        └────┬────┬────┬────┬────
            0.0  0.25 0.5 0.75 1.0
                    P_out
```

---

## 6. Espace d'Actions et d'Observations

### 6.1 Espace d'Observations

| Composant | Shape | Description |
|-----------|-------|-------------|
| Silhouettes | (6, 64, 64) | 6 vues binaires, résolution 64×64 |
| OBB params | (9,) | État actuel de l'OBB |

**OBB params :**
```
[cx, cy, cz, ex, ey, ez, rx, ry, rz]
  └──────┘   └──────┘   └──────┘
   Centre     Extents   Rotation
   (3D)        (3D)      (3D)
```

### 6.2 Espace d'Actions

L'agent prédit des **deltas** (modifications) sur l'OBB :

| Index | Action | Scale | Range après tanh |
|-------|--------|-------|------------------|
| 0-2 | $\Delta$ centre (x, y, z) | 0.05 | [-0.05, +0.05] |
| 3-5 | $\Delta$ extents (w, h, d) | 0.02 | [-0.02, +0.02] |
| 6-8 | $\Delta$ rotation (rx, ry, rz) | 0.02 | [-0.02, +0.02] rad |

**Politique stochastique :**

$$a \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s))$$

L'action est échantillonnée d'une distribution normale, puis passée par tanh et mise à l'échelle.

### 6.3 Dynamique de l'Environnement

```python
def step(self, action):
    # Appliquer les deltas
    self.center = clip(self.center + action[:3], 0.05, 0.95)
    self.extents = clip(self.extents + action[3:6], 0.05, 0.50)
    self.rotation = clip(self.rotation + action[6:9], -π/4, +π/4)
    
    # Calculer la récompense
    reward = compute_reward(self.silhouettes, self.obb)
    
    # Épisode terminé après max_steps
    done = self.step_count >= self.max_steps
    
    return obs, reward, done, info
```

---

## 7. Hyperparamètres

### Configuration Optimale (Config 7)

Ces hyperparamètres ont été trouvés par **grid search** sur 16 configurations :

```python
@dataclass
class HyperParams:
    # Réseau
    feature_dim: int = 256
    hidden_dim: int = 128
    
    # PPO
    lr: float = 1e-4          # Learning rate (réduit pour stabilité)
    lr_min: float = 1e-5      # LR minimum après decay
    gamma: float = 0.99       # Discount factor
    gae_lambda: float = 0.95  # GAE lambda
    clip_epsilon: float = 0.2 # PPO clip
    vf_coef: float = 0.5      # Value function coefficient
    ent_coef: float = 0.01    # Entropy coefficient
    max_grad_norm: float = 0.5 # Gradient clipping
    n_epochs: int = 4         # PPO epochs per update
    batch_size: int = 64
    
    # Échelles d'action
    action_scale_translation: float = 0.05
    action_scale_scale: float = 0.02
    action_scale_rotation: float = 0.02
    log_std_init: float = -3.0  # Faible exploration
    
    # Environnement
    max_steps: int = 50
    
    # Récompense
    coverage_bonus: float = 1.0
    lambda_safety: float = 2.0
    
    # Stabilité
    patience: int = 10        # Épisodes sans amélioration avant LR decay
    lr_decay_factor: float = 0.5
```

### Justification des Choix Clés

| Paramètre | Valeur | Pourquoi ? |
|-----------|--------|------------|
| `lr = 1e-4` | Réduit | Évite le collapse observé avec 3e-4 |
| `log_std_init = -3.0` | Très bas | Faible exploration → stabilité |
| `action_scale_* = 0.02-0.05` | Petits | Mouvements fins, pas de sauts brusques |
| `n_epochs = 4` | Standard | Suffisant pour convergence PPO |
| `clip_epsilon = 0.2` | Standard | Équilibre exploration/exploitation |

---

## 8. Entraînement

### 8.1 Procédure

```bash
python scripts/training/train_n1.py \
    --data_dir data/processed \
    --output_dir outputs/n1_training \
    --timesteps 30000 \
    --device cuda
```

### 8.2 Boucle d'Entraînement

```
┌─────────────────────────────────────────────────────────────────┐
│                  BOUCLE D'ENTRAÎNEMENT N1                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Pour chaque batch d'assets :                                   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 1. Charger silhouettes + voxels                         │   │
│  │ 2. Initialiser OBB depuis AABB des voxels               │   │
│  │                                                         │   │
│  │ Pour 50 steps (max_steps) :                             │   │
│  │   ┌─────────────────────────────────────────────────┐   │   │
│  │   │ a. Policy prédit action = Δ(center, extent, rot)│   │   │
│  │   │ b. Appliquer action → nouvel OBB                │   │   │
│  │   │ c. Projeter OBB sur 6 vues                      │   │   │
│  │   │ d. Calculer coverage + reward                   │   │   │
│  │   │ e. Stocker (s, a, r, s') dans buffer            │   │   │
│  │   └─────────────────────────────────────────────────┘   │   │
│  │                                                         │   │
│  │ 3. Calculer GAE advantages                              │   │
│  │ 4. PPO update (4 epochs)                                │   │
│  │ 5. Sauvegarder si meilleur modèle                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  Mécanismes de stabilité :                                      │
│  - LR decay si pas d'amélioration pendant 10 épisodes           │
│  - Restore best model si dégradation > 20%                      │
│  - Gradient clipping à 0.5                                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 8.3 Métriques à Surveiller

| Métrique | Cible | Signification |
|----------|-------|---------------|
| `coverage` | > 95% | Ratio de l'objet couvert |
| `p_out` | < 5% | Ratio de pixels non couverts |
| `reward` | > 90 | Récompense par step |
| `loss` | Décroissant | Perte PPO |
| `best_coverage` | > 98% | Meilleur modèle sauvegardé |

### 8.4 Courbe d'Apprentissage Typique

```
Coverage (%)
100 ┤                              ━━━━━━━━━━━━ Target: 98%+
    │                         ╱
 90 ┤                    ╱───╱
    │               ╱───╱
 80 ┤          ╱───╱
    │     ╱───╱
 70 ┤╱───╱
    │
 60 ┤
    └────┬────┬────┬────┬────┬────┬────
        0   5K  10K  15K  20K  25K  30K
                    Steps
```

---

## 9. Résultats

### 9.1 Performance Finale

| Métrique | Valeur Obtenue | Objectif |
|----------|----------------|----------|
| **Coverage** | 98.6% | > 95% ✓ |
| **Volume Ratio** | ~35% | < 50% ✓ |
| **Temps d'inférence** | 8ms (GPU) | < 50ms ✓ |

### 9.2 Comparaison avec Baseline

| Méthode | Coverage | Volume | Temps |
|---------|----------|--------|-------|
| AABB (baseline) | 100% | 65% | 1ms |
| OBB analytique | 95% | 45% | 5ms |
| **N1 (PPO)** ✓ | **98.6%** | **35%** | **8ms** |

### 9.3 Exemples Visuels

```
    SILHOUETTES INPUT         OBB PRÉDIT          PROJECTION
    
    ┌───────────────┐        ╔═══════════╗        ┌───────────────┐
    │   ███████     │        ║           ║        │ ┌───────────┐ │
    │  █████████    │   →    ║   OBB     ║   →    │ │  █████████│ │
    │ ███████████   │        ║ orienté   ║        │ │███████████│ │
    │  █████████    │        ║           ║        │ │ █████████ │ │
    │   ███████     │        ╚═══════════╝        │ └───────────┘ │
    └───────────────┘                             └───────────────┘
    
    Coverage = 98.6%    (OBB couvre presque tout l'objet)
```

---

## 10. Justifications Techniques

### 10.1 Pourquoi pas Curriculum Learning ?

**Problème observé :** Lors des transitions entre phases (A→B→C), le modèle "oubliait" les compétences des phases précédentes (catastrophic forgetting).

**Solution :** Entraînement direct avec les 9 dimensions, mais avec :
- Actions très petites (scales = 0.02-0.05)
- LR faible (1e-4)
- Exploration minimale (log_std = -3.0)

### 10.2 Pourquoi R_fit quadratique plutôt que linéaire ?

| Type de pénalité | Comportement |
|------------------|--------------|
| **Linéaire** | Toutes les violations sont égales |
| **Quadratique** ✓ | Petites violations tolérées, grandes pénalisées |

La pénalité quadratique crée un "sweet spot" où l'agent peut explorer légèrement au-delà de la couverture parfaite sans être trop pénalisé.

### 10.3 Pourquoi PPO et pas SAC ?

| Critère | PPO | SAC |
|---------|-----|-----|
| Stabilité | ✓✓✓ | ✓✓ |
| Sample efficiency | ✓✓ | ✓✓✓ |
| Hyperparamètres | Peu | Beaucoup |
| Debug | Facile | Difficile |

Pour un problème relativement simple (9D), PPO est suffisant et plus stable.

### 10.4 Pourquoi 50 steps par épisode ?

- **Trop peu (10)** : L'agent n'a pas le temps de converger
- **Trop (100)** : Gaspillage de compute, actions inutiles
- **50** : Équilibre optimal trouvé empiriquement

---

## Fichiers de Référence

| Fichier | Description |
|---------|-------------|
| [scripts/training/train_n1.py](../scripts/training/train_n1.py) | Script d'entraînement principal |
| [core/rewards.py](../core/rewards.py) | Fonctions de récompense |
| [checkpoints/release/n1_best.pt](../checkpoints/release/n1_best.pt) | Meilleur modèle entraîné |

---

## Références

1. **PPO Paper** : Schulman et al., "Proximal Policy Optimization Algorithms", 2017
2. **GAE Paper** : Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", 2015
3. **Actor-Critic** : Konda & Tsitsiklis, "Actor-Critic Algorithms", 1999

---

## Auteur

**TAWRA Team** - Décembre 2025 / Janvier 2026

---
