# N2 Sculptor : Évolution et Découverte du Problème de "Triche"

> **Post-Mortem Technique : Comment un agent "parfait" s'est avéré inutilisable**

---

## 📋 Table des Matières

1. [Introduction](#1-introduction)
2. [Première Approche : Weighted Reward](#2-première-approche--weighted-reward)
3. [Résultats Initiaux "Spectaculaires"](#3-résultats-initiaux-spectaculaires)
4. [La Découverte : L'Agent Triche](#4-la-découverte--lagent-triche)
5. [Analyse Technique du Problème](#5-analyse-technique-du-problème)
6. [La Solution : Privileged Learning](#6-la-solution--privileged-learning)
7. [Leçons Apprises](#7-leçons-apprises)

---

## 1. Introduction

### Le Défi N2

L'agent **N2 Sculptor** a pour mission de sculpter le Visual Hull (VH) pour retrouver la forme 3D réelle de l'objet. Le problème est fondamentalement difficile :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         LE DÉFI N2                                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   VISUAL HULL                    GROUND TRUTH                           │
│   (Input)                        (Target)                               │
│                                                                         │
│   ┌───────────────┐              ┌───────────────┐                     │
│   │███████████████│              │ ███████████   │                     │
│   │███████████████│     →        │████       ████│  ← Cavité !         │
│   │███████████████│  Sculptor    │████       ████│                     │
│   │███████████████│              │ ███████████   │                     │
│   └───────────────┘              └───────────────┘                     │
│                                                                         │
│   Le VH est TOUJOURS ≥ GT (contient les cavités comme remplies)        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Paradoxe Visual Hull

Le Visual Hull a une propriété mathématique importante :

$$\mathcal{V}_{GT} \subseteq \mathcal{V}_{VH}$$

Tout voxel GT est dans le VH, mais le VH contient aussi des voxels **excès** (cavités remplies). L'agent doit apprendre à distinguer :
- **Excès** (à sculpter) : $\mathcal{V}_{excess} = \mathcal{V}_{VH} \setminus \mathcal{V}_{GT}$
- **Objet** (à préserver) : $\mathcal{V}_{GT}$

---

## 2. Première Approche : Weighted Reward

### Architecture Dense Reward

Notre première implémentation utilisait un système de **récompense pondérée** (Weighted Reward) :

```python
@dataclass
class Config:
    """Hyperparameters for N2 training."""
    
    # Dense Reward Weights
    reward_correct_carve: float = 1.0     # +1.0 pour sculpter excès
    reward_surface_bonus: float = 0.5     # +0.5 bonus surface
    penalty_wrong_carve: float = 10.0     # -10.0 pour sculpter GT (CRITIQUE)
    penalty_noop: float = 0.1             # -0.1 action inutile
    iou_bonus_scale: float = 50.0         # Bonus amélioration IoU
    completion_bonus: float = 100.0       # Bonus fin réussie
```

### Formule de Récompense (Equation 5)

$$R_{step} = \sum_{k=1}^{K} \left[ w_{correct} \cdot \mathbb{1}_{excess}(v_k) - w_{wrong} \cdot \mathbb{1}_{GT}(v_k) + w_{surface} \cdot S(v_k) \right] + \lambda_{IoU} \cdot \Delta_{IoU}$$

Où :
- $K$ = nombre de voxels sculptés par step
- $\mathbb{1}_{excess}(v)$ = 1 si voxel est excès, 0 sinon
- $\mathbb{1}_{GT}(v)$ = 1 si voxel est GT, 0 sinon
- $S(v)$ = score de surface (distance transform)
- $\Delta_{IoU}$ = amélioration IoU

### Boundary Masking

Pour réduire l'espace d'actions (de $32^3 = 32768$ à ~1000 voxels), on utilisait un **boundary mask** :

```python
def _update_boundary_mask(self):
    """Compute mask of valid action locations."""
    filled = self.current_state > 0.5
    
    # Find excess voxels (VH - GT)
    excess = filled & (self.gt_voxels < 0.5)  # ← PROBLÈME ICI !
    
    # Boundary = excess voxels adjacent to empty space
    dilated_empty = F.max_pool3d(...)
    
    # Final mask: only EXCESS voxels on boundary
    self.boundary_mask = excess & dilated_empty  # ← TRICHE !
```

---

## 3. Résultats Initiaux "Spectaculaires"

### Métriques d'Entraînement

Les résultats étaient **trop beaux pour être vrais** :

```
┌──────────────────────────────────────────────────────────────────┐
│               RÉSULTATS "SPECTACULAIRES" (Archivés)              │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Métrique              Valeur          Commentaire               │
│  ─────────────────────────────────────────────────────           │
│  IoU Final             100% (1.0)      Parfait !                 │
│  Precision             100% (1.0)      Aucune erreur !           │
│  False Positives       0               Jamais de GT sculpté      │
│  Reward per Episode    1000+           Très élevé                │
│                                                                  │
│  Convergence           < 1000 steps    Ultra-rapide              │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

**Extrait des métriques réelles** (fichier d'archive) :

```json
{
  "iou": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
  "precision": [0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 1.0, 1.0],
  "reward": [607.1, 1039.0, 1040.1, 1038.2]
}
```

### Interprétation (Erronée)

À ce stade, nous pensions :
- ✅ L'agent a appris la géométrie 3D
- ✅ La récompense asymétrique fonctionne parfaitement
- ✅ Prêt pour le déploiement

**ERREUR : L'agent n'avait rien appris du tout.**

---

## 4. La Découverte : L'Agent Triche

### Le Test de Déploiement

En testant le modèle **sans accès au Ground Truth**, l'agent ne faisait plus rien :

```
┌──────────────────────────────────────────────────────────────────┐
│                    TEST DE DÉPLOIEMENT (Échec)                   │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  TRAINING (avec GT)              INFERENCE (sans GT)             │
│                                                                  │
│  IoU: 100%                       IoU: ~0%                        │
│  Actions: Précises               Actions: Aléatoires             │
│  Precision: 100%                 Precision: ~50%                 │
│                                                                  │
│  ⚠️  ÉCART CATASTROPHIQUE !                                      │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### Diagnostic du Problème

En analysant le code de l'environnement, nous avons découvert la fuite d'information :

```python
# PROBLÈME : Le boundary_mask est FILTRÉ par GT !
excess = filled & (self.gt_voxels < 0.5)  # Utilise GT !
self.boundary_mask = excess & dilated_empty
```

**L'observation de l'agent contenait implicitement le Ground Truth !**

---

## 5. Analyse Technique du Problème

### Le Mécanisme de Triche

Le problème était subtil mais fatal :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    MÉCANISME DE TRICHE                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   VISUAL HULL                     BOUNDARY MASK (Problématique)         │
│   ┌───────────────┐              ┌───────────────┐                     │
│   │███████████████│              │               │                     │
│   │███████████████│   filtrage   │▓▓▓       ▓▓▓▓│  ← SEULEMENT excès! │
│   │███████████████│   par GT →   │▓▓▓       ▓▓▓▓│                     │
│   │███████████████│              │               │                     │
│   └───────────────┘              └───────────────┘                     │
│                                                                         │
│   L'agent ne VOIT que les voxels excès comme options d'action.         │
│   Il ne peut JAMAIS faire d'erreur → 100% precision garantie !         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Formalisation Mathématique

Soit $\mathcal{B}$ le boundary mask et $\mathcal{A}$ l'espace d'actions :

**Version Trichée** (problématique) :
$$\mathcal{A}_{train} = \mathcal{B} \cap \mathcal{V}_{excess} = \mathcal{B} \cap (\mathcal{V}_{VH} \setminus \mathcal{V}_{GT})$$

L'agent ne peut agir QUE sur les voxels excès → **100% precision par construction**.

**Version Honnête** (correcte) :
$$\mathcal{A}_{inference} = \mathcal{B} = \text{surface}(\mathcal{V}_{current})$$

L'agent voit TOUS les voxels de surface → doit APPRENDRE à distinguer excès vs GT.

### Conséquence : Zero Generalization

```
Training:   A = {excès seulement}     →  Politique: "Sculpter tout"
Inference:  A = {excès + GT}          →  Politique: "Sculpter tout" = DÉSASTRE !
```

L'agent avait appris une politique triviale :
> "Si un voxel est dans le boundary mask, le sculpter."

Cette politique fonctionne à 100% pendant l'entraînement (car seuls les excès sont dans le mask), mais détruit les objets en inférence.

### Comparaison des Observations

| Composant | Training (Triché) | Inference (Réel) |
|-----------|------------------|------------------|
| `current_state` | État actuel | État actuel |
| `boundary_mask` | **Filtré par GT** | Surface complète |
| `silhouettes` | 6 vues | 6 vues |
| Information GT | **Fuitée dans mask** | Absente |

### Code Problématique (Archivé)

```python
# _archive/cleanup_20251223_192040/core/envs/n2_sculptor.py
# Lignes 395-420

def _update_boundary_mask(self):
    """
    IMPROVED: Prioritize excess voxels (VH - GT) that should be carved.
    The boundary mask now focuses on:
    1. Excess voxels (VH > 0.5 and GT < 0.5) that SHOULD be carved
    2. Only at the surface (adjacent to empty space)
    
    This prevents the agent from being presented with GT voxels to carve.
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ⚠️  CE COMMENTAIRE RÉVÈLE LE PROBLÈME :
        "Empêcher l'agent de voir les voxels GT" = LUI DONNER LA RÉPONSE !
    """
    filled = state > 0.5
    excess = filled & (self.gt_voxels < 0.5)  # ← FUITE !
    
    # Boundary = EXCESS voxels AND adjacent to empty
    # This ensures agent only sees safe-to-carve voxels
    self.boundary_mask = excess & dilated_empty  # ← TRICHE !
```

---

## 6. La Solution : Privileged Learning

### Concept Clé

La solution est de séparer **ce que l'agent voit** de **ce qui calcule la récompense** :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PRIVILEGED LEARNING ARCHITECTURE                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   OBSERVATION (Honnête)              RÉCOMPENSE (Privilégiée)           │
│   ─────────────────────              ────────────────────────           │
│   • current_state                    • Utilise GT pour signal           │
│   • boundary_mask = ALL surface      • R_semantic = f(GT)               │
│   • silhouettes                      • Invisible à l'agent              │
│   • PAS de GT !                                                         │
│                                                                         │
│             ┌─────────┐                                                 │
│             │  AGENT  │                                                 │
│             │ (Policy)│                                                 │
│             └────┬────┘                                                 │
│                  │                                                      │
│         ┌────────┴────────┐                                             │
│         ▼                 ▼                                             │
│   ┌───────────┐     ┌───────────┐                                       │
│   │ Obs HONEST│     │ Reward    │                                       │
│   │ (no GT)   │     │ (uses GT) │                                       │
│   └───────────┘     └───────────┘                                       │
│                                                                         │
│   L'agent apprend des CORRÉLATIONS entre observations et bonnes        │
│   actions, sans jamais voir directement le GT.                          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Nouvelle Implémentation

```python
# scripts/training/train_n2_privileged.py

class N2PrivilegedEnv:
    """
    N2 Environment with PRIVILEGED LEARNING architecture.
    
    KEY DESIGN PRINCIPLES:
    
    1. HONEST OBSERVATION: The boundary mask shows ALL surface voxels from
       the current state. NO GT filtering.
    
    2. PRIVILEGED REWARD: Uses GT voxels to compute reward signal. This is
       the "teacher" that provides supervision during training.
    
    3. SIM-TO-REAL TRANSFER: At inference, the policy operates without GT
       because it has learned geometric priors from the reward signal.
    """
    
    def _update_boundary(self):
        """
        HONEST boundary computation - NO GT filtering.
        """
        filled = self.current_state > 0.5
        eroded = binary_erosion(filled)
        boundary = filled & ~eroded
        
        # HONEST: Show ALL boundary voxels (no GT filter!)
        self.boundary_mask = boundary.astype(np.float32)
```

### Nouvelle Fonction de Récompense

$$R_{total} = R_{semantic} + R_{consistency} + R_{sparsity}$$

| Composant | Formule | Utilise GT ? | Description |
|-----------|---------|--------------|-------------|
| $R_{semantic}$ | $+1.0$ si excès, $-2.0$ si GT | ✅ Oui | Le "professeur" |
| $R_{consistency}$ | $-0.5$ si surface VH | ❌ Non | Contrainte silhouette |
| $R_{sparsity}$ | $+0.3$ par action | ❌ Non | Encourage exploration |

### Résultats Réalistes

Avec l'approche honnête, les résultats sont **modestes mais réels** :

```json
{
  "best_iou": 0.38,
  "total_episodes": 324,
  "remarque": "IoU bas mais TRANSFÉRABLE à l'inférence"
}
```

| Métrique | Version Trichée | Version Honnête |
|----------|-----------------|-----------------|
| IoU Training | 100% | ~38% |
| IoU Inference | ~0% | ~38% |
| Precision | 100% | ~85% |
| **Utilisable ?** | ❌ Non | ✅ Oui |

---

## 7. Leçons Apprises

### 1. Méfiance envers les Résultats "Parfaits"

> **Règle d'or** : Si l'agent atteint 100% trop vite, chercher la fuite d'information.

```
┌─────────────────────────────────────────────────────────────┐
│                   SIGNAUX D'ALARME                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ⚠️  IoU = 100% en < 1000 steps     → Trop rapide !         │
│  ⚠️  Precision = 100% constante     → Pas d'exploration ?   │
│  ⚠️  Pas de false positives         → Impossible en réalité │
│  ⚠️  Performance parfaite = Bug probable                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2. Tester en Conditions Réelles

Toujours valider sur un environnement **sans accès aux labels** avant de conclure.

### 3. Auditer le Flux d'Information

```python
# CHECKLIST pour tout environnement RL
# =====================================

# 1. L'observation contient-elle des informations GT ?
assert not observation_depends_on(gt_labels)

# 2. La récompense peut utiliser GT (c'est le "professeur")
reward = compute_reward(action, gt_labels)  # OK

# 3. L'espace d'action est-il indépendant de GT ?
assert action_space_independent_of(gt_labels)
```

### 4. Privileged Learning comme Paradigme

Le pattern **Privileged Learning** est puissant :
- **Training** : Utiliser toute l'information disponible pour la supervision
- **Inference** : Ne dépendre que des observations réalistes
- **Transfert** : L'agent internalise les corrélations observation → action

### 5. Documentation des Erreurs

Cette expérience montre l'importance de :
- Archiver les versions problématiques (pour analyse post-mortem)
- Documenter les "pourquoi" des choix de design
- Maintenir des tests d'inférence réalistes

---

## Fichiers de Référence

| Fichier | Description |
|---------|-------------|
| [_archive/cleanup_20251223_192040/core/envs/n2_sculptor.py](../_archive/cleanup_20251223_192040/core/envs/n2_sculptor.py) | Version avec fuite GT (archivée) |
| [_archive/legacy_attempts/train_n2_honest.py](../_archive/legacy_attempts/train_n2_honest.py) | Première correction |
| [scripts/training/train_n2_privileged.py](../scripts/training/train_n2_privileged.py) | Version production (correcte) |
| [docs/METHODOLOGY.md](METHODOLOGY.md) | Théorie du Privileged Learning |

---

## Chronologie

```
Décembre 2025
─────────────

Semaine 1:  Implémentation Dense Reward avec boundary masking filtré
            → Résultats "parfaits" (IoU 100%)
            → Célébration prématurée 🎉

Semaine 2:  Test de déploiement
            → Échec catastrophique (IoU ~0%)
            → Confusion et debug intensif

Semaine 3:  Découverte de la fuite GT dans boundary_mask
            → "Ah... l'agent ne peut pas faire d'erreur..."
            → Réécriture avec HONEST boundary

Semaine 4:  Implémentation Privileged Learning
            → Résultats modestes mais RÉELS (IoU ~38%)
            → Documentation de la leçon apprise
```

---

## Conclusion

Cette expérience illustre un piège classique en Reinforcement Learning : **confondre facilité d'apprentissage et généralisation**. Un agent peut atteindre des performances parfaites en exploitant des fuites d'information dans l'environnement, sans jamais apprendre le véritable problème.

La solution Privileged Learning sépare rigoureusement :
- **L'observation** (ce que l'agent voit) → Doit être réaliste
- **La récompense** (ce qui guide l'apprentissage) → Peut utiliser des informations privilégiées

Cette asymétrie permet d'enseigner des comportements complexes tout en garantissant la transférabilité vers des conditions réelles.

---

## Auteur

**TAWRA Team** - Janvier 2026

---
