# Silhouette Generation: Technical Documentation

> **Document complet expliquant la génération des 6 silhouettes orthographiques à partir de meshes 3D**

---

## 📋 Table des Matières

1. [Introduction](#1-introduction)
2. [Pourquoi 6 Vues Orthographiques ?](#2-pourquoi-6-vues-orthographiques-)
3. [Technologies Utilisées](#3-technologies-utilisées)
4. [Pipeline de Normalisation du Mesh](#4-pipeline-de-normalisation-du-mesh)
5. [Algorithme de Ray Casting](#5-algorithme-de-ray-casting)
6. [Configuration des 6 Caméras](#6-configuration-des-6-caméras)
7. [Implémentation Détaillée](#7-implémentation-détaillée)
8. [Justifications Techniques](#8-justifications-techniques)
9. [Exemples et Visualisations](#9-exemples-et-visualisations)

---

## 1. Introduction

### Objectif

Générer des **silhouettes binaires** (images noir et blanc) représentant la projection orthographique d'un objet 3D depuis 6 directions canoniques. Ces silhouettes servent d'entrée au système de reconstruction 3D TAWRA.

### Définition d'une Silhouette

Une **silhouette** est une image 2D binaire où :
- **Blanc (255)** = L'objet est visible à cette position
- **Noir (0)** = L'arrière-plan (aucun objet)

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   Mesh 3D                    Silhouette 2D              │
│                                                         │
│      ┌──────┐                   ████████                │
│     /      /│                  ██████████               │
│    /      / │      ───────►   ████████████              │
│   └──────┘  │     Projection   ██████████               │
│   │      │  │                   ████████                │
│   │      │ /                                            │
│   └──────┘                                              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 2. Pourquoi 6 Vues Orthographiques ?

### 2.1 Couverture Complète de l'Objet

Les 6 vues correspondent aux **faces d'un cube englobant** l'objet :

```
                    ┌─────────┐
                    │   TOP   │ (+Y)
                    │  ▲ Z    │
                    └────┬────┘
                         │
       ┌─────────┐ ┌─────┴─────┐ ┌─────────┐ ┌─────────┐
       │  LEFT   │ │   FRONT   │ │  RIGHT  │ │  BACK   │
       │  (-X)   │ │   (+Z)    │ │  (+X)   │ │  (-Z)   │
       └─────────┘ └─────┬─────┘ └─────────┘ └─────────┘
                         │
                    ┌────┴────┐
                    │ BOTTOM  │ (-Y)
                    │         │
                    └─────────┘
```

### 2.2 Justification Mathématique

| Propriété | Description |
|-----------|-------------|
| **Axes orthogonaux** | ±X, ±Y, ±Z couvrent les 3 dimensions de l'espace |
| **Vues opposées** | Front/Back, Left/Right, Top/Bottom sont complémentaires |
| **Visual Hull** | 6 vues permettent de reconstruire un Visual Hull précis |
| **Symétrie** | Capture la géométrie sous tous les angles principaux |

### 2.3 Pourquoi pas plus de vues ?

| Nombre de vues | Avantages | Inconvénients |
|----------------|-----------|---------------|
| **4 vues** | Rapide | Perte d'information (haut/bas manquants) |
| **6 vues** ✓ | Équilibre optimal | Standard industriel |
| **8+ vues** | Plus de détails | Redondance, coût computationnel |
| **Vues obliques** | Capture coins | Complexifie la reconstruction |

**Choix : 6 vues orthographiques** - C'est le standard en CAO et vision industrielle car il offre une couverture complète sans redondance.

---

## 3. Technologies Utilisées

### 3.1 Bibliothèques Python

| Bibliothèque | Version | Utilisation |
|--------------|---------|-------------|
| **trimesh** | ≥3.9 | Chargement, manipulation et ray casting de meshes 3D |
| **NumPy** | ≥1.20 | Calculs vectoriels et manipulation de grilles |
| **Pillow (PIL)** | ≥8.0 | Sauvegarde des images PNG |
| **pyembree** | (optionnel) | Accélération GPU du ray casting |

### 3.2 Pourquoi Trimesh ?

```python
# Trimesh offre :
# 1. Support multi-format (OBJ, STL, PLY, OFF, GLTF...)
# 2. Ray casting intégré avec accélération BVH
# 3. Réparation automatique de meshes
# 4. API Pythonique simple
```

**Alternatives considérées :**

| Bibliothèque | Verdict | Raison |
|--------------|---------|--------|
| Open3D | ❌ | Ray casting moins performant |
| PyVista | ❌ | Orienté visualisation, pas ray casting |
| Blender Python | ❌ | Trop lourd pour un pipeline batch |
| trimesh | ✅ | Léger, rapide, spécialisé |

### 3.3 Format de Sortie : PNG Grayscale

```python
# Pourquoi PNG ?
# - Compression sans perte (crucial pour données binaires)
# - Support universel
# - Léger en taille (images binaires compressent très bien)

# Pourquoi Grayscale et pas RGB ?
# - 1 canal suffit pour binaire
# - 3x moins d'espace disque
# - Chargement plus rapide
```

---

## 4. Pipeline de Normalisation du Mesh

Avant le rendu, chaque mesh doit être **normalisé** pour garantir des silhouettes cohérentes.

### 4.1 Étapes de Normalisation

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE DE NORMALISATION                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. CHARGEMENT           2. CONVERSION AXES     3. CENTRAGE    │
│  ┌──────────┐            ┌──────────┐           ┌──────────┐   │
│  │  .OBJ    │            │  Y-up    │           │ Centroid │   │
│  │  .STL    │ ─────────► │    ↓     │ ────────► │  = (0,0) │   │
│  │  .PLY    │            │  Z-up    │           │          │   │
│  └──────────┘            └──────────┘           └──────────┘   │
│                                                                 │
│  4. MISE À L'ÉCHELLE     5. RÉPARATION                         │
│  ┌──────────┐            ┌──────────┐                          │
│  │ Fit dans │            │ Normales │                          │
│  │ [-0.5,   │ ─────────► │ Trous    │ ─────────► MESH PRÊT     │
│  │  0.5]³   │            │ Dégénérés│                          │
│  └──────────┘            └──────────┘                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 Conversion Y-up → Z-up

Le **ABC Dataset** utilise la convention **Y-up** (standard CAO), mais TAWRA utilise **Z-up** (standard robotique/simulation).

```
ABC Dataset (Y-up):              TAWRA (Z-up):

       Y (haut)                       Z (haut)
       │                              │
       │                              │
       └──── X                   Y────┘
      /                         /
     Z                         X

Transformation : Rotation de -90° autour de l'axe X
```

**Matrice de rotation :**

$$
R_x(-90°) = \begin{pmatrix}
1 & 0 & 0 \\
0 & 0 & 1 \\
0 & -1 & 0
\end{pmatrix}
$$

**Résultat :** $(x, y, z) \rightarrow (x, -z, y)$

```python
import numpy as np
import trimesh

def convert_y_up_to_z_up(mesh):
    """Convertit un mesh Y-up en Z-up."""
    rotation = trimesh.transformations.rotation_matrix(
        angle=-np.pi / 2,  # -90 degrés
        direction=[1, 0, 0],  # Autour de l'axe X
        point=[0, 0, 0]
    )
    mesh.apply_transform(rotation)
    return mesh
```

### 4.3 Centrage et Mise à l'Échelle

```python
def normalize_mesh(mesh):
    """Normalise le mesh dans le cube unitaire [-0.5, 0.5]³."""
    
    # 1. Centrer à l'origine
    centroid = mesh.centroid
    mesh.vertices -= centroid
    
    # 2. Calculer l'étendue maximale
    bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    extent = bounds[1] - bounds[0]  # [dx, dy, dz]
    max_extent = np.max(extent)
    
    # 3. Mettre à l'échelle
    if max_extent > 1e-10:  # Éviter division par zéro
        scale_factor = 1.0 / max_extent
        mesh.vertices *= scale_factor
    
    # Maintenant le mesh est dans [-0.5, 0.5]³
    return mesh
```

**Pourquoi [-0.5, 0.5]³ ?**

| Choix | Avantage |
|-------|----------|
| Centré à l'origine | Simplifie les calculs de caméra |
| Étendue = 1.0 | Paramètres de rendu universels |
| Symétrique | Facilite les projections orthographiques |

---

## 5. Algorithme de Ray Casting

### 5.1 Principe du Ray Casting Orthographique

Contrairement à la projection **perspective** (où les rayons convergent), la projection **orthographique** utilise des **rayons parallèles** :

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   PERSPECTIVE                      ORTHOGRAPHIQUE               │
│                                                                 │
│        │ │ │                           │ │ │ │ │                │
│         \│/                            │ │ │ │ │                │
│          ●  (caméra)                   │ │ │ │ │                │
│         /│\                            ▼ ▼ ▼ ▼ ▼                │
│        │ │ │                       ┌─────────┐                  │
│       /  │  \                      │  OBJET  │                  │
│   ┌──────────────┐                 └─────────┘                  │
│   │    OBJET     │                                              │
│   └──────────────┘                                              │
│                                                                 │
│   Les objets lointains      Taille constante quelle que        │
│   apparaissent plus petits  soit la distance                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Avantages de l'Orthographique

| Propriété | Bénéfice pour TAWRA |
|-----------|---------------------|
| **Pas de distorsion** | Reconstruction géométrique exacte |
| **Correspondance pixel-voxel** | Facilite le Visual Hull |
| **Standard CAO** | Compatible avec données industrielles |
| **Indépendant de la distance** | Silhouettes cohérentes |

### 5.3 Algorithme Détaillé

```
┌─────────────────────────────────────────────────────────────────┐
│                 ALGORITHME DE RAY CASTING                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ENTRÉES:                                                       │
│    - mesh : Mesh normalisé dans [-0.5, 0.5]³                   │
│    - camera_dir : Direction de la caméra (ex: [0, 0, 1])       │
│    - up_vector : Vecteur "haut" de la caméra                   │
│    - resolution : Taille de l'image (ex: 256)                  │
│                                                                 │
│  ÉTAPES:                                                        │
│                                                                 │
│  1. Calculer le repère de la caméra :                          │
│     right = normalize(cross(camera_dir, up_vector))            │
│     up = normalize(cross(right, camera_dir))                   │
│                                                                 │
│  2. Créer la grille de rayons :                                │
│     Pour i, j dans [0, resolution) × [0, resolution) :         │
│       u = -0.6 + 1.2 * i / resolution                          │
│       v = -0.6 + 1.2 * j / resolution                          │
│       origin[i,j] = camera_dir * 1.5 + right * u + up * v      │
│       direction[i,j] = -camera_dir                             │
│                                                                 │
│  3. Lancer les rayons :                                        │
│     hits = mesh.ray.intersects_any(origins, directions)        │
│                                                                 │
│  4. Construire l'image :                                       │
│     silhouette[hit] = 255                                      │
│     silhouette[miss] = 0                                       │
│                                                                 │
│  SORTIE: Image binaire (resolution × resolution)               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 6. Configuration des 6 Caméras

### 6.1 Définition des Vues

Chaque vue est définie par :
1. **camera_dir** : Direction d'où regarde la caméra (vers l'origine)
2. **up_vector** : Orientation "haut" de l'image

```python
VIEW_CONFIG = {
    'front': {
        'camera_dir': [0, 0, +1],   # Caméra en +Z, regarde vers -Z
        'up_vector':  [0, +1, 0],   # Y est en haut
    },
    'back': {
        'camera_dir': [0, 0, -1],   # Caméra en -Z, regarde vers +Z
        'up_vector':  [0, +1, 0],
    },
    'left': {
        'camera_dir': [-1, 0, 0],   # Caméra en -X, regarde vers +X
        'up_vector':  [0, +1, 0],
    },
    'right': {
        'camera_dir': [+1, 0, 0],   # Caméra en +X, regarde vers -X
        'up_vector':  [0, +1, 0],
    },
    'top': {
        'camera_dir': [0, +1, 0],   # Caméra en +Y, regarde vers -Y
        'up_vector':  [0, 0, -1],   # -Z est en haut (convention)
    },
    'bottom': {
        'camera_dir': [0, -1, 0],   # Caméra en -Y, regarde vers +Y
        'up_vector':  [0, 0, +1],
    },
}
```

### 6.2 Visualisation 3D des Caméras

```
                          TOP (+Y)
                             │
                             │  up = -Z
                             ▼
                        ┌─────────┐
                        │    ●    │
                        │   /│\   │
          LEFT          │  / │ \  │          RIGHT
          (-X)          │ /  │  \ │          (+X)
            ◄───────────┼────┼────┼───────────►
           up=+Y        │ \  │  / │         up=+Y
                        │  \ │ /  │
                        │   \│/   │
                        │    ●    │
                        └─────────┘
                             │
                             │  up = +Z
                             ▼
                         BOTTOM (-Y)

                    ▲
                    │ FRONT (+Z) - Vers le lecteur
                    │ up = +Y
                    ●

                    ● BACK (-Z) - Loin du lecteur
                    │ up = +Y
                    ▼
```

### 6.3 Tableau Récapitulatif

| Vue | Position Caméra | Direction Regard | Up Vector | Axe Projeté |
|-----|-----------------|------------------|-----------|-------------|
| **front** | +Z | -Z | +Y | XY plane |
| **back** | -Z | +Z | +Y | XY plane |
| **left** | -X | +X | +Y | YZ plane |
| **right** | +X | -X | +Y | YZ plane |
| **top** | +Y | -Y | -Z | XZ plane |
| **bottom** | -Y | +Y | +Z | XZ plane |

---

## 7. Implémentation Détaillée

### 7.1 Classe SilhouetteRenderer

```python
"""
silhouette_renderer.py - Implémentation complète
"""

import numpy as np
from typing import Dict, Tuple

class SilhouetteRenderer:
    """
    Génère des silhouettes orthographiques par ray casting.
    
    Attributes:
        resolution: Taille des images de sortie (ex: 256)
        extent: Étendue de la zone de rendu (> 0.5 pour marge)
        ray_distance: Distance de la caméra à l'origine
    """
    
    # Configuration des 6 vues canoniques
    CAMERAS = {
        'front':  (np.array([0, 0, 1]),  np.array([0, 1, 0])),
        'back':   (np.array([0, 0, -1]), np.array([0, 1, 0])),
        'left':   (np.array([-1, 0, 0]), np.array([0, 1, 0])),
        'right':  (np.array([1, 0, 0]),  np.array([0, 1, 0])),
        'top':    (np.array([0, 1, 0]),  np.array([0, 0, -1])),
        'bottom': (np.array([0, -1, 0]), np.array([0, 0, 1])),
    }
    
    def __init__(
        self,
        resolution: int = 256,
        extent: float = 0.6,
        ray_distance: float = 1.5
    ):
        """
        Initialise le renderer.
        
        Args:
            resolution: Taille de l'image de sortie en pixels
            extent: Étendue du champ de vue (0.6 = marge de 20%)
            ray_distance: Distance des origines de rayons
        """
        self.resolution = resolution
        self.extent = extent
        self.ray_distance = ray_distance
        
        # Pré-calculer la grille de coordonnées
        t = np.linspace(-extent, extent, resolution)
        self.grid_u, self.grid_v = np.meshgrid(t, t)
        self.grid_u = self.grid_u.flatten()
        self.grid_v = self.grid_v.flatten()
    
    def _compute_camera_basis(
        self,
        camera_dir: np.ndarray,
        up_vector: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcule le repère orthonormal de la caméra.
        
        Returns:
            (forward, right, up) - Base orthonormée
        """
        # Normaliser la direction
        forward = camera_dir / np.linalg.norm(camera_dir)
        
        # Calculer le vecteur "droite" (perpendiculaire)
        right = np.cross(forward, up_vector)
        right = right / np.linalg.norm(right)
        
        # Recalculer "up" pour garantir l'orthogonalité
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        return forward, right, up
    
    def render_view(
        self,
        mesh,  # trimesh.Trimesh
        camera_dir: np.ndarray,
        up_vector: np.ndarray
    ) -> np.ndarray:
        """
        Rend une vue orthographique unique.
        
        Args:
            mesh: Mesh trimesh normalisé
            camera_dir: Direction de la caméra
            up_vector: Vecteur haut
            
        Returns:
            Image binaire (resolution × resolution), dtype=uint8
        """
        # Calculer le repère caméra
        forward, right, up = self._compute_camera_basis(camera_dir, up_vector)
        
        n_rays = self.resolution * self.resolution
        
        # Construire les origines des rayons
        # Chaque rayon part d'un point sur le plan caméra
        ray_origins = (
            forward * self.ray_distance +
            right[np.newaxis, :] * self.grid_u[:, np.newaxis] +
            up[np.newaxis, :] * self.grid_v[:, np.newaxis]
        )
        
        # Tous les rayons pointent vers l'origine (direction = -forward)
        ray_directions = np.tile(-forward, (n_rays, 1))
        
        # Initialiser l'image
        silhouette = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        
        try:
            # Lancer les rayons
            # intersects_location retourne (points, ray_indices, triangle_indices)
            _, index_ray, _ = mesh.ray.intersects_location(
                ray_origins=ray_origins,
                ray_directions=ray_directions
            )
            
            if len(index_ray) > 0:
                # Convertir les indices de rayons en coordonnées image
                hit_rays = np.unique(index_ray)
                hit_row = hit_rays // self.resolution
                hit_col = hit_rays % self.resolution
                
                # Inverser Y pour convention image (origine en haut-gauche)
                hit_row = self.resolution - 1 - hit_row
                
                silhouette[hit_row, hit_col] = 255
                
        except Exception as e:
            print(f"Erreur ray casting: {e}")
        
        return silhouette
    
    def render_all_views(self, mesh) -> Dict[str, np.ndarray]:
        """
        Rend les 6 vues orthographiques.
        
        Returns:
            Dictionnaire {nom_vue: image_silhouette}
        """
        views = {}
        
        for view_name, (cam_dir, up_vec) in self.CAMERAS.items():
            views[view_name] = self.render_view(mesh, cam_dir, up_vec)
        
        return views
```

### 7.2 Utilisation

```python
import trimesh
from silhouette_renderer import SilhouetteRenderer
from PIL import Image

# Charger et normaliser le mesh
mesh = trimesh.load("model.obj")
mesh = normalize_mesh(convert_y_up_to_z_up(mesh))

# Créer le renderer
renderer = SilhouetteRenderer(resolution=256)

# Générer les 6 silhouettes
silhouettes = renderer.render_all_views(mesh)

# Sauvegarder
for name, img in silhouettes.items():
    Image.fromarray(img, mode='L').save(f"silhouette_{name}.png")
```

---

## 8. Justifications Techniques

### 8.1 Pourquoi Resolution = 256 ?

| Résolution | Avantages | Inconvénients |
|------------|-----------|---------------|
| 64×64 | Très rapide | Perte de détails fins |
| 128×128 | Bon compromis | Acceptable |
| **256×256** ✓ | Détails fins préservés | Standard optimal |
| 512×512 | Maximum de détails | 4× plus lent, peu de gain |

**Choix : 256×256** - Capture les détails fins sans surcoût computationnel excessif.

### 8.2 Pourquoi extent = 0.6 ?

Le mesh est dans [-0.5, 0.5]³, mais on utilise extent = 0.6 pour :

```
extent = 0.6 → Champ de vue = [-0.6, 0.6]

                    ┌─────────────────┐ 0.6
                    │  ╔═══════════╗  │
                    │  ║           ║  │
                    │  ║   MESH    ║  │  0.5
                    │  ║ [-0.5,0.5]║  │
                    │  ║           ║  │
                    │  ╚═══════════╝  │
                    └─────────────────┘ -0.6
                    
Marge de 20% garantit que tout le mesh est visible
même avec de légères imprécisions de normalisation.
```

### 8.3 Pourquoi ray_distance = 1.5 ?

```
Le mesh est dans [-0.5, 0.5]³
La caméra doit être HORS du mesh pour éviter les artefacts.

ray_distance = 1.5 → Caméra à 1.5 unités de l'origine

              ← 1.5 →
        ●─────────────────┐
     Caméra              │ Mesh
                         │ [-0.5, 0.5]
              ← 0.5 →    │
                         │
        ─────────────────┘

Distance de sécurité = 1.5 - 0.5 = 1.0 unité
```

### 8.4 Pourquoi PNG et pas JPEG ?

| Format | Compression | Qualité | Taille | Verdict |
|--------|-------------|---------|--------|---------|
| **PNG** | Sans perte | Parfaite | ~2KB | ✓ Optimal pour binaire |
| JPEG | Avec perte | Artefacts | ~3KB | ✗ Crée du bruit |
| BMP | Aucune | Parfaite | ~65KB | ✗ Trop lourd |
| TIFF | Variable | Variable | Variable | ✗ Complexe |

**PNG** est optimal car les images binaires (noir/blanc) compressent extrêmement bien avec l'algorithme de déflation de PNG.

---

## 9. Exemples et Visualisations

### 9.1 Exemple de Sortie

Pour un cube simple :

```
FRONT           BACK            LEFT            RIGHT           TOP             BOTTOM
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│          │   │          │   │          │   │          │   │          │   │          │
│ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │
│ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │
│ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │
│ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │   │ ████████ │
│          │   │          │   │          │   │          │   │          │   │          │
└──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
```

Pour une sphère :

```
FRONT           BACK            LEFT            RIGHT           TOP             BOTTOM
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│          │   │          │   │          │   │          │   │          │   │          │
│   ████   │   │   ████   │   │   ████   │   │   ████   │   │   ████   │   │   ████   │
│  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │
│  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │   │  ██████  │
│   ████   │   │   ████   │   │   ████   │   │   ████   │   │   ████   │   │   ████   │
│          │   │          │   │          │   │          │   │          │   │          │
└──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘

(Toutes les vues sont identiques car une sphère est symétrique)
```

### 9.2 Structure des Fichiers Générés

```
obj_00000/
├── silhouettes/
│   ├── 0_front.png     # Vue frontale
│   ├── 1_back.png      # Vue arrière
│   ├── 2_left.png      # Vue gauche
│   ├── 3_right.png     # Vue droite
│   ├── 4_top.png       # Vue dessus
│   └── 5_bottom.png    # Vue dessous
└── rl_data.npz         # Données pour l'entraînement RL
```

### 9.3 Vérification de Qualité

Chaque silhouette est validée :

```python
def validate_silhouette(silhouette: np.ndarray) -> bool:
    """Vérifie qu'une silhouette est valide."""
    
    # 1. Vérifier les dimensions
    assert silhouette.shape == (256, 256)
    
    # 2. Vérifier les valeurs (binaire)
    assert set(np.unique(silhouette)).issubset({0, 255})
    
    # 3. Vérifier la couverture (pas vide)
    coverage = (silhouette > 0).mean()
    assert coverage > 0.01, "Silhouette trop vide!"
    assert coverage < 0.99, "Silhouette trop pleine!"
    
    return True
```

---

## Références

1. **ABC Dataset** : https://deep-geometry.github.io/abc-dataset/
2. **Trimesh Documentation** : https://trimsh.org/
3. **Visual Hull** : Laurentini, A. (1994). "The Visual Hull Concept for Silhouette-Based Image Understanding"
4. **Orthographic Projection** : https://en.wikipedia.org/wiki/Orthographic_projection

---

## Auteur

**TAWRA Team** - Janvier 2026

---
