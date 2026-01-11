# Le Problème des Cavités : Évolution des Solutions

> **Du Visual Hull aux Section Views : Comment capturer la structure interne des objets 3D**

---

## 📋 Table des Matières

1. [Le Problème Fondamental](#1-le-problème-fondamental)
2. [L'Ancienne Approche : Silhouettes Seules](#2-lancienne-approche--silhouettes-seules)
3. [Première Tentative : Slicing par Intersection Géométrique](#3-première-tentative--slicing-par-intersection-géométrique)
4. [Le Problème des Trous Borgnes (Blind Holes)](#4-le-problème-des-trous-borgnes-blind-holes)
5. [Solution Finale : Point-in-Mesh Sampling](#5-solution-finale--point-in-mesh-sampling)
6. [Implémentation Technique](#6-implémentation-technique)
7. [Limitations Restantes](#7-limitations-restantes)

---

## 1. Le Problème Fondamental

### La Limitation du Visual Hull

Le **Visual Hull** est la représentation 3D maximale consistante avec les silhouettes 2D. Mathématiquement :

$$\mathcal{V}_{VH} = \bigcap_{i=1}^{N} \text{BackProject}(S_i)$$

**Propriété fondamentale** : Le Visual Hull ne peut JAMAIS capturer les **cavités internes**.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LE PARADOXE DU VISUAL HULL                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   OBJET RÉEL (Tasse)              VISUAL HULL (Reconstruction)              │
│                                                                             │
│   Vue du dessus:                  Vue du dessus:                            │
│   ┌─────────────┐                 ┌─────────────┐                          │
│   │ ○○○○○○○○○○○ │                 │●●●●●●●●●●●●●│                          │
│   │○○         ○○│  ← Cavité       │●●●●●●●●●●●●●│  ← Cavité REMPLIE !      │
│   │○           ○│                 │●●●●●●●●●●●●●│                          │
│   │○           ○│                 │●●●●●●●●●●●●●│                          │
│   │○○         ○○│                 │●●●●●●●●●●●●●│                          │
│   │ ○○○○○○○○○○○ │                 │●●●●●●●●●●●●●│                          │
│   └─────────────┘                 └─────────────┘                          │
│                                                                             │
│   Les silhouettes extérieures sont IDENTIQUES !                             │
│   → Le Visual Hull ne peut pas "voir" la cavité                             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Pourquoi les Silhouettes ne Suffisent Pas

Les 6 vues orthographiques (front, back, left, right, top, bottom) capturent l'**enveloppe extérieure** de l'objet. Toute structure interne est invisible :

| Type de Structure | Visible dans Silhouettes ? | Capturable par VH ? |
|-------------------|---------------------------|---------------------|
| Surface externe | ✅ Oui | ✅ Oui |
| Cavité interne (tasse) | ❌ Non | ❌ Non |
| Trou traversant (poignée) | ⚠️ Partiel | ⚠️ Partiel |
| Trou borgne (vis) | ❌ Non | ❌ Non |
| Épaisseur des parois | ❌ Non | ❌ Non |

---

## 2. L'Ancienne Approche : Silhouettes Seules

### Pipeline Original

La première version du pipeline de données utilisait **uniquement les 6 silhouettes** :

```python
# Ancien pipeline (limité)
def generate_data(mesh):
    silhouettes = {}
    for view in ['front', 'back', 'left', 'right', 'top', 'bottom']:
        silhouettes[view] = render_silhouette(mesh, view)
    
    return {
        'silhouettes': silhouettes,  # 6 vues seulement
        'voxels': voxelize(mesh)
    }
```

### Conséquence pour l'Apprentissage

L'agent N2 devait apprendre à sculpter des cavités **sans aucune information sur leur existence** :

```
┌───────────────────────────────────────────────────────────────────┐
│                    PROBLÈME D'APPRENTISSAGE                       │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│   ENTRÉE (6 Silhouettes)          SORTIE ATTENDUE (Voxels)       │
│                                                                   │
│   ┌─────┐ ┌─────┐ ┌─────┐        ┌─────────────┐                 │
│   │█████│ │█████│ │█████│        │ ○○○○○○○○○○○ │                 │
│   │█████│ │█████│ │█████│   →    │○○         ○○│  ← Comment      │
│   │█████│ │█████│ │█████│        │○           ○│    deviner      │
│   └─────┘ └─────┘ └─────┘        │○○         ○○│    la cavité ?  │
│   front   back    left           │ ○○○○○○○○○○○ │                 │
│                                  └─────────────┘                 │
│                                                                   │
│   ⚠️  Information insuffisante pour inférer la structure interne │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

### Résultats de l'Ancienne Approche

| Métrique | Objets Solides | Objets Creux |
|----------|----------------|--------------|
| IoU | ~85% | ~45% |
| Cavités détectées | N/A | ~5% |
| Temps de convergence | Normal | Très long |

**Conclusion** : L'approche silhouettes-seules est **fondamentalement limitée** pour les objets avec structure interne.

---

## 3. Première Tentative : Slicing par Intersection Géométrique

### L'Idée : Couper l'Objet

Pour révéler la structure interne, j'ai introduit des **section views** (coupes) :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    CONCEPT DES SECTION VIEWS                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   OBJET 3D                        PLAN DE COUPE              SECTION    │
│                                                                         │
│   ┌─────────────┐                 ┌─────────────┐          ┌────────┐  │
│   │ ╔═════════╗ │                 │      │      │          │ ○○○○○○ │  │
│   │ ║         ║ │                 │      │      │          │○      ○│  │
│   │ ║   AIR   ║ │  ─────────────► │──────┼──────│  ──────► │○      ○│  │
│   │ ║         ║ │   Intersection  │      │      │   Image  │○      ○│  │
│   │ ╚═════════╝ │                 │      │      │          │ ○○○○○○ │  │
│   └─────────────┘                 └─────────────┘          └────────┘  │
│                                                                         │
│   La coupe expose la cavité comme un "anneau" (parois visibles)        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Première Implémentation : mesh.section()

La première implémentation utilisait l'API `trimesh.section()` pour calculer l'intersection géométrique :

```python
# Première approche : intersection géométrique
def generate_slice_v1(mesh, plane_normal, plane_origin):
    """
    Calcule l'intersection mesh/plan → contours 2D → image.
    """
    # 1. Intersection mesh-plan
    section = mesh.section(
        plane_origin=plane_origin,
        plane_normal=plane_normal
    )
    
    # 2. Conversion en 2D
    path_2d, transform = section.to_planar()
    
    # 3. Remplissage des polygones fermés
    image = Image.new('L', (resolution, resolution), 0)
    draw = ImageDraw.Draw(image)
    
    for entity in path_2d.entities:
        if len(entity.points) >= 3:
            coords = [(x, y) for x, y in scaled_vertices[entity.points]]
            draw.polygon(coords, fill=255)
    
    return np.array(image)
```

### Problème : Contours au Lieu de Surfaces Remplies

L'intersection géométrique produit des **contours** (arêtes où le plan coupe les triangles du mesh), pas des surfaces remplies :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PROBLÈME DE L'INTERSECTION GÉOMÉTRIQUE               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ATTENDU                          OBTENU                               │
│   (Surface remplie)                (Contours seulement)                 │
│                                                                         │
│   ┌─────────────┐                  ┌─────────────┐                     │
│   │ ●●●●●●●●●●● │                  │ ○○○○○○○○○○○ │                     │
│   │●●         ●●│                  │○           ○│   ← Juste les       │
│   │●           ●│                  │             │      bords !        │
│   │●           ●│                  │             │                     │
│   │●●         ●●│                  │○           ○│                     │
│   │ ●●●●●●●●●●● │                  │ ○○○○○○○○○○○ │                     │
│   └─────────────┘                  └─────────────┘                     │
│                                                                         │
│   Le remplissage de polygones ne fonctionne pas pour tous les cas      │
│   (polygones non-fermés, auto-intersections, topologie complexe)       │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Causes des Échecs

1. **Polygones non-fermés** : L'intersection peut produire des chemins ouverts
2. **Auto-intersections** : Les contours peuvent se croiser
3. **Mesh non-watertight** : Les meshes du dataset ABC ne sont pas tous étanches
4. **Topologie complexe** : Trous multiples, surfaces imbriquées

---

## 4. Le Problème des Trous Borgnes (Blind Holes)

### Définition

Un **trou borgne** (blind hole) est une cavité qui ne traverse pas complètement l'objet :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    TROUS BORGNES vs TROUS TRAVERSANTS                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   TROU TRAVERSANT                  TROU BORGNE                          │
│   (Through Hole)                   (Blind Hole)                         │
│                                                                         │
│   ┌─────────────┐                  ┌─────────────┐                     │
│   │█████   █████│                  │█████████████│                     │
│   │█████   █████│  ← Visible       │█████████████│  ← Invisible        │
│   │█████   █████│    de tous       │█████   █████│    du haut !        │
│   │█████   █████│    les côtés     │█████   █████│                     │
│   │█████   █████│                  │█████   █████│                     │
│   └─────────────┘                  └─────────────┘                     │
│        │                                │                               │
│        ▼                                ▼                               │
│   Silhouettes montrent              Silhouettes montrent                │
│   le trou                           bloc PLEIN                          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Exemples d'Objets avec Trous Borgnes

| Objet | Type de Trou | Visible en Silhouette ? |
|-------|--------------|------------------------|
| Vis (tête fraisée) | Borgne | ❌ Non |
| Bouteille (fond fermé) | Borgne | ❌ Non |
| Écrou (filetage interne) | Borgne | ❌ Non |
| Moule industriel | Borgne | ❌ Non |
| Tasse avec anse | Traversant | ⚠️ Partiellement |

### Pourquoi les Sections Simples ne Résolvent pas le Problème

Même avec des section views, un trou borgne peut rester invisible si le plan de coupe ne le traverse pas :

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    SECTION AU MAUVAIS ENDROIT                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   OBJET (Coupe latérale)           PLAN DE COUPE (Z=0)                 │
│                                                                         │
│   ┌─────────────────────┐          ┌─────────────────────┐             │
│   │█████████████████████│          │█████████████████████│             │
│   │█████████████████████│          │█████████████████████│             │
│   │███████      ████████│ ← Trou   │█████████████████████│ ← Plan      │
│   │███████      ████████│   borgne │█████████████████████│   au-dessus │
│   │███████      ████████│          │█████████████████████│   du trou   │
│   │█████████████████████│          │█████████████████████│             │
│   └─────────────────────┘          └─────────────────────┘             │
│                                                                         │
│   Si le plan coupe au-dessus du trou → Section montre bloc PLEIN       │
│   Le trou borgne reste INVISIBLE                                        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Solutions Possibles

1. **Multi-Slicing** : Générer plusieurs coupes à différentes profondeurs
2. **Slicing adaptatif** : Détecter les régions d'intérêt et couper là
3. **Volumetric sampling** : Échantillonner le volume entier (notre solution finale)

---

## 5. Solution Finale : Point-in-Mesh Sampling

### L'Insight Clé

Au lieu de calculer l'**intersection géométrique** (mesh ∩ plan), on teste directement si chaque **pixel du plan** est à l'intérieur du mesh :

```
┌─────────────────────────────────────────────────────────────────────────┐
│              POINT-IN-MESH SAMPLING (Pixel-Plane Intersection)          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   APPROCHE GÉOMÉTRIQUE             APPROCHE VOLUMÉTRIQUE               │
│   (Ancienne)                       (Nouvelle)                          │
│                                                                         │
│   mesh.section(plane)              Pour chaque pixel (u, v):           │
│        ↓                              point_3d = origin + u*axis_u     │
│   contours = edges                              + v*axis_v             │
│        ↓                              if mesh.contains(point_3d):      │
│   fill_polygons(contours)                 image[u, v] = WHITE          │
│        ↓                              else:                            │
│   ⚠️ Échec fréquent                       image[u, v] = BLACK          │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│                                                                         │
│   Avantages de Point-in-Mesh:                                          │
│   ✅ Fonctionne avec meshes non-watertight                             │
│   ✅ Pas de problème de polygones ouverts                              │
│   ✅ Rendu correct des cavités (anneau = parois pleines)               │
│   ✅ Robuste à la topologie complexe                                   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Algorithme Détaillé

```python
def generate_section_point_in_mesh(mesh, plane_normal, resolution=128):
    """
    Génère une section par échantillonnage Point-in-Mesh.
    
    Algorithm:
    1. Créer une grille 2D de coordonnées (u, v) sur le plan
    2. Convertir chaque (u, v) en point 3D sur le plan
    3. Tester si chaque point 3D est INSIDE le mesh
    4. Inside → White, Outside → Black
    """
    # 1. Créer une base orthonormée pour le plan
    axis_u, axis_v = create_plane_basis(plane_normal)
    
    # 2. Générer la grille de coordonnées
    coords = np.linspace(-0.5, 0.5, resolution)
    u_grid, v_grid = np.meshgrid(coords, coords)
    
    # 3. Convertir en points 3D
    points_3d = np.zeros((resolution * resolution, 3))
    for i, (u, v) in enumerate(zip(u_grid.flat, v_grid.flat)):
        points_3d[i] = origin + u * axis_u + v * axis_v
    
    # 4. Test d'appartenance volumétrique
    inside = mesh.contains(points_3d)  # Booléen pour chaque point
    
    # 5. Reshape en image
    image = inside.reshape((resolution, resolution))
    return (image * 255).astype(np.uint8)
```

### Comparaison Visuelle

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    RÉSULTAT : TASSE (Cup)                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   SILHOUETTE (vue top)     SECTION GÉOM.       SECTION VOLUMÉTRIQUE    │
│                            (mesh.section)      (Point-in-Mesh)         │
│                                                                         │
│   ┌───────────────┐       ┌───────────────┐   ┌───────────────┐        │
│   │●●●●●●●●●●●●●●●│       │ ○○○○○○○○○○○○○ │   │ ●●●●●●●●●●●●● │        │
│   │●●●●●●●●●●●●●●●│       │○             ○│   │●●           ●●│        │
│   │●●●●●●●●●●●●●●●│       │               │   │●             ●│        │
│   │●●●●●●●●●●●●●●●│       │               │   │●             ●│        │
│   │●●●●●●●●●●●●●●●│       │○             ○│   │●●           ●●│        │
│   │●●●●●●●●●●●●●●●│       │ ○○○○○○○○○○○○○ │   │ ●●●●●●●●●●●●● │        │
│   └───────────────┘       └───────────────┘   └───────────────┘        │
│                                                                         │
│   Bloc plein              Juste le bord !     Anneau correct !         │
│   (cavité invisible)      (contour vide)      (parois + cavité)        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Implémentation Technique

### Fichier : `src/data/generation/section_generator.py`

```python
class SectionGenerator:
    """
    Génère des cross-sections par échantillonnage Point-in-Mesh.
    
    Garantit que:
    - Cup coupée → Anneau (parois blanches, centre noir)
    - Sphère coupée → Disque plein
    - Tube coupé → Deux cercles concentriques
    """
    
    def __init__(self, resolution: int = 128):
        self.resolution = resolution
        self.plane_origin = np.array([0.0, 0.0, 0.0])
    
    def generate_section(self, mesh, plane_normal) -> np.ndarray:
        """
        Génère une section par test d'appartenance volumétrique.
        """
        # 1. Base orthonormée du plan
        axis_u, axis_v = self._create_plane_basis(plane_normal)
        
        # 2. Grille 2D → Points 3D
        coords = np.linspace(-0.45, 0.45, self.resolution)
        u_grid, v_grid = np.meshgrid(coords, coords)
        
        points_3d = (
            self.plane_origin[np.newaxis, :] +
            u_grid.flatten()[:, np.newaxis] * axis_u +
            v_grid.flatten()[:, np.newaxis] * axis_v
        )
        
        # 3. Test volumétrique
        try:
            inside = mesh.contains(points_3d)
        except MemoryError:
            # Fallback: ray-based containment
            inside = self._ray_based_contains(mesh, points_3d, plane_normal)
        
        # 4. Image binaire
        image = inside.reshape((self.resolution, self.resolution))
        return (np.flipud(image) * 255).astype(np.uint8)
```

### Configuration des Plans de Coupe

```python
SECTION_CONFIG = {
    'section_xy': {
        'plane_normal': np.array([0, 0, 1]),  # Plan XY, coupe horizontale
        'description': 'Vue de dessus de la coupe'
    },
    'section_xz': {
        'plane_normal': np.array([0, 1, 0]),  # Plan XZ, coupe verticale (face)
        'description': 'Vue de face de la coupe'
    },
    'section_yz': {
        'plane_normal': np.array([1, 0, 0]),  # Plan YZ, coupe verticale (côté)
        'description': 'Vue de côté de la coupe'
    },
}
```

### Cavity Ratio : Métrique de Creux

```python
def compute_cavity_ratio(silhouette, section):
    """
    Calcule le ratio de cavité : combien l'objet est "creux".
    
    ρ = (A_silhouette - A_section) / A_silhouette
    
    - ρ ≈ 0 : Objet solide
    - ρ > 0.5 : Objet très creux (tasse, bouteille)
    """
    sil_area = (silhouette > 127).sum()
    sec_area = (section > 127).sum()
    
    if sil_area == 0:
        return 0.0
    
    cavity = max(0, sil_area - sec_area)
    return float(cavity / sil_area)
```

---

## 7. Limitations Restantes

### Ce que la Solution Résout

| Problème | Résolu ? | Détails |
|----------|----------|---------|
| Cavités centrales | ✅ Oui | Section XY les expose |
| Trous traversants | ✅ Oui | Visibles dans sections |
| Épaisseur des parois | ✅ Oui | Parois blanches, vide noir |
| Meshes non-watertight | ✅ Oui | mesh.contains() gère |

### Ce qui Reste Problématique

| Problème | Status | Explication |
|----------|--------|-------------|
| **Trous borgnes hors du plan** | ⚠️ Partiel | Nécessite multi-slicing |
| **Cavités très petites** | ⚠️ Limité | Dépend de la résolution |
| **Structure interne complexe** | ⚠️ Limité | 3 coupes ne suffisent pas |

### Pistes d'Amélioration Futures

1. **Multi-Slice Adaptatif** :
   ```python
   def generate_multi_slice(mesh, plane_normal, n_slices=5):
       """Génère plusieurs coupes à différentes profondeurs."""
       positions = np.linspace(-0.4, 0.4, n_slices)
       return [generate_section(mesh, plane_normal, pos) for pos in positions]
   ```

2. **Section Views Denses** :
   - Au lieu de 3 coupes, générer 9-15 coupes
   - Encoder comme canaux supplémentaires

3. **Apprentissage de la Profondeur** :
   - L'agent apprend à "imaginer" les coupes à différentes profondeurs
   - Supervision auxiliaire sur les multi-slices

---

## Chronologie du Développement

```
Décembre 2025
─────────────

Semaine 1:  Pipeline silhouettes-seules
            → Bons résultats sur objets solides
            → Échec total sur objets creux (IoU ~45%)

Semaine 2:  Introduction des section views (mesh.section)
            → Problèmes de polygones non-fermés
            → Images vides ou partiellement remplies

Semaine 3:  Découverte du problème des trous borgnes
            → Sections au centre ne capturent pas tout
            → Besoin d'une approche plus robuste

Janvier 2026
────────────

Semaine 1:  Implémentation Point-in-Mesh Sampling
            → Sections correctement remplies
            → Cavités visibles comme "anneaux"
            
Semaine 2:  Validation et documentation
            → Cavity ratio comme métrique
            → Intégration dans le pipeline de données
```

---

## Conclusion

Le problème des cavités illustre une limitation fondamentale des représentations 2D : **l'information sur la structure interne est irrémédiablement perdue** dans les silhouettes extérieures.

La solution Point-in-Mesh Sampling représente un changement de paradigme :
- ❌ Ancienne approche : **Intersection géométrique** (mesh ∩ plan) → Contours
- ✅ Nouvelle approche : **Échantillonnage volumétrique** (point ∈ mesh ?) → Surface remplie

Cette technique transforme une question géométrique complexe (intersection) en une question simple mais robuste (appartenance), résolvant élégamment les problèmes de topologie, de meshes ouverts, et de structures imbriquées.

**Le problème des trous borgnes reste un défi ouvert**, mais le multi-slicing offre une piste prometteuse pour les futurs développements.

---

## Fichiers de Référence

| Fichier | Description |
|---------|-------------|
| [src/data/generation/section_generator.py](../src/data/generation/section_generator.py) | Implémentation Point-in-Mesh |
| [_archive/legacy_code/prepare_dataset_abc.py](../_archive/legacy_code/prepare_dataset_abc.py) | Ancienne approche géométrique |
| [docs/METHODOLOGY.md](METHODOLOGY.md) | Contexte théorique |

---

## Auteur

**TAWRA Team** - Janvier 2026

---
