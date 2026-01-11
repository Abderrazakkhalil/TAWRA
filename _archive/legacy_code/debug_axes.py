#!/usr/bin/env python3
"""
Debug des axes de projection OBB vs Silhouettes
================================================

Ce script crée un cube de test simple pour vérifier
l'alignement des axes entre les voxels 3D et les silhouettes 2D.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from pathlib import Path

def create_test_obb(center, extents, resolution=64):
    """Créer un OBB de test en voxels."""
    voxels = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    
    x_min = int((center[0] - extents[0]) * resolution)
    x_max = int((center[0] + extents[0]) * resolution)
    y_min = int((center[1] - extents[1]) * resolution)
    y_max = int((center[1] + extents[1]) * resolution)
    z_min = int((center[2] - extents[2]) * resolution)
    z_max = int((center[2] + extents[2]) * resolution)
    
    x_min, x_max = max(0, x_min), min(resolution, x_max)
    y_min, y_max = max(0, y_min), min(resolution, y_max)
    z_min, z_max = max(0, z_min), min(resolution, z_max)
    
    voxels[x_min:x_max, y_min:y_max, z_min:z_max] = 1.0
    return voxels


def project_voxels_to_silhouettes(voxels):
    """
    Projeter les voxels 3D en silhouettes 2D.
    
    Convention TAWRA (depuis prepare_dataset_abc.py):
    - voxels[x, y, z]
    - front/back: axis=2 (projeter sur XY)
    - left/right: axis=0 (projeter sur YZ)
    - top/bottom: axis=1 (projeter sur XZ)
    """
    resolution = voxels.shape[0]
    silhouettes = np.zeros((6, resolution, resolution), dtype=np.float32)
    
    # Convention exacte du dataset (voir prepare_dataset_abc.py ligne 299-305)
    # (axis_to_project, flip_horizontal, flip_vertical)
    view_projections = {
        0: (2, False, False),  # front:  axis=2, pas de flip
        1: (2, True, False),   # back:   axis=2, flip H
        2: (0, False, False),  # left:   axis=0, pas de flip
        3: (0, True, False),   # right:  axis=0, flip H
        4: (1, False, False),  # top:    axis=1, pas de flip
        5: (1, False, True),   # bottom: axis=1, flip V
    }
    
    for view_idx, (axis, flip_h, flip_v) in view_projections.items():
        proj = voxels.max(axis=axis)
        if flip_h:
            proj = np.flip(proj, axis=1)
        if flip_v:
            proj = np.flip(proj, axis=0)
        silhouettes[view_idx] = proj.astype(np.float32)
    
    return silhouettes


def load_real_silhouettes(asset_dir):
    """Charger les vraies silhouettes d'un asset."""
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    sil_dir = Path(asset_dir) / 'silhouettes'
    
    view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
    for i, name in enumerate(view_names):
        sil_path = sil_dir / f'{name}.png'
        if sil_path.exists():
            img = Image.open(sil_path).convert('L').resize((64, 64))
            silhouettes[i] = np.array(img) / 255.0
    
    return silhouettes


def load_real_voxels(asset_dir):
    """Charger les vrais voxels d'un asset."""
    npz_path = Path(asset_dir) / 'rl_data.npz'
    if npz_path.exists():
        data = np.load(npz_path)
        if 'voxel_grid' in data:
            return data['voxel_grid'].astype(np.float32)
        elif 'voxels' in data:
            return data['voxels'].astype(np.float32)
    return np.zeros((64, 64, 64), dtype=np.float32)


def visualize_debug(voxels, gt_silhouettes, projected_silhouettes, title="Debug Axes"):
    """Visualiser la comparaison pour debug."""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    view_names = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
    
    # Rangée 1: Silhouettes GT
    for i in range(6):
        ax = fig.add_subplot(3, 6, i + 1)
        ax.imshow(gt_silhouettes[i], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'GT {view_names[i]}', fontsize=9)
        ax.axis('off')
    
    # Rangée 2: Projections calculées
    for i in range(6):
        ax = fig.add_subplot(3, 6, 6 + i + 1)
        ax.imshow(projected_silhouettes[i], cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'Proj {view_names[i]}', fontsize=9)
        ax.axis('off')
    
    # Rangée 3: Superposition (GT en rouge, Proj en vert, intersection en jaune)
    for i in range(6):
        ax = fig.add_subplot(3, 6, 12 + i + 1)
        
        # Créer image RGB
        rgb = np.zeros((64, 64, 3))
        rgb[:, :, 0] = gt_silhouettes[i]  # Rouge = GT
        rgb[:, :, 1] = projected_silhouettes[i]  # Vert = Projection
        
        ax.imshow(rgb)
        
        # Calculer couverture
        gt_area = (gt_silhouettes[i] > 0.5).sum()
        if gt_area > 0:
            intersection = ((gt_silhouettes[i] > 0.5) & (projected_silhouettes[i] > 0.5)).sum()
            cov = intersection / gt_area * 100
        else:
            cov = 0
        
        ax.set_title(f'Overlap {cov:.0f}%', fontsize=9)
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


def main():
    print("="*70)
    print("DEBUG AXES - Vérification alignement Voxels 3D <-> Silhouettes 2D")
    print("="*70)
    
    # Test 1: OBB synthétique asymétrique
    print("\n[TEST 1] OBB Asymétrique pour vérifier les axes")
    print("-" * 50)
    
    # Créer un OBB non-centré et asymétrique pour voir les axes
    center = np.array([0.3, 0.5, 0.7])  # Décalé en X (gauche) et Z (arrière)
    extents = np.array([0.1, 0.2, 0.15])  # Différentes tailles
    
    print(f"  Center: {center}")
    print(f"  Extents: {extents}")
    
    voxels = create_test_obb(center, extents)
    projected = project_voxels_to_silhouettes(voxels)
    
    # Pour ce test, les GT = les projections (pour vérifier la méthode)
    visualize_debug(projected, projected, projected, 
                    "TEST 1: OBB Synthétique (devrait être 100% aligné)")
    
    # Test 2: Vraies données
    print("\n[TEST 2] Asset réel du dataset")
    print("-" * 50)
    
    data_dir = Path("D:/TAWRA_Dataset_V2")
    if data_dir.exists():
        assets = sorted([p for p in data_dir.iterdir() if p.is_dir()])
        if assets:
            asset_dir = assets[0]
            print(f"  Asset: {asset_dir.name}")
            
            gt_voxels = load_real_voxels(asset_dir)
            gt_silhouettes = load_real_silhouettes(asset_dir)
            
            # Projeter les voxels GT
            projected_from_voxels = project_voxels_to_silhouettes(gt_voxels)
            
            print(f"  Voxels occupés: {(gt_voxels > 0.5).sum():,}")
            
            visualize_debug(gt_voxels, gt_silhouettes, projected_from_voxels,
                           f"TEST 2: {asset_dir.name}\nGT Silhouettes vs Projections depuis Voxels")
            
            # Analyser les différences
            print("\n  Analyse des couvertures:")
            view_names = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
            for i, name in enumerate(view_names):
                gt_area = (gt_silhouettes[i] > 0.5).sum()
                proj_area = (projected_from_voxels[i] > 0.5).sum()
                if gt_area > 0:
                    intersection = ((gt_silhouettes[i] > 0.5) & (projected_from_voxels[i] > 0.5)).sum()
                    cov = intersection / gt_area * 100
                    print(f"    {name:6s}: GT={gt_area:5d}px, Proj={proj_area:5d}px, Coverage={cov:.1f}%")
    else:
        print("  Dataset non trouvé!")
    
    print("\n" + "="*70)
    print("Légende des couleurs dans la superposition:")
    print("  - ROUGE = Silhouette GT uniquement (non couvert)")
    print("  - VERT  = Projection OBB uniquement (dépassement)")
    print("  - JAUNE = Intersection (couverture correcte)")
    print("="*70)


if __name__ == '__main__':
    main()
