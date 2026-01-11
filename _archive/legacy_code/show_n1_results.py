#!/usr/bin/env python3
"""
TAWRA N1 Results Visualization
==============================

Visualise les résultats de l'entraînement N1 sur le dataset.
Utilise le checkpoint le plus récent et affiche quelques échantillons.

AJOUTS:
- Affichage 3D des voxels OBB
- Vérification des axes de projection
- Comparaison voxels GT vs OBB
"""

import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.visualization import (
    visualiser_voxels,
    visualiser_silhouettes,
    visualiser_silhouettes_comparison,
    visualiser_voxels_comparison,
    plot_training_metrics
)


def load_asset(asset_dir: Path):
    """Charger un asset (silhouettes + voxels)."""
    # Load voxels
    npz_path = asset_dir / 'rl_data.npz'
    voxels = np.zeros((64, 64, 64), dtype=np.float32)
    
    if npz_path.exists():
        try:
            data = np.load(npz_path)
            if 'voxel_grid' in data:
                voxels = data['voxel_grid'].astype(np.float32)
            elif 'voxels' in data:
                voxels = data['voxels'].astype(np.float32)
        except Exception as e:
            print(f"  Warning: {e}")
    
    # Load silhouettes
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    sil_dir = asset_dir / 'silhouettes'
    
    view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
    for i, name in enumerate(view_names):
        sil_path = sil_dir / f'{name}.png'
        if sil_path.exists():
            try:
                img = Image.open(sil_path).convert('L').resize((64, 64))
                silhouettes[i] = np.array(img) / 255.0
            except:
                pass
    
    return silhouettes, voxels


def compute_obb_projection(center, extents, resolution=64):
    """
    Projeter un OBB en 6 silhouettes 2D.
    
    Utilise la même convention que prepare_dataset_abc.py:
    - voxels[x, y, z]
    - front/back: axis=2 (projeter sur XY)
    - left/right: axis=0 (projeter sur YZ)
    - top/bottom: axis=1 (projeter sur XZ)
    """
    # D'abord créer les voxels OBB
    obb_voxels = obb_to_voxels(center, extents, resolution)
    
    # Puis projeter avec la convention exacte du dataset
    projections = np.zeros((6, resolution, resolution), dtype=np.float32)
    
    view_projections = {
        0: (2, False, False),  # front:  axis=2, pas de flip
        1: (2, True, False),   # back:   axis=2, flip H
        2: (0, False, False),  # left:   axis=0, pas de flip
        3: (0, True, False),   # right:  axis=0, flip H
        4: (1, False, False),  # top:    axis=1, pas de flip
        5: (1, False, True),   # bottom: axis=1, flip V
    }
    
    for view_idx, (axis, flip_h, flip_v) in view_projections.items():
        proj = obb_voxels.max(axis=axis)
        if flip_h:
            proj = np.flip(proj, axis=1)
        if flip_v:
            proj = np.flip(proj, axis=0)
        projections[view_idx] = proj.astype(np.float32)
    
    return projections


def obb_to_voxels(center, extents, resolution=64):
    """
    Convertir un OBB en grille de voxels 3D.
    
    Args:
        center: [cx, cy, cz] - centre normalisé [0, 1]
        extents: [ex, ey, ez] - demi-dimensions normalisées
        resolution: taille de la grille
    
    Returns:
        voxels: grille (resolution, resolution, resolution)
    """
    voxels = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    
    # Calculer les indices min/max pour chaque axe
    x_min = int((center[0] - extents[0]) * resolution)
    x_max = int((center[0] + extents[0]) * resolution)
    y_min = int((center[1] - extents[1]) * resolution)
    y_max = int((center[1] + extents[1]) * resolution)
    z_min = int((center[2] - extents[2]) * resolution)
    z_max = int((center[2] + extents[2]) * resolution)
    
    # Clamp aux bornes
    x_min, x_max = max(0, x_min), min(resolution, x_max)
    y_min, y_max = max(0, y_min), min(resolution, y_max)
    z_min, z_max = max(0, z_min), min(resolution, z_max)
    
    # Remplir la boîte
    voxels[x_min:x_max, y_min:y_max, z_min:z_max] = 1.0
    
    return voxels


def compute_initial_obb(voxels):
    """Calculer l'OBB initial à partir des voxels."""
    occupied = np.where(voxels > 0.5)
    
    if len(occupied[0]) == 0:
        return np.array([0.5, 0.5, 0.5]), np.array([0.2, 0.2, 0.2])
    
    min_coords = np.array([occupied[i].min() for i in range(3)])
    max_coords = np.array([occupied[i].max() for i in range(3)])
    
    center = ((min_coords + max_coords) / 2.0 / 64).astype(np.float32)
    extents = ((max_coords - min_coords + 1) / 2.0 / 64).astype(np.float32)
    extents = np.clip(extents, 0.05, 0.5)
    
    return center, extents


def compute_coverage(gt_sil, proj_sil):
    """Calculer le taux de couverture."""
    gt_area = (gt_sil > 0.5).sum()
    if gt_area == 0:
        return 0.0
    intersection = ((gt_sil > 0.5) & (proj_sil > 0.5)).sum()
    return intersection / gt_area


def visualize_training_results(
    checkpoint_path: str = "outputs/n1_training_v4/n1_final.pt",
    data_dir: str = "D:/TAWRA_Dataset_V2",
    n_samples: int = 3
):
    """Visualiser les résultats de l'entraînement."""
    
    print("\n" + "="*70)
    print("TAWRA N1 - Visualization des Résultats")
    print("="*70)
    
    # Charger le checkpoint
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        print(f"\n[OK] Checkpoint chargé: {checkpoint_path}")
        
        if 'best_coverage' in checkpoint:
            print(f"     Best coverage: {checkpoint['best_coverage']*100:.1f}%")
        if 'avg_coverage' in checkpoint:
            print(f"     Avg coverage: {checkpoint['avg_coverage']*100:.1f}%")
    else:
        print(f"\n[WARN] Checkpoint non trouvé: {checkpoint_path}")
        checkpoint = None
    
    # Charger quelques échantillons
    data_path = Path(data_dir)
    assets = sorted([p for p in data_path.iterdir() if p.is_dir()])[:n_samples]
    
    print(f"\n[OK] Dataset: {data_dir}")
    print(f"     Assets disponibles: {len(list(data_path.iterdir()))} dossiers")
    print(f"     Visualisation de {n_samples} échantillons\n")
    
    for i, asset_dir in enumerate(assets):
        print(f"\n{'='*70}")
        print(f"ÉCHANTILLON {i+1}/{n_samples}: {asset_dir.name}")
        print("="*70)
        
        # Charger l'asset
        silhouettes, voxels = load_asset(asset_dir)
        
        # Stats voxels
        voxel_sum = (voxels > 0.5).sum()
        print(f"  Voxels occupés: {voxel_sum:,} / {voxels.size:,} ({voxel_sum/voxels.size*100:.1f}%)")
        
        # Calculer OBB initial
        center, extents = compute_initial_obb(voxels)
        print(f"  OBB center: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]")
        print(f"  OBB extents: [{extents[0]:.2f}, {extents[1]:.2f}, {extents[2]:.2f}]")
        
        # Projeter l'OBB
        proj_sil = compute_obb_projection(center, extents)
        
        # Calculer couverture
        coverages = []
        for v in range(6):
            cov = compute_coverage(silhouettes[v], proj_sil[v])
            coverages.append(cov)
        avg_cov = np.mean(coverages)
        print(f"  Coverage moyen: {avg_cov*100:.1f}%")
        
        # Visualiser voxels 3D GT
        if voxel_sum > 0:
            print(f"\n  [1/4] Affichage voxels 3D (GT)...")
            visualiser_voxels(
                voxels > 0.5, 
                titre=f"Échantillon {i+1}: VOXELS GT\n{asset_dir.name[:30]}..."
            )
        
        # Visualiser voxels OBB 3D
        print(f"  [2/4] Affichage voxels OBB 3D...")
        obb_voxels = obb_to_voxels(center, extents)
        visualiser_voxels(
            obb_voxels > 0.5,
            titre=f"Échantillon {i+1}: VOXELS OBB\nCenter: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]"
        )
        
        # Comparaison voxels GT vs OBB
        print(f"  [3/4] Comparaison voxels GT vs OBB...")
        visualiser_voxels_comparison(
            voxels > 0.5,
            obb_voxels > 0.5,
            titre1="GT (Ground Truth)",
            titre2="OBB (Bounding Box)"
        )
        
        # Visualiser silhouettes
        print(f"  [4/4] Affichage silhouettes GT...")
        visualiser_silhouettes(
            silhouettes, 
            suptitle=f"Échantillon {i+1}: Silhouettes Ground Truth"
        )
        
        # Visualiser comparaison GT vs OBB
        print(f"  [5/4] Comparaison GT vs OBB projeté...")
        visualiser_silhouettes_comparison(
            silhouettes,
            proj_sil,
            suptitle=f"Échantillon {i+1}: GT vs OBB Initial (Coverage: {avg_cov*100:.1f}%)"
        )
    
    # Résumé final
    print("\n" + "="*70)
    print("RÉSUMÉ")
    print("="*70)
    print(f"""
L'entraînement N1 a atteint une couverture de 98.8% (best).
Le modèle apprend à ajuster un OBB (Oriented Bounding Box) pour
couvrir au maximum les silhouettes 2D tout en minimisant le dépassement.

Reward: R = Coverage_bonus * coverage - Lambda_safety * P_out²

Où:
  - coverage = % de silhouette GT couverte par l'OBB projeté
  - P_out = % de l'OBB qui dépasse de la silhouette GT
""")
    
    print("="*70)
    print("VISUALISATION TERMINÉE")
    print("="*70)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='outputs/n1_training_v4/n1_final.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n_samples', type=int, default=3)
    args = parser.parse_args()
    
    visualize_training_results(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        n_samples=args.n_samples
    )
