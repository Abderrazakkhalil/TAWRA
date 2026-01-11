#!/usr/bin/env python3
"""
Diagnostic Visual Hull - Vérification de l'alignement
=====================================================

Vérifie que le Visual Hull calculé depuis les silhouettes
est correctement aligné avec les voxels GT.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats


def load_asset(asset_dir: Path):
    """Charger un asset (silhouettes + voxels)."""
    # Load voxels
    npz_path = asset_dir / 'rl_data.npz'
    voxels = np.zeros((64, 64, 64), dtype=np.float32)
    
    if npz_path.exists():
        data = np.load(npz_path)
        if 'voxel_grid' in data:
            voxels = data['voxel_grid'].astype(np.float32)
        elif 'voxels' in data:
            voxels = data['voxels'].astype(np.float32)
    
    # Load silhouettes
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    sil_dir = asset_dir / 'silhouettes'
    
    view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
    for i, name in enumerate(view_names):
        sil_path = sil_dir / f'{name}.png'
        if sil_path.exists():
            img = Image.open(sil_path).convert('L').resize((64, 64))
            silhouettes[i] = np.array(img) / 255.0
    
    return silhouettes, voxels


def visualize_vh_comparison(gt_voxels, visual_hull, silhouettes, title=""):
    """Visualiser la comparaison GT vs Visual Hull."""
    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    # Row 1: 3D views
    ax1 = fig.add_subplot(2, 4, 1, projection='3d')
    occupied_gt = np.where(gt_voxels > 0.5)
    if len(occupied_gt[0]) > 0:
        ax1.scatter(occupied_gt[0], occupied_gt[1], occupied_gt[2], 
                   c='blue', alpha=0.3, s=1, label='GT')
    ax1.set_title(f'GT Voxels ({(gt_voxels > 0.5).sum():,})')
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    
    ax2 = fig.add_subplot(2, 4, 2, projection='3d')
    occupied_vh = np.where(visual_hull > 0.5)
    if len(occupied_vh[0]) > 0:
        ax2.scatter(occupied_vh[0], occupied_vh[1], occupied_vh[2],
                   c='red', alpha=0.3, s=1, label='VH')
    ax2.set_title(f'Visual Hull ({(visual_hull > 0.5).sum():,})')
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
    
    # Difference
    ax3 = fig.add_subplot(2, 4, 3, projection='3d')
    intersection = (gt_voxels > 0.5) & (visual_hull > 0.5)
    vh_only = (visual_hull > 0.5) & (gt_voxels <= 0.5)  # Excess (à sculter)
    gt_only = (gt_voxels > 0.5) & (visual_hull <= 0.5)  # Missing (erreur!)
    
    if intersection.sum() > 0:
        pts = np.where(intersection)
        ax3.scatter(pts[0], pts[1], pts[2], c='green', alpha=0.2, s=1, label='Intersection')
    if vh_only.sum() > 0:
        pts = np.where(vh_only)
        ax3.scatter(pts[0], pts[1], pts[2], c='orange', alpha=0.5, s=1, label='VH excess')
    if gt_only.sum() > 0:
        pts = np.where(gt_only)
        ax3.scatter(pts[0], pts[1], pts[2], c='red', alpha=0.8, s=1, label='GT missing')
    ax3.set_title('Intersection Analysis')
    ax3.legend(loc='upper left', fontsize=8)
    
    # Stats
    ax4 = fig.add_subplot(2, 4, 4)
    ax4.axis('off')
    
    gt_count = (gt_voxels > 0.5).sum()
    vh_count = (visual_hull > 0.5).sum()
    inter_count = intersection.sum()
    union_count = ((gt_voxels > 0.5) | (visual_hull > 0.5)).sum()
    
    iou = inter_count / union_count if union_count > 0 else 0
    coverage = inter_count / gt_count if gt_count > 0 else 0
    excess = vh_only.sum()
    missing = gt_only.sum()
    
    stats_text = f"""
    STATISTIQUES
    ============
    
    GT Voxels:     {gt_count:,}
    VH Voxels:     {vh_count:,}
    Intersection:  {inter_count:,}
    Union:         {union_count:,}
    
    IoU:           {iou:.1%}
    Coverage:      {coverage:.1%}
    
    VH Excess:     {excess:,} (à sculpter)
    GT Missing:    {missing:,} (ERREUR!)
    
    Le VH devrait contenir 100% du GT.
    Missing > 0 indique un problème d'axes.
    """
    ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    # Row 2: Silhouettes and projections
    view_names = ['Front', 'Back', 'Left', 'Right']
    for i, name in enumerate(view_names):
        ax = fig.add_subplot(2, 4, 5 + i)
        ax.imshow(silhouettes[i], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{name} Silhouette')
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'iou': iou,
        'coverage': coverage,
        'excess': excess,
        'missing': missing
    }


def main():
    print("="*70)
    print("DIAGNOSTIC VISUAL HULL")
    print("="*70)
    
    data_dir = Path("D:/TAWRA_Dataset_V2")
    assets = sorted([p for p in data_dir.iterdir() if p.is_dir()])[:3]
    
    all_stats = []
    
    for i, asset_dir in enumerate(assets):
        print(f"\n[{i+1}/{len(assets)}] {asset_dir.name}")
        print("-" * 50)
        
        silhouettes, gt_voxels = load_asset(asset_dir)
        
        # Compute Visual Hull
        sil_tensor = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_tensor, voxel_resolution=64)
        vh_np = vh.numpy()
        
        stats = visualize_vh_comparison(
            gt_voxels, vh_np, silhouettes,
            title=f"Asset {i+1}: {asset_dir.name}"
        )
        all_stats.append(stats)
        
        print(f"  IoU: {stats['iou']:.1%}")
        print(f"  Coverage: {stats['coverage']:.1%}")
        print(f"  Excess: {stats['excess']:,}")
        print(f"  Missing: {stats['missing']:,}")
        
        if stats['missing'] > 0:
            print(f"  ⚠️  ATTENTION: {stats['missing']} voxels GT manquants dans le VH!")
    
    # Résumé
    print("\n" + "="*70)
    print("RÉSUMÉ")
    print("="*70)
    avg_iou = np.mean([s['iou'] for s in all_stats])
    avg_coverage = np.mean([s['coverage'] for s in all_stats])
    total_missing = sum([s['missing'] for s in all_stats])
    
    print(f"IoU moyen: {avg_iou:.1%}")
    print(f"Coverage moyen: {avg_coverage:.1%}")
    print(f"Total voxels manquants: {total_missing:,}")
    
    if total_missing > 0:
        print("\n⚠️  PROBLÈME DÉTECTÉ:")
        print("   Le Visual Hull ne contient pas tous les voxels GT.")
        print("   Cela indique un problème d'alignement des axes de projection.")
    else:
        print("\n✓ Le Visual Hull contient correctement tous les voxels GT.")


if __name__ == '__main__':
    main()
