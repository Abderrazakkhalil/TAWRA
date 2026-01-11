#!/usr/bin/env python3
"""
Demo N2 Sculpting - Visualisation du processus de sculpture
============================================================

Ce script montre visuellement comment l'agent N2 sculpte le Visual Hull
pour reconstruire l'objet 3D original.

Author: TAWRA Team
"""

import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.geometry.visual_hull import compute_visual_hull
from core.rewards import N2RewardCalculator


def create_synthetic_shape(shape_type='sphere', resolution=32):
    """Crée une forme synthétique pour la démonstration."""
    res = resolution
    x = np.linspace(-1, 1, res)
    y = np.linspace(-1, 1, res)
    z = np.linspace(-1, 1, res)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    if shape_type == 'sphere':
        radius = 0.4
        voxels = (np.sqrt(X**2 + Y**2 + Z**2) < radius).astype(np.float32)
    elif shape_type == 'cube':
        size = 0.35
        voxels = ((np.abs(X) < size) & (np.abs(Y) < size) & (np.abs(Z) < size)).astype(np.float32)
    elif shape_type == 'ellipsoid':
        rx, ry, rz = 0.45, 0.3, 0.35
        voxels = ((X/rx)**2 + (Y/ry)**2 + (Z/rz)**2 < 1).astype(np.float32)
    else:
        # Forme complexe: soustraction de sphères
        r1, r2 = 0.45, 0.25
        sphere1 = np.sqrt(X**2 + Y**2 + Z**2) < r1
        sphere2 = np.sqrt((X-0.2)**2 + (Y-0.2)**2 + Z**2) < r2
        voxels = (sphere1 & ~sphere2).astype(np.float32)
    
    return voxels


def generate_silhouettes(voxels):
    """Génère les 6 silhouettes depuis les voxels GT."""
    res = voxels.shape[0]
    silhouettes = np.zeros((6, res, res), dtype=np.float32)
    
    # front/back: max projection along Z -> X-Y image
    silhouettes[0] = silhouettes[1] = voxels.max(axis=2)
    # left/right: max projection along X -> Y-Z image
    silhouettes[2] = silhouettes[3] = voxels.max(axis=0)
    # top/bottom: max projection along Y -> X-Z image
    silhouettes[4] = silhouettes[5] = voxels.max(axis=1)
    
    return silhouettes


def dilate_silhouettes(silhouettes, iterations=1):
    """Dilate les silhouettes pour créer du VH excédentaire."""
    from scipy.ndimage import binary_dilation
    struct = np.ones((3, 3))
    dilated = np.zeros_like(silhouettes)
    for i in range(6):
        dilated[i] = binary_dilation(silhouettes[i] > 0.5, structure=struct, iterations=iterations).astype(np.float32)
    return dilated


def compute_iou(pred, gt):
    """Calcule l'IoU entre prédiction et ground truth."""
    pred_bool = pred > 0.5
    gt_bool = gt > 0.5
    intersection = (pred_bool & gt_bool).sum()
    union = (pred_bool | gt_bool).sum()
    return intersection / (union + 1e-8)


def simulate_sculpting(gt_voxels, vh_voxels, n_steps=50):
    """Simule le processus de sculpture en retirant les voxels excédentaires."""
    current = vh_voxels.copy()
    gt_bool = gt_voxels > 0.5
    
    # Trouver les voxels excédentaires (VH mais pas GT)
    excess = (current > 0.5) & (~gt_bool)
    excess_coords = np.argwhere(excess)
    
    if len(excess_coords) == 0:
        return [current], [compute_iou(current, gt_voxels)]
    
    # Simuler la sculpture progressive
    states = [current.copy()]
    ious = [compute_iou(current, gt_voxels)]
    
    # Shuffle pour simuler un ordre aléatoire
    np.random.shuffle(excess_coords)
    
    voxels_per_step = max(1, len(excess_coords) // n_steps)
    
    for i in range(0, len(excess_coords), voxels_per_step):
        batch = excess_coords[i:i+voxels_per_step]
        for coord in batch:
            current[tuple(coord)] = 0
        
        states.append(current.copy())
        ious.append(compute_iou(current, gt_voxels))
    
    return states, ious


def plot_voxels_slice(ax, voxels, title, z_slice=None):
    """Affiche une coupe 2D des voxels."""
    if z_slice is None:
        z_slice = voxels.shape[2] // 2
    
    slice_data = voxels[:, :, z_slice]
    ax.imshow(slice_data.T, origin='lower', cmap='Blues', vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis('off')


def visualize_sculpting_demo():
    """Démonstration complète du processus de sculpture N2."""
    print("\n" + "="*60)
    print("DEMO: N2 Sculptor - Processus de Sculpture")
    print("="*60)
    
    # Créer différentes formes pour la démo
    shapes = ['sphere', 'ellipsoid', 'cube']
    
    fig = plt.figure(figsize=(18, 12))
    
    for idx, shape in enumerate(shapes):
        print(f"\n▶ Forme: {shape}")
        
        # 1. Créer GT
        gt = create_synthetic_shape(shape, resolution=32)
        print(f"  GT voxels: {(gt > 0.5).sum()}")
        
        # 2. Générer silhouettes (dilatées pour créer excès)
        sils = generate_silhouettes(gt)
        sils_dilated = dilate_silhouettes(sils, iterations=2)
        
        # 3. Calculer Visual Hull depuis silhouettes dilatées
        vh = compute_visual_hull(torch.from_numpy(sils_dilated), voxel_resolution=32)
        vh = vh.numpy()
        print(f"  VH voxels: {(vh > 0.5).sum()}")
        
        # 4. Calculer IoU initial
        iou_before = compute_iou(vh, gt)
        print(f"  IoU avant sculpture: {iou_before:.2%}")
        
        # 5. Simuler la sculpture
        states, ious = simulate_sculpting(gt, vh, n_steps=20)
        iou_after = ious[-1]
        print(f"  IoU après sculpture: {iou_after:.2%}")
        print(f"  Amélioration: +{(iou_after - iou_before)*100:.1f}%")
        
        # Visualisation
        z_slice = 16  # Coupe au milieu
        
        # GT
        ax1 = fig.add_subplot(3, 5, idx*5 + 1)
        plot_voxels_slice(ax1, gt, f'{shape.upper()}\nGround Truth', z_slice)
        
        # VH (avant)
        ax2 = fig.add_subplot(3, 5, idx*5 + 2)
        plot_voxels_slice(ax2, vh, f'Visual Hull\nIoU: {iou_before:.1%}', z_slice)
        
        # Milieu de sculpture
        mid_idx = len(states) // 2
        ax3 = fig.add_subplot(3, 5, idx*5 + 3)
        plot_voxels_slice(ax3, states[mid_idx], f'En cours...\nIoU: {ious[mid_idx]:.1%}', z_slice)
        
        # Après sculpture
        ax4 = fig.add_subplot(3, 5, idx*5 + 4)
        plot_voxels_slice(ax4, states[-1], f'Après sculpture\nIoU: {iou_after:.1%}', z_slice)
        
        # Courbe IoU
        ax5 = fig.add_subplot(3, 5, idx*5 + 5)
        ax5.plot(ious, 'b-', linewidth=2)
        ax5.axhline(y=0.9, color='g', linestyle='--', alpha=0.7, label='Target 90%')
        ax5.axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='Perfect')
        ax5.set_xlabel('Step')
        ax5.set_ylabel('IoU')
        ax5.set_title('Progression IoU')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        ax5.set_ylim([0, 1.05])
    
    plt.suptitle('N2 Sculptor: Visual Hull → Objet Reconstruit\n(Coupes 2D au milieu du volume)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Sauvegarder
    save_path = Path('outputs/n2_sculpting_demo.png')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()


def visualize_3d_comparison():
    """Visualisation 3D du processus de sculpture."""
    print("\n" + "="*60)
    print("DEMO 3D: Comparaison avant/après")
    print("="*60)
    
    # Créer une forme
    gt = create_synthetic_shape('ellipsoid', resolution=24)  # Plus petit pour 3D
    sils = generate_silhouettes(gt)
    sils_dilated = dilate_silhouettes(sils, iterations=2)
    vh = compute_visual_hull(torch.from_numpy(sils_dilated), voxel_resolution=24).numpy()
    
    # Simuler sculpture
    states, ious = simulate_sculpting(gt, vh, n_steps=30)
    
    fig = plt.figure(figsize=(16, 5))
    
    # 1. Ground Truth (vert)
    ax1 = fig.add_subplot(141, projection='3d')
    ax1.voxels(gt > 0.5, facecolors='green', edgecolors='darkgreen', alpha=0.6)
    ax1.set_title(f'Ground Truth\n{(gt>0.5).sum()} voxels')
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    
    # 2. Visual Hull (bleu, semi-transparent)
    ax2 = fig.add_subplot(142, projection='3d')
    ax2.voxels(vh > 0.5, facecolors='blue', edgecolors='darkblue', alpha=0.3)
    ax2.set_title(f'Visual Hull\nIoU: {ious[0]:.1%}')
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
    
    # 3. En cours de sculpture
    mid_state = states[len(states)//2]
    ax3 = fig.add_subplot(143, projection='3d')
    ax3.voxels(mid_state > 0.5, facecolors='orange', edgecolors='darkorange', alpha=0.5)
    ax3.set_title(f'Mi-parcours\nIoU: {ious[len(ious)//2]:.1%}')
    ax3.set_xlabel('X'); ax3.set_ylabel('Y'); ax3.set_zlabel('Z')
    
    # 4. Résultat final
    final_state = states[-1]
    ax4 = fig.add_subplot(144, projection='3d')
    ax4.voxels(final_state > 0.5, facecolors='red', edgecolors='darkred', alpha=0.6)
    ax4.set_title(f'Après Sculpture\nIoU: {ious[-1]:.1%}')
    ax4.set_xlabel('X'); ax4.set_ylabel('Y'); ax4.set_zlabel('Z')
    
    plt.suptitle('N2 Sculptor: Progression de la Reconstruction 3D', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = Path('outputs/n2_3d_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualisation 3D sauvegardée: {save_path}")
    
    plt.show()


def show_training_progress():
    """Affiche la progression de l'entraînement N2."""
    print("\n" + "="*60)
    print("Résultats d'Entraînement N2")
    print("="*60)
    
    model_path = Path("outputs/n2_test_fixed/n2_best.pt")
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        best_iou = checkpoint.get('best_iou', 0)
        episode = checkpoint.get('episode', 0)
        
        print(f"\n📊 Meilleur modèle: {model_path}")
        print(f"   ├─ Best IoU: {best_iou:.4f} ({best_iou*100:.2f}%)")
        print(f"   ├─ Épisode: {episode}")
        print(f"   └─ Target: 0.90 ({'✅ ATTEINT' if best_iou >= 0.9 else '❌ Non atteint'})")
        
        # Afficher progression graphique
        print("\n   Progression:")
        bar_width = 40
        progress = int(best_iou * bar_width)
        target_pos = int(0.9 * bar_width)
        
        bar = ['░'] * bar_width
        for i in range(progress):
            bar[i] = '█'
        bar[target_pos] = '|'  # Marquer le target
        
        print(f"   [{''.join(bar)}] {best_iou*100:.1f}%")
        print(f"    {'─' * target_pos}↑ Target 90%")
    else:
        print(f"❌ Modèle non trouvé: {model_path}")


def main():
    """Point d'entrée principal."""
    print("="*60)
    print("  N2 SCULPTOR - DÉMONSTRATION VISUELLE")
    print("="*60)
    
    # 1. Afficher résultats d'entraînement
    show_training_progress()
    
    # 2. Démo 2D avec coupes
    visualize_sculpting_demo()
    
    # 3. Démo 3D
    visualize_3d_comparison()
    
    print("\n" + "="*60)
    print("  DÉMONSTRATION TERMINÉE")
    print("="*60)


if __name__ == "__main__":
    main()
