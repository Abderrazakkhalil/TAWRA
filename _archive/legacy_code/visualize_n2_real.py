"""
TAWRA - Visualisation des résultats N2 sur données RÉELLES
============================================================

Visualise les résultats de N2 sur les données réelles du dataset,
en utilisant la sortie de N1.

Usage:
    python visualize_n2_real.py --n1_checkpoint outputs/n1_stable/n1_final.pt --n2_checkpoint outputs/n2_with_n1/n2_best.pt

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import des modules du script train_n2_with_n1
from scripts.train_n2_with_n1 import (
    N1Policy, 
    N2Policy, 
    create_obb_mask,
    SculptorConfig
)
from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats
from core.envs.n2_sculptor import N2SculptorEnv


VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']


def load_real_asset(asset_path: Path, resolution: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Charge un asset réel (silhouettes PNG + voxels)."""
    
    # Voxels
    npz_path = asset_path / 'rl_data.npz'
    voxel_path = asset_path / 'voxel_64.npy'
    
    voxels = None
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        if 'voxel_grid' in data:
            voxels = data['voxel_grid'].astype(np.float32)
    
    if voxels is None and voxel_path.exists():
        voxels = np.load(voxel_path).astype(np.float32)
    
    if voxels is None:
        raise ValueError(f"No voxel data found for {asset_path.name}")
    
    # Resize
    if voxels.shape[0] != resolution:
        voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
        voxels_t = F.interpolate(voxels_t, size=(resolution, resolution, resolution), mode='nearest')
        voxels = voxels_t.squeeze().numpy()
    
    # Silhouettes réelles
    sil_dir = asset_path / 'silhouettes'
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    
    for i, name in enumerate(VIEW_NAMES):
        sil_path = sil_dir / f'{name}.png'
        if sil_path.exists():
            img = Image.open(sil_path).convert('L').resize((64, 64))
            silhouettes[i] = (np.array(img) / 255.0 > 0.5).astype(np.float32)
        else:
            # Fallback
            if i < 2:
                silhouettes[i] = voxels.max(axis=2)
            elif i < 4:
                silhouettes[i] = voxels.max(axis=0)
            else:
                silhouettes[i] = voxels.max(axis=1)
    
    return silhouettes, voxels


def visualize_pipeline(
    asset_path: Path,
    n1_policy: N1Policy,
    n2_policy: Optional[N2Policy],
    device: str = 'cpu',
    resolution: int = 32,
    save_path: Optional[Path] = None
):
    """
    Visualise le pipeline complet:
    1. Silhouettes réelles
    2. OBB prédit par N1
    3. Visual Hull
    4. Visual Hull masqué par OBB
    5. Résultat sculpté par N2 (si disponible)
    6. Ground Truth
    """
    
    print(f"\n{'='*60}")
    print(f"Visualisation: {asset_path.name}")
    print(f"{'='*60}")
    
    # 1. Charger l'asset
    silhouettes, voxels_gt = load_real_asset(asset_path, resolution)
    print(f"✓ Asset chargé: voxels {voxels_gt.shape}, silhouettes {silhouettes.shape}")
    
    # 2. Prédire l'OBB avec N1
    with torch.no_grad():
        obb = n1_policy.predict_obb(silhouettes, voxels_gt, max_steps=50, device=device)
    print(f"✓ OBB prédit: center={obb['center']}, extents={obb['extents']}")
    
    # 3. Calculer le Visual Hull
    sil_t = torch.from_numpy(silhouettes).float()
    visual_hull = compute_visual_hull(sil_t, voxel_resolution=resolution)
    vh_np = visual_hull.numpy()
    
    # 4. Masque OBB
    obb_mask = create_obb_mask(obb, resolution)
    
    # 5. Visual Hull masqué
    vh_masked = vh_np * obb_mask
    
    # Stats
    gt_t = torch.from_numpy(voxels_gt).float()
    stats_vh = compute_visual_hull_stats(visual_hull, gt_t)
    stats_masked = compute_visual_hull_stats(torch.from_numpy(vh_masked), gt_t)
    
    print(f"✓ Visual Hull IoU: {stats_vh['iou']:.3f}, Coverage: {stats_vh['coverage']:.1%}")
    print(f"✓ VH+OBB IoU: {stats_masked['iou']:.3f}, Coverage: {stats_masked['coverage']:.1%}")
    
    # 6. Sculpter avec N2 (si disponible)
    sculpted = None
    if n2_policy is not None:
        config = SculptorConfig(
            voxel_resolution=resolution,
            use_coarse_to_fine=False,
            max_steps_per_episode=200,
            actions_per_step=16
        )
        env = N2SculptorEnv(config=config, device=device)
        env.load_asset(silhouettes, voxels_gt)
        obs, _ = env.reset()
        
        # Appliquer le masque OBB
        env.current_state = env.current_state * torch.from_numpy(obb_mask).float().to(device)
        env._update_boundary_mask()
        
        obb_flat = np.concatenate([obb['center'], obb['extents'], obb['rotation']]).astype(np.float32)
        
        # Exécuter N2
        n2_policy.eval()
        for step in range(100):
            obs = env._get_observation()
            
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obb_flat).float().unsqueeze(0).to(device)
            
            action_mask = np.zeros(n2_policy.max_valid_voxels, dtype=bool)
            num_valid = obs['num_valid'][0]
            action_mask[:num_valid] = True
            action_mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(device)
            
            if num_valid == 0:
                break
            
            with torch.no_grad():
                actions, _, _ = n2_policy.get_action(
                    voxels_t, mask_t, sil_t, obb_t, action_mask_t, num_valid,
                    deterministic=True
                )
            
            _, _, done, truncated, info = env.step(actions.cpu().numpy())
            if done or truncated:
                break
        
        sculpted = env.current_state.cpu().numpy()
        stats_sculpted = compute_visual_hull_stats(env.current_state, gt_t.to(device))
        print(f"✓ Sculpté IoU: {stats_sculpted['iou']:.3f}")
    
    # === VISUALISATION ===
    fig = plt.figure(figsize=(20, 12))
    
    # Ligne 1: Silhouettes réelles (6 vues)
    for i, name in enumerate(VIEW_NAMES):
        ax = fig.add_subplot(3, 6, i + 1)
        ax.imshow(silhouettes[i], cmap='gray')
        ax.set_title(f'{name}', fontsize=10)
        ax.axis('off')
    
    # Ligne 2: Comparaison 3D
    def plot_voxels_3d(ax, voxels, title, color='blue', alpha=0.3):
        ax.set_title(title, fontsize=10)
        if voxels.sum() > 0:
            # Sous-échantillonnage pour performance
            if voxels.sum() > 5000:
                indices = np.where(voxels > 0.5)
                n_points = len(indices[0])
                sample_idx = np.random.choice(n_points, min(5000, n_points), replace=False)
                x = indices[0][sample_idx]
                y = indices[1][sample_idx]
                z = indices[2][sample_idx]
            else:
                x, y, z = np.where(voxels > 0.5)
            ax.scatter(x, y, z, c=color, alpha=alpha, s=1)
        ax.set_xlim(0, resolution)
        ax.set_ylim(0, resolution)
        ax.set_zlim(0, resolution)
    
    # Ground Truth
    ax1 = fig.add_subplot(3, 4, 5, projection='3d')
    plot_voxels_3d(ax1, voxels_gt, 'Ground Truth', 'green', 0.5)
    
    # Visual Hull
    ax2 = fig.add_subplot(3, 4, 6, projection='3d')
    plot_voxels_3d(ax2, vh_np, f'Visual Hull\nIoU={stats_vh["iou"]:.3f}', 'blue', 0.3)
    
    # VH + OBB
    ax3 = fig.add_subplot(3, 4, 7, projection='3d')
    plot_voxels_3d(ax3, vh_masked, f'VH + OBB (N1)\nIoU={stats_masked["iou"]:.3f}', 'orange', 0.3)
    
    # Sculpté (si disponible)
    ax4 = fig.add_subplot(3, 4, 8, projection='3d')
    if sculpted is not None:
        plot_voxels_3d(ax4, sculpted, f'Sculpté (N2)\nIoU={stats_sculpted["iou"]:.3f}', 'red', 0.5)
    else:
        plot_voxels_3d(ax4, vh_masked, 'N2 non disponible', 'gray', 0.3)
    
    # Ligne 3: Comparaison 2D (projections)
    def project_voxels(voxels, axis):
        return voxels.max(axis=axis)
    
    ax5 = fig.add_subplot(3, 4, 9)
    ax5.imshow(project_voxels(voxels_gt, 2), cmap='Greens', alpha=0.7)
    ax5.imshow(project_voxels(vh_np, 2), cmap='Blues', alpha=0.3)
    ax5.set_title('GT (vert) vs VH (bleu)\nProjection XY')
    ax5.axis('off')
    
    ax6 = fig.add_subplot(3, 4, 10)
    ax6.imshow(project_voxels(voxels_gt, 2), cmap='Greens', alpha=0.7)
    ax6.imshow(project_voxels(vh_masked, 2), cmap='Oranges', alpha=0.3)
    ax6.set_title('GT vs VH+OBB\nProjection XY')
    ax6.axis('off')
    
    ax7 = fig.add_subplot(3, 4, 11)
    if sculpted is not None:
        ax7.imshow(project_voxels(voxels_gt, 2), cmap='Greens', alpha=0.7)
        ax7.imshow(project_voxels(sculpted, 2), cmap='Reds', alpha=0.3)
        ax7.set_title('GT vs Sculpté\nProjection XY')
    else:
        ax7.text(0.5, 0.5, 'N2 non disponible', ha='center', va='center', transform=ax7.transAxes)
    ax7.axis('off')
    
    # Métriques
    ax8 = fig.add_subplot(3, 4, 12)
    ax8.axis('off')
    metrics_text = f"""
    MÉTRIQUES
    ─────────────────
    Visual Hull:
      IoU: {stats_vh['iou']:.4f}
      Coverage: {stats_vh['coverage']:.1%}
      Excess: {stats_vh['excess_voxels']}
    
    VH + OBB (N1):
      IoU: {stats_masked['iou']:.4f}
      Coverage: {stats_masked['coverage']:.1%}
    """
    if sculpted is not None:
        metrics_text += f"""
    Sculpté (N2):
      IoU: {stats_sculpted['iou']:.4f}
        """
    ax8.text(0.1, 0.9, metrics_text, transform=ax8.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Pipeline TAWRA - {asset_path.name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Sauvegardé: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualisation N2 sur données réelles")
    parser.add_argument('--n1_checkpoint', type=str, default='outputs/n1_stable/n1_final.pt',
                        help='Checkpoint N1')
    parser.add_argument('--n2_checkpoint', type=str, default=None,
                        help='Checkpoint N2 (optionnel)')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2',
                        help='Dataset path')
    parser.add_argument('--n_samples', type=int, default=3,
                        help='Nombre d\'échantillons à visualiser')
    parser.add_argument('--output_dir', type=str, default='outputs/visualizations',
                        help='Dossier de sortie')
    parser.add_argument('--device', type=str, default='cpu')
    
    args = parser.parse_args()
    
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Charger N1
    print("Chargement de N1...")
    n1_policy = N1Policy()
    checkpoint = torch.load(args.n1_checkpoint, map_location=device)
    if 'policy_state_dict' in checkpoint:
        n1_policy.load_state_dict(checkpoint['policy_state_dict'])
    elif 'state_dict' in checkpoint:
        n1_policy.load_state_dict(checkpoint['state_dict'])
    else:
        n1_policy.load_state_dict(checkpoint)
    n1_policy.to(device)
    n1_policy.eval()
    print("✓ N1 chargé")
    
    # Charger N2 (si disponible)
    n2_policy = None
    if args.n2_checkpoint and Path(args.n2_checkpoint).exists():
        print("Chargement de N2...")
        n2_policy = N2Policy(max_valid_voxels=32**2 * 10, actions_per_step=16)
        checkpoint = torch.load(args.n2_checkpoint, map_location=device)
        if 'policy_state_dict' in checkpoint:
            n2_policy.load_state_dict(checkpoint['policy_state_dict'])
        else:
            n2_policy.load_state_dict(checkpoint)
        n2_policy.to(device)
        n2_policy.eval()
        print("✓ N2 chargé")
    else:
        print("⚠ N2 non disponible, visualisation sans sculpting")
    
    # Trouver les assets
    data_dir = Path(args.data_dir)
    assets = sorted([p for p in data_dir.iterdir() if p.is_dir()])[:args.n_samples]
    
    # Output dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Visualiser
    for i, asset_path in enumerate(assets):
        save_path = output_dir / f'real_pipeline_{i+1}_{asset_path.name}.png'
        visualize_pipeline(
            asset_path, 
            n1_policy, 
            n2_policy, 
            device=device,
            save_path=save_path
        )


if __name__ == "__main__":
    main()
