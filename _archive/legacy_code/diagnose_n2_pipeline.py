"""
TAWRA - Diagnostic et Visualisation du Pipeline N1+N2
======================================================

Script pour diagnostiquer et visualiser le pipeline complet
sur les données RÉELLES du dataset.

Usage:
    python diagnose_n2_pipeline.py --n1_checkpoint outputs/n1_stable/n1_final.pt

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
from pathlib import Path
from typing import Dict, Tuple, Optional

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import des modules
from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats


VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']


# =============================================================================
# N1 POLICY SIMPLIFIÉE
# =============================================================================

class N1PolicySimple(nn.Module):
    """Politique N1 simplifiée pour diagnostic."""
    
    def __init__(self):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(256 * 4, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(128, 9)
        self.actor_log_std = nn.Parameter(torch.tensor([-3.0] * 9))
        self.critic = nn.Linear(128, 1)
        
        # Action scales
        self.scales = torch.tensor([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    
    def forward(self, sils, obb):
        B = sils.shape[0]
        x = self.conv(sils)
        x = x.view(B, -1)
        sil_f = self.sil_fc(x)
        obb_f = self.obb_encoder(obb)
        combined = torch.cat([sil_f, obb_f], dim=-1)
        features = self.backbone(combined)
        mean = self.actor_mean(features)
        return mean


def load_n1_model(checkpoint_path: str, device: str = 'cpu') -> N1PolicySimple:
    """Charge le modèle N1."""
    model = N1PolicySimple()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if 'policy_state_dict' in checkpoint:
        state = checkpoint['policy_state_dict']
    elif 'state_dict' in checkpoint:
        state = checkpoint['state_dict']
    else:
        state = checkpoint
    
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def predict_obb(model: N1PolicySimple, silhouettes: np.ndarray, voxels: np.ndarray, 
                max_steps: int = 50, device: str = 'cpu') -> Dict:
    """Prédit l'OBB avec N1."""
    
    # Initialisation depuis les voxels
    occupied = np.where(voxels > 0.5)
    if len(occupied[0]) == 0:
        center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        extents = np.array([0.3, 0.3, 0.3], dtype=np.float32)
    else:
        res = voxels.shape[0]
        min_c = np.array([occupied[i].min() for i in range(3)])
        max_c = np.array([occupied[i].max() for i in range(3)])
        center = ((min_c + max_c) / 2.0 / res).astype(np.float32)
        extents = ((max_c - min_c + 1) / 2.0 / res).astype(np.float32)
        extents = np.clip(extents, 0.05, 0.5)
    
    rotation = np.zeros(3, dtype=np.float32)
    
    sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
    scales = model.scales.to(device)
    
    with torch.no_grad():
        for _ in range(max_steps):
            obb_params = np.concatenate([center, extents, rotation])
            obb_t = torch.from_numpy(obb_params).float().unsqueeze(0).to(device)
            
            mean = model(sil_t, obb_t)
            action = torch.tanh(mean) * scales
            action = action.squeeze(0).cpu().numpy()
            
            center = np.clip(center + action[:3], 0.05, 0.95)
            extents = np.clip(extents + action[3:6], 0.05, 0.5)
            rotation = np.clip(rotation + action[6:9], -np.pi/4, np.pi/4)
    
    return {'center': center, 'extents': extents, 'rotation': rotation}


def create_obb_voxels(obb: Dict, resolution: int = 64) -> np.ndarray:
    """Crée un masque voxel 3D à partir de l'OBB."""
    center = obb['center']
    extents = obb['extents']
    
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    inside = (
        (np.abs(X - center[0]) <= extents[0]) &
        (np.abs(Y - center[1]) <= extents[1]) &
        (np.abs(Z - center[2]) <= extents[2])
    )
    
    return inside.astype(np.float32)


def load_asset(asset_path: Path, resolution: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Charge un asset réel."""
    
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
        raise ValueError(f"No voxel data for {asset_path.name}")
    
    # Resize
    if voxels.shape[0] != resolution:
        voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
        voxels_t = F.interpolate(voxels_t, size=(resolution, resolution, resolution), mode='nearest')
        voxels = voxels_t.squeeze().numpy()
    
    # Silhouettes
    sil_dir = asset_path / 'silhouettes'
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    
    for i, name in enumerate(VIEW_NAMES):
        sil_path = sil_dir / f'{name}.png'
        if sil_path.exists():
            img = Image.open(sil_path).convert('L').resize((64, 64))
            silhouettes[i] = (np.array(img) / 255.0 > 0.5).astype(np.float32)
    
    return silhouettes, voxels


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict:
    """Calcule les métriques."""
    pred_b = pred > 0.5
    gt_b = gt > 0.5
    
    intersection = (pred_b & gt_b).sum()
    union = (pred_b | gt_b).sum()
    
    iou = intersection / max(union, 1)
    coverage = intersection / max(gt_b.sum(), 1)
    precision = intersection / max(pred_b.sum(), 1)
    
    return {
        'iou': float(iou),
        'coverage': float(coverage),
        'precision': float(precision),
        'pred_voxels': int(pred_b.sum()),
        'gt_voxels': int(gt_b.sum())
    }


def visualize_diagnostic(
    silhouettes: np.ndarray,
    voxels_gt: np.ndarray,
    obb: Dict,
    save_path: Optional[Path] = None
):
    """Visualise le diagnostic complet."""
    
    resolution = voxels_gt.shape[0]
    
    # Calcul Visual Hull
    sil_t = torch.from_numpy(silhouettes).float()
    vh = compute_visual_hull(sil_t, voxel_resolution=resolution).numpy()
    
    # Calcul OBB voxels
    obb_voxels = create_obb_voxels(obb, resolution)
    
    # VH masqué par OBB
    vh_masked = vh * obb_voxels
    
    # Métriques
    m_vh = compute_metrics(vh, voxels_gt)
    m_obb = compute_metrics(obb_voxels, voxels_gt)
    m_masked = compute_metrics(vh_masked, voxels_gt)
    
    print(f"\n{'='*60}")
    print("DIAGNOSTIC PIPELINE TAWRA")
    print(f"{'='*60}")
    print(f"\nGround Truth: {m_vh['gt_voxels']} voxels")
    print(f"\n[Visual Hull]")
    print(f"  IoU:      {m_vh['iou']:.4f}")
    print(f"  Coverage: {m_vh['coverage']:.2%}")
    print(f"  Voxels:   {m_vh['pred_voxels']}")
    print(f"\n[OBB seul]")
    print(f"  IoU:      {m_obb['iou']:.4f}")
    print(f"  Coverage: {m_obb['coverage']:.2%}")
    print(f"  Voxels:   {m_obb['pred_voxels']}")
    print(f"\n[VH ∩ OBB]")
    print(f"  IoU:      {m_masked['iou']:.4f}")
    print(f"  Coverage: {m_masked['coverage']:.2%}")
    print(f"  Voxels:   {m_masked['pred_voxels']}")
    print(f"\n[OBB params]")
    print(f"  Center:  {obb['center']}")
    print(f"  Extents: {obb['extents']}")
    print(f"  Rotation: {obb['rotation']}")
    
    # Figure
    fig = plt.figure(figsize=(16, 12))
    
    # Ligne 1: Silhouettes
    for i, name in enumerate(VIEW_NAMES):
        ax = fig.add_subplot(3, 6, i + 1)
        ax.imshow(silhouettes[i], cmap='gray')
        ax.set_title(name, fontsize=9)
        ax.axis('off')
    
    # Ligne 2: Comparaison 3D
    def plot_voxels(ax, voxels, title, color='blue', max_points=3000):
        ax.set_title(title, fontsize=9)
        if voxels.sum() > 0:
            indices = np.where(voxels > 0.5)
            n = len(indices[0])
            if n > max_points:
                idx = np.random.choice(n, max_points, replace=False)
                x, y, z = indices[0][idx], indices[1][idx], indices[2][idx]
            else:
                x, y, z = indices[0], indices[1], indices[2]
            ax.scatter(x, y, z, c=color, alpha=0.4, s=1)
        ax.set_xlim(0, resolution)
        ax.set_ylim(0, resolution)
        ax.set_zlim(0, resolution)
    
    ax1 = fig.add_subplot(3, 4, 5, projection='3d')
    plot_voxels(ax1, voxels_gt, f'GT\n({m_vh["gt_voxels"]} vox)', 'green')
    
    ax2 = fig.add_subplot(3, 4, 6, projection='3d')
    plot_voxels(ax2, vh, f'Visual Hull\nIoU={m_vh["iou"]:.3f}', 'blue')
    
    ax3 = fig.add_subplot(3, 4, 7, projection='3d')
    plot_voxels(ax3, obb_voxels, f'OBB (N1)\nIoU={m_obb["iou"]:.3f}', 'orange')
    
    ax4 = fig.add_subplot(3, 4, 8, projection='3d')
    plot_voxels(ax4, vh_masked, f'VH ∩ OBB\nIoU={m_masked["iou"]:.3f}', 'red')
    
    # Ligne 3: Projections 2D
    def proj(v, axis):
        return v.max(axis=axis)
    
    ax5 = fig.add_subplot(3, 4, 9)
    ax5.imshow(proj(voxels_gt, 2), cmap='Greens', alpha=0.7)
    ax5.contour(proj(vh, 2), levels=[0.5], colors='blue', linewidths=1)
    ax5.set_title('GT + VH contour\n(Proj XY)', fontsize=9)
    ax5.axis('off')
    
    ax6 = fig.add_subplot(3, 4, 10)
    ax6.imshow(proj(voxels_gt, 2), cmap='Greens', alpha=0.7)
    ax6.contour(proj(obb_voxels, 2), levels=[0.5], colors='orange', linewidths=1)
    ax6.set_title('GT + OBB contour\n(Proj XY)', fontsize=9)
    ax6.axis('off')
    
    ax7 = fig.add_subplot(3, 4, 11)
    # Overlap analysis
    excess = (vh > 0.5) & (voxels_gt < 0.5)  # VH - GT
    missing = (vh < 0.5) & (voxels_gt > 0.5)  # GT - VH
    correct = (vh > 0.5) & (voxels_gt > 0.5)  # Intersection
    
    overlay = np.zeros((resolution, resolution, 3))
    overlay[:, :, 1] = proj(correct, 2)  # Green = correct
    overlay[:, :, 0] = proj(excess, 2)   # Red = excess
    overlay[:, :, 2] = proj(missing, 2)  # Blue = missing
    
    ax7.imshow(overlay)
    ax7.set_title('VH Analysis\nG=OK R=Excess B=Missing', fontsize=9)
    ax7.axis('off')
    
    ax8 = fig.add_subplot(3, 4, 12)
    ax8.axis('off')
    text = f"""
    MÉTRIQUES RÉSUMÉ
    ────────────────
    
    Visual Hull:
      IoU = {m_vh['iou']:.4f}
      Coverage = {m_vh['coverage']:.2%}
      
    OBB (N1):
      IoU = {m_obb['iou']:.4f}
      Coverage = {m_obb['coverage']:.2%}
      
    VH ∩ OBB:
      IoU = {m_masked['iou']:.4f}
      Coverage = {m_masked['coverage']:.2%}
      
    ────────────────
    Excess (à sculpter):
      {int(excess.sum())} voxels
    """
    ax8.text(0.1, 0.9, text, transform=ax8.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('Diagnostic Pipeline TAWRA', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Sauvegardé: {save_path}")
    
    plt.show()
    
    return {
        'vh': m_vh,
        'obb': m_obb,
        'masked': m_masked
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Diagnostic Pipeline TAWRA")
    parser.add_argument('--n1_checkpoint', type=str, default='outputs/n1_stable/n1_final.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n_samples', type=int, default=3)
    parser.add_argument('--output_dir', type=str, default='outputs/diagnostic')
    parser.add_argument('--resolution', type=int, default=64)
    
    args = parser.parse_args()
    
    device = 'cpu'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Charger N1
    print("Chargement de N1...")
    n1_model = load_n1_model(args.n1_checkpoint, device)
    print("✓ N1 chargé")
    
    # Trouver les assets
    data_dir = Path(args.data_dir)
    assets = sorted([p for p in data_dir.iterdir() if p.is_dir()])[:args.n_samples]
    
    print(f"\nAnalyse de {len(assets)} assets...")
    
    all_metrics = []
    
    for i, asset_path in enumerate(assets):
        print(f"\n{'='*60}")
        print(f"Asset {i+1}/{len(assets)}: {asset_path.name}")
        print(f"{'='*60}")
        
        try:
            # Charger
            silhouettes, voxels = load_asset(asset_path, args.resolution)
            
            # Prédire OBB
            obb = predict_obb(n1_model, silhouettes, voxels, device=device)
            
            # Visualiser
            save_path = output_dir / f'diagnostic_{i+1}_{asset_path.name}.png'
            metrics = visualize_diagnostic(silhouettes, voxels, obb, save_path)
            all_metrics.append(metrics)
            
        except Exception as e:
            print(f"Erreur: {e}")
            continue
    
    # Résumé
    if all_metrics:
        print(f"\n{'='*60}")
        print("RÉSUMÉ GLOBAL")
        print(f"{'='*60}")
        
        avg_vh_iou = np.mean([m['vh']['iou'] for m in all_metrics])
        avg_obb_iou = np.mean([m['obb']['iou'] for m in all_metrics])
        avg_masked_iou = np.mean([m['masked']['iou'] for m in all_metrics])
        
        avg_vh_cov = np.mean([m['vh']['coverage'] for m in all_metrics])
        avg_obb_cov = np.mean([m['obb']['coverage'] for m in all_metrics])
        avg_masked_cov = np.mean([m['masked']['coverage'] for m in all_metrics])
        
        print(f"\nMoyennes sur {len(all_metrics)} assets:")
        print(f"  Visual Hull:  IoU={avg_vh_iou:.4f}, Coverage={avg_vh_cov:.2%}")
        print(f"  OBB (N1):     IoU={avg_obb_iou:.4f}, Coverage={avg_obb_cov:.2%}")
        print(f"  VH ∩ OBB:     IoU={avg_masked_iou:.4f}, Coverage={avg_masked_cov:.2%}")


if __name__ == "__main__":
    main()
