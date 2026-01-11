"""
TAWRA N2 Training Simplifié (Sans OBB)
======================================

Entraîne N2 directement sur le Visual Hull sans le masque OBB.
C'est plus simple et permet de vérifier que N2 fonctionne.

Usage:
    python scripts/train_n2_simple.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 20000

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from PIL import Image

from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats


VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']


# =============================================================================
# ENVIRONNEMENT N2 SIMPLIFIÉ
# =============================================================================

class N2EnvSimple:
    """
    Environnement N2 simplifié pour le sculpting.
    
    L'agent part du Visual Hull et doit retirer les voxels excédentaires.
    """
    
    def __init__(self, resolution: int = 32, max_steps: int = 200, actions_per_step: int = 8):
        self.resolution = resolution
        self.max_steps = max_steps
        self.actions_per_step = actions_per_step
        
        self.gt_voxels = None
        self.gt_silhouettes = None
        self.current_state = None
        self.visual_hull = None
        self.excess_mask = None  # Voxels qu'on peut sculpter (VH - GT)
        
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        """Charge un asset."""
        # Resize si nécessaire
        if voxels.shape[0] != self.resolution:
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
            voxels_t = F.interpolate(voxels_t, size=(self.resolution,)*3, mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        self.gt_voxels = voxels.astype(np.float32)
        self.gt_silhouettes = silhouettes.astype(np.float32)
        
        # Compute Visual Hull
        sil_t = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=self.resolution)
        self.visual_hull = vh.numpy()
        
        # Mask des voxels excédentaires (qu'on doit sculpter)
        self.excess_mask = (self.visual_hull > 0.5) & (self.gt_voxels < 0.5)
    
    def reset(self) -> Dict:
        """Reset l'environnement."""
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
        
        # Partir du Visual Hull
        self.current_state = self.visual_hull.copy()
        
        obs = self._get_obs()
        
        # Stats initiales
        iou = self._compute_iou()
        excess_remaining = self._count_excess()
        
        info = {
            'initial_iou': iou,
            'excess_voxels': excess_remaining
        }
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """Exécute une action."""
        self.current_step += 1
        
        # Calculer IoU avant
        iou_before = self._compute_iou()
        
        # Appliquer l'action
        reward = self._apply_actions(action)
        
        # Calculer IoU après
        iou_after = self._compute_iou()
        delta_iou = iou_after - iou_before
        
        # Bonus pour amélioration de l'IoU
        iou_bonus = delta_iou * 100
        total_reward = reward + iou_bonus
        
        # Termination
        excess_remaining = self._count_excess()
        terminated = excess_remaining == 0 or iou_after >= 0.95
        truncated = self.current_step >= self.max_steps
        
        if terminated and excess_remaining == 0:
            total_reward += 50  # Bonus de completion
        
        obs = self._get_obs()
        info = {
            'step': self.current_step,
            'iou': iou_after,
            'delta_iou': delta_iou,
            'excess_remaining': excess_remaining,
            'total_carved': self.total_carved,
            'correct_carved': self.correct_carved,
            'wrong_carved': self.wrong_carved,
            'precision': self.correct_carved / max(1, self.total_carved)
        }
        
        return obs, total_reward, terminated, truncated, info
    
    def _apply_actions(self, action: np.ndarray) -> float:
        """Applique les actions de sculpting."""
        reward = 0.0
        valid_indices = self._get_valid_indices()
        
        if len(valid_indices) == 0:
            return 0.0
        
        for a in action:
            if a >= len(valid_indices):
                continue
            
            flat_idx = valid_indices[a]
            x = flat_idx // (self.resolution * self.resolution)
            y = (flat_idx // self.resolution) % self.resolution
            z = flat_idx % self.resolution
            
            if self.current_state[x, y, z] < 0.5:
                continue  # Déjà sculpté
            
            # Sculpter
            self.current_state[x, y, z] = 0
            self.total_carved += 1
            
            # Vérifier si c'est correct
            if self.gt_voxels[x, y, z] > 0.5:
                # ERREUR! On a sculpté un voxel GT
                reward -= 5.0
                self.wrong_carved += 1
            else:
                # Correct! C'était un voxel excédentaire
                reward += 1.0
                self.correct_carved += 1
        
        return reward
    
    def _get_valid_indices(self) -> np.ndarray:
        """Retourne les indices des voxels sculptables (boundary excess)."""
        # Boundary = voxels à la frontière
        filled = self.current_state > 0.5
        excess = filled & (self.gt_voxels < 0.5)  # Excès
        
        # Trouver la boundary via dilation
        from scipy.ndimage import binary_dilation
        dilated = binary_dilation(~filled)  # Dilater le vide
        boundary = filled & dilated  # Voxels pleins adjacents au vide
        
        # Intersecter avec excess pour ne proposer que des voxels sûrs
        valid = boundary & excess
        
        # Convertir en indices
        indices = np.where(valid.flatten())[0]
        return indices
    
    def _get_obs(self) -> Dict:
        """Retourne l'observation."""
        valid_indices = self._get_valid_indices()
        
        return {
            'voxels': self.current_state,
            'silhouettes': self.gt_silhouettes,
            'valid_indices': valid_indices,
            'num_valid': len(valid_indices)
        }
    
    def _compute_iou(self) -> float:
        """Calcule l'IoU."""
        pred = self.current_state > 0.5
        gt = self.gt_voxels > 0.5
        
        intersection = (pred & gt).sum()
        union = (pred | gt).sum()
        
        return float(intersection / max(union, 1))
    
    def _count_excess(self) -> int:
        """Compte les voxels excédentaires restants."""
        pred = self.current_state > 0.5
        gt = self.gt_voxels > 0.5
        excess = pred & ~gt
        return int(excess.sum())


# =============================================================================
# POLITIQUE N2 SIMPLIFIÉE
# =============================================================================

class N2PolicySimple(nn.Module):
    """Politique N2 simplifiée."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000, actions_per_step: int = 8):
        super().__init__()
        
        self.resolution = resolution
        self.max_valid = max_valid
        self.actions_per_step = actions_per_step
        
        # Encoder 3D pour voxels
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((2, 2, 2))
        )
        
        # Encoder 2D pour silhouettes
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Backbone
        voxel_dim = 64 * 8  # 64 * 2^3
        sil_dim = 64 * 16   # 64 * 4^2
        
        self.backbone = nn.Sequential(
            nn.Linear(voxel_dim + sil_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Actor et Critic
        self.actor = nn.Linear(128, max_valid)
        self.critic = nn.Linear(128, 1)
    
    def forward(self, voxels: torch.Tensor, silhouettes: torch.Tensor):
        """Forward pass."""
        B = voxels.shape[0]
        
        # Encoder
        v = self.voxel_encoder(voxels.unsqueeze(1))
        v = v.view(B, -1)
        
        s = self.sil_encoder(silhouettes)
        s = s.view(B, -1)
        
        # Backbone
        combined = torch.cat([v, s], dim=1)
        features = self.backbone(combined)
        
        # Outputs
        logits = self.actor(features)
        value = self.critic(features)
        
        return logits, value
    
    def get_action(self, voxels, silhouettes, num_valid, deterministic=False):
        """Sélectionne une action."""
        if num_valid == 0:
            actions = torch.zeros(self.actions_per_step, dtype=torch.long)
            log_probs = torch.zeros(self.actions_per_step)
            _, value = self(voxels.unsqueeze(0), silhouettes.unsqueeze(0))
            return actions, log_probs, value.squeeze()
        
        logits, value = self(voxels.unsqueeze(0), silhouettes.unsqueeze(0))
        
        # Masquer les logits invalides
        valid_logits = logits[0, :num_valid]
        probs = F.softmax(valid_logits, dim=0)
        probs = probs.clamp(min=1e-8)
        probs = probs / probs.sum()
        
        n_actions = min(self.actions_per_step, num_valid)
        
        if deterministic:
            _, actions = torch.topk(probs, n_actions)
            log_probs = torch.log(probs[actions] + 1e-8)
        else:
            actions = []
            log_probs = []
            current_probs = probs.clone()
            
            for _ in range(n_actions):
                current_probs = current_probs.clamp(min=1e-8)
                current_probs = current_probs / current_probs.sum()
                
                dist = Categorical(probs=current_probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                
                actions.append(action)
                log_probs.append(log_prob)
                current_probs[action] = 0
            
            actions = torch.stack(actions)
            log_probs = torch.stack(log_probs)
        
        # Padding si nécessaire
        if n_actions < self.actions_per_step:
            pad = self.actions_per_step - n_actions
            actions = torch.cat([actions, torch.zeros(pad, dtype=torch.long)])
            log_probs = torch.cat([log_probs, torch.zeros(pad)])
        
        return actions, log_probs, value.squeeze()


# =============================================================================
# DATA LOADER
# =============================================================================

class DataLoader:
    """Chargeur de données simple."""
    
    def __init__(self, data_dir: str, resolution: int = 32):
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        self.assets = self._find_assets()
        self.idx = 0
        print(f"Trouvé {len(self.assets)} assets")
    
    def _find_assets(self):
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        return sorted(assets)
    
    def load_next(self) -> Tuple[np.ndarray, np.ndarray]:
        """Charge le prochain asset."""
        if not self.assets:
            raise ValueError("Pas d'assets trouvés")
        
        path = self.assets[self.idx % len(self.assets)]
        self.idx += 1
        
        # Voxels
        npz = path / 'rl_data.npz'
        npy = path / 'voxel_64.npy'
        
        voxels = None
        if npz.exists():
            data = np.load(npz, allow_pickle=True)
            if 'voxel_grid' in data:
                voxels = data['voxel_grid']
        if voxels is None and npy.exists():
            voxels = np.load(npy)
        if voxels is None:
            voxels = np.zeros((64, 64, 64))
        
        # Silhouettes
        sil_dir = path / 'silhouettes'
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        for i, name in enumerate(VIEW_NAMES):
            sil_path = sil_dir / f'{name}.png'
            if sil_path.exists():
                img = Image.open(sil_path).convert('L').resize((64, 64))
                silhouettes[i] = (np.array(img) / 255.0 > 0.5).astype(np.float32)
        
        return silhouettes, voxels.astype(np.float32)


# =============================================================================
# TRAINING
# =============================================================================

def train(
    data_dir: str,
    output_dir: str = 'outputs/n2_simple',
    timesteps: int = 20000,
    resolution: int = 32,
    lr: float = 3e-4,
    gamma: float = 0.99,
    log_interval: int = 5
):
    """Entraîne N2 de manière simple."""
    
    print(f"\n{'='*60}")
    print("TAWRA N2 Training Simplifié")
    print(f"{'='*60}")
    print(f"Data: {data_dir}")
    print(f"Resolution: {resolution}³")
    print(f"Timesteps: {timesteps}")
    
    # Setup
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Composants
    loader = DataLoader(data_dir, resolution)
    env = N2EnvSimple(resolution=resolution, max_steps=200, actions_per_step=8)
    policy = N2PolicySimple(resolution=resolution, max_valid=5000, actions_per_step=8)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    
    # Métriques
    metrics = {
        'rewards': [],
        'iou': [],
        'precision': []
    }
    
    best_iou = 0.0
    total_steps = 0
    n_episodes = 0
    start_time = time.time()
    
    # Premier asset
    silhouettes, voxels = loader.load_next()
    env.load_asset(silhouettes, voxels)
    obs, info = env.reset()
    print(f"Initial IoU: {info['initial_iou']:.3f}, Excess: {info['excess_voxels']}")
    
    print(f"\n{'='*60}")
    print("Démarrage...")
    print(f"{'='*60}\n")
    
    episode_reward = 0
    
    while total_steps < timesteps:
        # Tenseurs
        voxels_t = torch.from_numpy(obs['voxels']).float()
        sil_t = torch.from_numpy(obs['silhouettes']).float()
        num_valid = obs['num_valid']
        
        # Action
        with torch.no_grad():
            actions, log_probs, value = policy.get_action(voxels_t, sil_t, num_valid)
        
        # Step
        next_obs, reward, terminated, truncated, info = env.step(actions.numpy())
        done = terminated or truncated
        
        episode_reward += reward
        total_steps += 1
        
        if done:
            n_episodes += 1
            final_iou = info['iou']
            precision = info['precision']
            
            metrics['rewards'].append(episode_reward)
            metrics['iou'].append(final_iou)
            metrics['precision'].append(precision)
            
            # Best model
            if final_iou > best_iou:
                best_iou = final_iou
                torch.save({
                    'policy_state_dict': policy.state_dict(),
                    'best_iou': best_iou,
                    'episode': n_episodes
                }, output_path / 'n2_best.pt')
                print(f"*** Nouveau Best IoU: {best_iou:.4f} ***")
            
            # Log
            if n_episodes % log_interval == 0:
                recent_iou = np.mean(metrics['iou'][-log_interval:])
                recent_prec = np.mean(metrics['precision'][-log_interval:])
                fps = total_steps / (time.time() - start_time)
                
                print(f"Ep {n_episodes:4d} | Step {total_steps:6d} | "
                      f"IoU: {recent_iou:.3f} | Prec: {recent_prec:.2%} | "
                      f"Best: {best_iou:.3f} | FPS: {fps:.0f}")
            
            # Nouvel asset
            silhouettes, voxels = loader.load_next()
            env.load_asset(silhouettes, voxels)
            obs, _ = env.reset()
            episode_reward = 0
        else:
            obs = next_obs
        
        # Simple policy gradient update (REINFORCE)
        if done and n_episodes % 5 == 0:
            # Update simple basé sur le reward moyen
            optimizer.zero_grad()
            
            voxels_t = torch.from_numpy(obs['voxels']).float()
            sil_t = torch.from_numpy(obs['silhouettes']).float()
            num_valid = obs['num_valid']
            
            if num_valid > 0:
                logits, value = policy(voxels_t.unsqueeze(0), sil_t.unsqueeze(0))
                
                # Simple loss pour encourager l'exploration
                entropy = -(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)).sum()
                value_loss = F.mse_loss(value, torch.tensor([[final_iou * 100]]))
                
                loss = value_loss - 0.01 * entropy
                loss.backward()
                optimizer.step()
    
    # Final
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("Terminé!")
    print(f"{'='*60}")
    print(f"Durée: {total_time/60:.1f} min")
    print(f"Episodes: {n_episodes}")
    print(f"Best IoU: {best_iou:.4f}")
    
    # Save
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'metrics': metrics
    }, output_path / 'n2_final.pt')
    
    # Plot
    if metrics['iou']:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        axes[0].plot(metrics['iou'])
        axes[0].set_title('IoU par épisode')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('IoU')
        axes[0].axhline(y=best_iou, color='r', linestyle='--', label=f'Best: {best_iou:.3f}')
        axes[0].legend()
        
        axes[1].plot(metrics['precision'])
        axes[1].set_title('Précision par épisode')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Precision')
        
        axes[2].plot(metrics['rewards'])
        axes[2].set_title('Reward par épisode')
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Reward')
        
        plt.tight_layout()
        plt.savefig(output_path / 'training_curves.png', dpi=100)
        print(f"Courbes sauvegardées: {output_path / 'training_curves.png'}")
        plt.show()
    
    return metrics


def main():
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    
    parser = argparse.ArgumentParser()
    # Default: local data folder, can override with D:/TAWRA_Dataset_V2
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--output_dir', type=str, default='outputs/n2_training')
    parser.add_argument('--timesteps', type=int, default=20000)
    parser.add_argument('--resolution', type=int, default=32)
    
    args = parser.parse_args()
    
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timesteps=args.timesteps,
        resolution=args.resolution
    )


if __name__ == "__main__":
    main()
