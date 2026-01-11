"""
TAWRA N1 Training - Same Logic as Hyperparameter Search
=========================================================

This script uses the EXACT same architecture and training loop
as the hyperparameter search script that achieved 99.7% coverage.

Best hyperparameters (Config 7):
- lr: 3e-4
- action_scale_translation: 0.05
- action_scale_scale: 0.02
- action_scale_rotation: 0.02
- log_std_init: -3.0
- ent_coef: 0.01

Usage:
    python scripts/train_n1_verified.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 30000
"""

import sys
import json
from pathlib import Path
from typing import Dict
from dataclasses import dataclass

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from PIL import Image


# =============================================================================
# HYPERPARAMETERS (Config 7 - the winner!)
# =============================================================================

@dataclass
class HyperParams:
    """Best hyperparameters from grid search."""
    # Network
    feature_dim: int = 256
    hidden_dim: int = 128
    
    # PPO
    lr: float = 3e-4  # CRITICAL - 1e-3 causes collapse
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 64
    
    # Action scales (Config 7)
    action_scale_translation: float = 0.05
    action_scale_scale: float = 0.02
    action_scale_rotation: float = 0.02
    log_std_init: float = -3.0
    
    # Environment
    max_steps: int = 50
    
    # Training
    n_steps_per_update: int = 256  # Same as hyperparam search!


# =============================================================================
# POLICY - Exact copy from hyperparam_search.py
# =============================================================================

class ImprovedN1Policy(nn.Module):
    def __init__(self, hp: HyperParams):
        super().__init__()
        self.hp = hp
        
        # Silhouette encoder
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, hp.feature_dim),
            nn.LayerNorm(hp.feature_dim),
            nn.ReLU()
        )
        
        # OBB encoder
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        # Backbone
        self.backbone = nn.Sequential(
            nn.Linear(hp.feature_dim + 64, hp.hidden_dim),
            nn.LayerNorm(hp.hidden_dim),
            nn.ReLU(),
            nn.Linear(hp.hidden_dim, hp.hidden_dim),
            nn.LayerNorm(hp.hidden_dim),
            nn.ReLU()
        )
        
        # Actor
        self.actor_mean = nn.Linear(hp.hidden_dim, 9)
        self.actor_log_std = nn.Parameter(
            torch.tensor([hp.log_std_init] * 9)
        )
        
        # Critic
        self.critic = nn.Linear(hp.hidden_dim, 1)
        
        self.current_action_dim = 3
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def set_action_dim(self, dim: int):
        self.current_action_dim = dim
    
    def get_action_scales(self) -> torch.Tensor:
        scales = torch.tensor([
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
        ])
        return scales[:self.current_action_dim]
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        batch_size = silhouettes.shape[0]
        conv_out = self.conv(silhouettes)
        conv_out = conv_out.view(batch_size, -1)
        sil_features = self.sil_fc(conv_out)
        
        obb_features = self.obb_encoder(obb_params)
        combined = torch.cat([sil_features, obb_features], dim=-1)
        features = self.backbone(combined)
        
        mean = self.actor_mean(features)[:, :self.current_action_dim]
        log_std = self.actor_log_std[:self.current_action_dim]
        std = torch.exp(log_std)
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        mean, std, value = self.forward(silhouettes, obb_params)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        
        scales = self.get_action_scales().to(action.device)
        action = torch.tanh(action) * scales
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, silhouettes, obb_params, actions):
        mean, std, value = self.forward(silhouettes, obb_params)
        scales = self.get_action_scales().to(actions.device)
        normalized = (actions / (scales + 1e-8)).clamp(-0.999, 0.999)
        action_unbounded = 0.5 * torch.log((1 + normalized) / (1 - normalized + 1e-8))
        
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action_unbounded).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return log_prob, entropy, value.squeeze(-1)


# =============================================================================
# TRAINER - Exact copy from hyperparam_search.py
# =============================================================================

class SimplePPOTrainer:
    def __init__(self, policy: ImprovedN1Policy, hp: HyperParams, device: str):
        self.policy = policy
        self.hp = hp
        self.device = device
        self.optimizer = optim.Adam(policy.parameters(), lr=hp.lr)
    
    def compute_gae(self, rewards, values, dones, next_value):
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.hp.gamma * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.hp.gamma * self.hp.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, buffer):
        silhouettes = torch.from_numpy(buffer['silhouettes']).float().to(self.device)
        obb_params = torch.from_numpy(buffer['obb_params']).float().to(self.device)
        actions = torch.from_numpy(buffer['actions']).float().to(self.device)
        old_log_probs = torch.from_numpy(buffer['log_probs']).float().to(self.device)
        advantages = torch.from_numpy(buffer['advantages']).float().to(self.device)
        returns = torch.from_numpy(buffer['returns']).float().to(self.device)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0
        n_updates = 0
        
        for _ in range(self.hp.n_epochs):
            indices = torch.randperm(len(silhouettes))
            
            for start in range(0, len(silhouettes), self.hp.batch_size):
                end = start + self.hp.batch_size
                batch_idx = indices[start:end]
                
                log_probs, entropy, values = self.policy.evaluate_actions(
                    silhouettes[batch_idx],
                    obb_params[batch_idx],
                    actions[batch_idx]
                )
                
                ratio = torch.exp(log_probs - old_log_probs[batch_idx])
                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1 - self.hp.clip_epsilon, 1 + self.hp.clip_epsilon) * advantages[batch_idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                
                value_loss = 0.5 * (values - returns[batch_idx]).pow(2).mean()
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.hp.vf_coef * value_loss + self.hp.ent_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                n_updates += 1
        
        return {'loss': total_loss / max(1, n_updates)}


# =============================================================================
# ENVIRONMENT - Exact copy from hyperparam_search.py
# =============================================================================

class SimpleN1Env:
    def __init__(self, hp: HyperParams, resolution: int = 64):
        self.hp = hp
        self.resolution = resolution
        self.max_steps = hp.max_steps
        
        self.silhouettes = None
        self.voxels = None
        self.center = None
        self.extents = None
        self.rotation = None
        
        self.current_step = 0
        self.action_dim = 3
    
    def set_curriculum_phase(self, phase: str):
        if phase == 'A':
            self.action_dim = 3
        elif phase == 'B':
            self.action_dim = 6
        else:
            self.action_dim = 9
        print(f"[N1] Switched to Phase {phase}: action_dim={self.action_dim}")
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        self.silhouettes = silhouettes.astype(np.float32)
        self.voxels = voxels.astype(np.float32)
        self._compute_initial_obb()
    
    def _compute_initial_obb(self):
        occupied = np.where(self.voxels > 0.5)
        
        if len(occupied[0]) == 0:
            self.center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        else:
            min_coords = np.array([occupied[i].min() for i in range(3)])
            max_coords = np.array([occupied[i].max() for i in range(3)])
            
            self.center = ((min_coords + max_coords) / 2.0 / self.resolution).astype(np.float32)
            self.extents = ((max_coords - min_coords + 1) / 2.0 / self.resolution).astype(np.float32)
            self.extents = np.clip(self.extents, 0.05, 0.5)
        
        self.rotation = np.zeros(3, dtype=np.float32)
    
    def reset(self):
        self.current_step = 0
        self._compute_initial_obb()
        return self._get_obs(), {}
    
    def _get_obs(self):
        obb_params = np.concatenate([self.center, self.extents, self.rotation])
        return {'silhouettes': self.silhouettes, 'obb_params': obb_params}
    
    def step(self, action: np.ndarray):
        self.current_step += 1
        
        if len(action) >= 3:
            self.center = np.clip(self.center + action[:3], 0.05, 0.95)
        
        if len(action) >= 6:
            scale_delta = action[3:6]
            self.extents = np.clip(self.extents + scale_delta, 0.05, 0.5)
        
        if len(action) >= 9:
            self.rotation = np.clip(self.rotation + action[6:9], -np.pi/4, np.pi/4)
        
        reward, metrics = self._compute_reward()
        done = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, done, False, metrics
    
    def _compute_reward(self):
        coverage_scores = []
        p_out_scores = []
        
        view_axes = [
            (0, 1, 2), (0, 1, 2),
            (1, 2, 0), (1, 2, 0),
            (0, 2, 1), (0, 2, 1),
        ]
        
        for v, (ax1, ax2, _) in enumerate(view_axes):
            gt_sil = self.silhouettes[v]
            
            c1, c2 = self.center[ax1], self.center[ax2]
            e1, e2 = self.extents[ax1], self.extents[ax2]
            
            y1 = int((c1 - e1) * self.resolution)
            y2 = int((c1 + e1) * self.resolution)
            x1 = int((c2 - e2) * self.resolution)
            x2 = int((c2 + e2) * self.resolution)
            
            y1, y2 = max(0, y1), min(self.resolution, y2)
            x1, x2 = max(0, x1), min(self.resolution, x2)
            
            if y2 <= y1 or x2 <= x1:
                coverage_scores.append(0.0)
                p_out_scores.append(1.0)
                continue
            
            proj_sil = np.zeros_like(gt_sil)
            proj_sil[y1:y2, x1:x2] = 1.0
            
            gt_area = (gt_sil > 0.5).sum()
            if gt_area > 0:
                intersection = ((gt_sil > 0.5) & (proj_sil > 0.5)).sum()
                coverage = intersection / gt_area
            else:
                coverage = 0.0
            
            proj_area = proj_sil.sum()
            if proj_area > 0:
                outside = ((proj_sil > 0.5) & (gt_sil <= 0.5)).sum()
                p_out = outside / proj_area
            else:
                p_out = 0.0
            
            coverage_scores.append(coverage)
            p_out_scores.append(p_out)
        
        avg_coverage = np.mean(coverage_scores)
        avg_p_out = np.mean(p_out_scores)
        
        coverage_reward = 100 * avg_coverage
        safety_penalty = -200 * avg_p_out
        
        return coverage_reward + safety_penalty, {'coverage': avg_coverage * 100, 'p_out': avg_p_out * 100}


# =============================================================================
# DATA LOADER - Exact copy from hyperparam_search.py
# =============================================================================

class AssetLoader:
    def __init__(self, data_dir: str, max_assets: int = None):
        self.data_dir = Path(data_dir)
        self.assets = self._find_assets()
        if max_assets:
            self.assets = self.assets[:max_assets]
        self.idx = 0
        print(f"Loaded {len(self.assets)} assets from {data_dir}")
    
    def _find_assets(self):
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        return sorted(assets)
    
    def load_batch(self, batch_size: int = 1):
        sils, voxs = [], []
        for _ in range(batch_size):
            path = self.assets[self.idx % len(self.assets)]
            self.idx += 1
            sil, vox = self._load_asset(path)
            sils.append(sil)
            voxs.append(vox)
        return np.stack(sils), np.stack(voxs)
    
    def _load_asset(self, path: Path):
        npz_path = path / 'rl_data.npz'
        if npz_path.exists():
            data = np.load(npz_path)
            voxels = data.get('voxel_grid', data.get('voxels', np.zeros((64, 64, 64))))
        else:
            voxels = np.zeros((64, 64, 64))
        voxels = voxels.astype(np.float32)
        
        sil_dir = path / 'silhouettes'
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
        for i, name in enumerate(view_names):
            sil_path = sil_dir / f'{name}.png'
            if sil_path.exists():
                img = Image.open(sil_path).convert('L').resize((64, 64))
                silhouettes[i] = np.array(img) / 255.0
        
        return silhouettes, voxels


# =============================================================================
# TRAINING - Exact logic from hyperparam_search.py
# =============================================================================

def train_phase(
    phase: str,
    policy: ImprovedN1Policy,
    trainer: SimplePPOTrainer,
    env: SimpleN1Env,
    loader: AssetLoader,
    hp: HyperParams,
    n_timesteps: int,
    device: str
) -> Dict:
    """Train one curriculum phase - same logic as hyperparam_search.py"""
    
    print(f"\n{'='*60}")
    print(f"Phase {phase}: {n_timesteps} timesteps")
    print(f"{'='*60}")
    
    env.set_curriculum_phase(phase)
    policy.set_action_dim(env.action_dim)
    
    metrics = {
        'rewards': [],
        'coverage': [],
        'best_coverage': 0.0
    }
    
    total_steps = 0
    n_steps_per_update = hp.n_steps_per_update
    
    # Load first asset
    sils, voxs = loader.load_batch(1)
    env.load_asset(sils[0], voxs[0])
    obs, _ = env.reset()
    
    while total_steps < n_timesteps:
        # Collect n_steps_per_update steps
        rollout = {
            'silhouettes': [], 'obb_params': [], 'actions': [],
            'log_probs': [], 'rewards': [], 'values': [], 'dones': []
        }
        
        episode_reward = 0
        
        for step in range(n_steps_per_update):
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, log_prob, value = policy.get_action(sil_t, obb_t)
            
            action_np = action.cpu().numpy().squeeze()
            next_obs, reward, done, _, info = env.step(action_np)
            
            rollout['silhouettes'].append(obs['silhouettes'])
            rollout['obb_params'].append(obs['obb_params'])
            rollout['actions'].append(action_np)
            rollout['log_probs'].append(log_prob.item())
            rollout['rewards'].append(reward)
            rollout['values'].append(value.item())
            rollout['dones'].append(done)
            
            episode_reward += reward
            total_steps += 1
            
            if done:
                metrics['rewards'].append(episode_reward)
                metrics['coverage'].append(info.get('coverage', 0))
                metrics['best_coverage'] = max(metrics['best_coverage'], info.get('coverage', 0))
                
                # Load new asset
                sils, voxs = loader.load_batch(1)
                env.load_asset(sils[0], voxs[0])
                obs, _ = env.reset()
                episode_reward = 0
            else:
                obs = next_obs
        
        # Compute GAE
        with torch.no_grad():
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            _, _, next_value = policy.get_action(sil_t, obb_t)
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value.item()
        )
        
        buffer = {
            'silhouettes': np.array(rollout['silhouettes']),
            'obb_params': np.array(rollout['obb_params']),
            'actions': np.array(rollout['actions']),
            'log_probs': np.array(rollout['log_probs']),
            'advantages': advantages,
            'returns': returns
        }
        
        update_info = trainer.update(buffer)
        
        # Log
        if metrics['coverage'] and len(metrics['coverage']) % 10 == 0:
            avg_cov = np.mean(metrics['coverage'][-10:])
            avg_rew = np.mean(metrics['rewards'][-10:])
            print(f"Step {total_steps:5d} | Eps: {len(metrics['rewards']):4d} | "
                  f"Reward: {avg_rew:+8.1f} | Coverage: {avg_cov:5.1f}% | "
                  f"Loss: {update_info['loss']:.4f}")
    
    avg_final = np.mean(metrics['coverage'][-20:]) if len(metrics['coverage']) >= 20 else np.mean(metrics['coverage'])
    print(f"\n✓ Phase {phase} complete: Avg={avg_final:.1f}%, Best={metrics['best_coverage']:.1f}%")
    
    return metrics


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--timesteps', type=int, default=9000)  # 3000 per phase like search
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default='outputs/n1_verified')
    parser.add_argument('--max_assets', type=int, default=200)  # Same as search
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("TAWRA N1 Training (Verified - Same as Hyperparam Search)")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"Data: {args.data_dir}")
    print(f"Output: {args.output}")
    print(f"Total timesteps: {args.timesteps}")
    print(f"Max assets: {args.max_assets}")
    
    hp = HyperParams()
    loader = AssetLoader(args.data_dir, max_assets=args.max_assets)
    env = SimpleN1Env(hp)
    policy = ImprovedN1Policy(hp).to(args.device)
    trainer = SimplePPOTrainer(policy, hp, args.device)
    
    # Timesteps per phase (1/3 each)
    ts_per_phase = args.timesteps // 3
    
    all_metrics = {}
    
    # Phase A
    metrics_a = train_phase('A', policy, trainer, env, loader, hp, ts_per_phase, args.device)
    all_metrics['A'] = metrics_a
    torch.save(policy.state_dict(), output_dir / 'n1_phase_A.pt')
    
    # Phase B
    metrics_b = train_phase('B', policy, trainer, env, loader, hp, ts_per_phase, args.device)
    all_metrics['B'] = metrics_b
    torch.save(policy.state_dict(), output_dir / 'n1_phase_B.pt')
    
    # Phase C
    metrics_c = train_phase('C', policy, trainer, env, loader, hp, ts_per_phase, args.device)
    all_metrics['C'] = metrics_c
    torch.save(policy.state_dict(), output_dir / 'n1_final.pt')
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    for phase, m in all_metrics.items():
        avg = np.mean(m['coverage'][-20:]) if len(m['coverage']) >= 20 else np.mean(m['coverage'])
        print(f"Phase {phase}: Avg={avg:.1f}%, Best={m['best_coverage']:.1f}%")
    
    print(f"\nCheckpoints saved to {output_dir}")


if __name__ == '__main__':
    main()
