"""PPO Trainer - Core RL training loop with GAE"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple
import numpy as np


class PPOTrainer:
    """Proximal Policy Optimization trainer with Generalized Advantage Estimation."""
    
    def __init__(self, policy: nn.Module, action_dim: int = 9,
                 lr: float = 3e-4, gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_epsilon: float = 0.2, n_epochs: int = 4, batch_size: int = 64,
                 ent_coef: float = 0.01, device: str = "cpu"):
        """
        Args:
            policy: Actor-Critic network
            action_dim: Action space dimension
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE parameter
            clip_epsilon: PPO clipping range
            n_epochs: Number of epochs per update
            batch_size: Batch size for updates
            ent_coef: Entropy coefficient
            device: Device to use
        """
        self.policy = policy.to(device)
        self.device = device
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        
        self.optimizer = optim.Adam(policy.parameters(), lr=lr)
        # Learning rate scheduler to prevent late-stage divergence
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50000, eta_min=1e-5
        )
        
    def compute_gae(self, rewards: np.ndarray, values: np.ndarray,
                    dones: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation.
        
        Args:
            rewards: (timesteps,)
            values: (timesteps,)
            dones: (timesteps,)
            
        Returns:
            advantages: (timesteps,)
            returns: (timesteps,)
        """
        advantages = np.zeros(len(rewards))
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, states: torch.Tensor, actions: torch.Tensor,
               old_log_probs: torch.Tensor, advantages: torch.Tensor,
               returns: torch.Tensor) -> Dict[str, float]:
        """PPO update step.
        
        Args:
            states: (timesteps, 6, 64, 64)
            actions: (timesteps, action_dim)
            old_log_probs: (timesteps,)
            advantages: (timesteps,)
            returns: (timesteps,)
            
        Returns:
            metrics: loss breakdown
        """
        # Normalize advantages
        advantages_np = advantages.cpu().numpy()
        advantages = (advantages - advantages_np.mean()) / (advantages_np.std() + 1e-8)
        
        n_steps = len(states)
        indices = np.arange(n_steps)
        
        metrics = {"loss": 0, "policy_loss": 0, "value_loss": 0, "entropy": 0}
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start_idx in range(0, n_steps, self.batch_size):
                batch_indices = indices[start_idx:start_idx + self.batch_size]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Forward pass
                features = self.policy.cnn(batch_states)
                new_actions, new_log_probs, values = \
                    self.policy.actor_critic.get_action_and_value(features, batch_actions)
                
                # PPO loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 
                                   1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = 0.5 * ((values - batch_returns) ** 2).mean()
                
                # Entropy loss (encourage exploration)
                mean, std, _ = self.policy.actor_critic(features)
                entropy = -torch.log(std + 1e-8).sum(dim=1).mean()
                
                # Total loss
                loss = policy_loss + 0.5 * value_loss - self.ent_coef * entropy
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                # Step the scheduler
                self.scheduler.step()
                
                # Accumulate metrics
                metrics["loss"] += loss.item()
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += entropy.item()
        
        # Average metrics
        num_updates = (n_steps // self.batch_size) * self.n_epochs
        for key in metrics:
            metrics[key] /= num_updates
        
        return metrics
