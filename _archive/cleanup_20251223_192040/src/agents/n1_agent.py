"""N1 Agent - Visual Hull Generation (RL-based)

N1 generates a visual hull from multi-view silhouettes using RL.
The agent learns to control:
  - Translation (3 actions)
  - Scale (3 actions)  
  - Rotation (3 actions)

Total: 9 action dimensions
"""

import torch
import torch.nn as nn
from .base import BaseAgent


class N1Agent(BaseAgent):
    """Visual Hull generation agent using PPO RL.
    
    Uses 6-view CNN + Actor-Critic policy with 9D continuous actions.
    Trained to maximize voxel coverage of target silhouettes.
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, device: str = "cpu"):
        super().__init__(feature_dim, hidden_dim, action_dim=9, device=device)
        self.agent_type = "N1"
        
        # Build combined policy
        from ..rl.policies import CNNPolicy, ActorCritic
        
        self.cnn = CNNPolicy(feature_dim).to(device)
        self.actor_critic = ActorCritic(feature_dim, hidden_dim, action_dim=9, 
                                        log_std_init=-3.0).to(device)
        self.policy = nn.Sequential(self.cnn, self.actor_critic)
    
    def select_action(self, obs, deterministic=False):
        """Select action from observation.
        
        Args:
            obs: (6, 64, 64) multi-view silhouettes
            deterministic: use mean action if True
            
        Returns:
            action: (9,) continuous action
            log_prob: scalar log probability
            value: scalar state value estimate
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            features = self.cnn(obs_tensor)
            
            if deterministic:
                mean, std, value = self.actor_critic(features)
                action = mean[0].cpu().numpy()
                # Compute log_prob with deterministic action
                log_prob = -0.5 * ((action - mean[0].cpu().numpy()) ** 2).sum()
            else:
                action, log_prob, value = self.actor_critic.get_action_and_value(features)
                action = action[0].cpu().numpy()
                log_prob = log_prob[0].item()
            
            value = value[0].item()
        
        return action, log_prob, value
    
    def update(self, states, actions, old_log_probs, advantages, returns):
        """Update policy using PPO.
        
        Args:
            states: (batch, 6, 64, 64)
            actions: (batch, 9)
            old_log_probs: (batch,)
            advantages: (batch,)
            returns: (batch,)
            
        Returns:
            metrics: training metrics
        """
        from ..rl.ppo_trainer import PPOTrainer
        
        trainer = PPOTrainer(
            self.policy, action_dim=9, lr=3e-4,
            device=self.device
        )
        
        return trainer.update(states, actions, old_log_probs, advantages, returns)
    
    def info(self):
        """Agent information"""
        return {
            "type": self.agent_type,
            "action_dim": 9,
            "actions": ["tx", "ty", "tz", "sx", "sy", "sz", "rx", "ry", "rz"],
            "purpose": "Generate visual hull from multi-view silhouettes"
        }
