"""PPO Policies - CNN + Actor-Critic networks"""

import torch
import torch.nn as nn
from torch.distributions import Normal


class CNNPolicy(nn.Module):
    """CNN feature extractor for multi-view voxel input.
    
    Processes 6 orthogonal views (64×64 each):
    - Front, Back, Left, Right, Top, Bottom
    
    Uses 4 convolutional layers + adaptive pooling for stable feature extraction.
    """
    
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 4 conv layers with batch norm
        self.conv1 = nn.Conv2d(6, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Linear(256 * 4, feature_dim)
        
    def forward(self, x):
        """
        Args:
            x: (batch, 6, 64, 64) - 6 orthogonal views
            
        Returns:
            features: (batch, feature_dim)
        """
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc(x))
        
        return x


class ActorCritic(nn.Module):
    """Actor-Critic network for PPO.
    
    Takes CNN features and outputs:
    - Actor: μ, σ for action distribution (Gaussian)
    - Critic: state value estimate
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, 
                 action_dim: int = 9, log_std_init: float = -3.0):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.action_dim = action_dim
        
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, features):
        """
        Args:
            features: (batch, feature_dim)
            
        Returns:
            mean: (batch, action_dim)
            std: (batch, action_dim)
            value: (batch, 1)
        """
        actor_features = self.actor(features)
        mean = self.actor_mean(actor_features)
        std = torch.exp(self.actor_logstd)
        
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action_and_value(self, features, actions=None):
        """Sample or evaluate actions.
        
        Args:
            features: (batch, feature_dim)
            actions: (batch, action_dim) or None
            
        Returns:
            actions: (batch, action_dim)
            log_probs: (batch,)
            value: (batch, 1)
        """
        mean, std, value = self.forward(features)
        
        dist = Normal(mean, std)
        
        if actions is None:
            actions = dist.sample()
        
        log_probs = dist.log_prob(actions).sum(dim=1)
        
        return actions, log_probs, value.squeeze(-1)
