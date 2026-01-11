"""Agent base class and utilities"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseAgent(ABC):
    """Base class for RL agents (N1, N2, etc.)"""
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128,
                 action_dim: int = 9, device: str = "cpu"):
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.device = device
        self.policy = None
        
    @abstractmethod
    def select_action(self, obs, deterministic=False):
        """Select action from observation"""
        pass
    
    @abstractmethod
    def update(self, batch):
        """Update policy from batch"""
        pass
    
    def save(self, path):
        """Save agent checkpoint"""
        if self.policy is not None:
            torch.save(self.policy.state_dict(), path)
    
    def load(self, path):
        """Load agent checkpoint"""
        if self.policy is not None:
            self.policy.load_state_dict(torch.load(path, map_location=self.device))
