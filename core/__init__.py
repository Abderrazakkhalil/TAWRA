# Core module for Hybrid Geometry-RL TAWRA
"""
TAWRA Core Module
=================
Contains:
- geometry/: Projection engine, visual hull, transformations
- envs/: N1 Smart Packer and N2 Sculptor environments
- rewards.py: Mathematical reward functions
"""

from . import geometry
from . import envs
from .rewards import N1RewardCalculator, N2RewardCalculator
