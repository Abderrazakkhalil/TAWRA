"""
TAWRA Data Generation Module
============================

This module provides tools for generating training data from 3D meshes.

Components:
- mesh_processing: Mesh loading, normalization, and repair
- silhouette_renderer: Orthographic silhouette rendering (6 views)
- section_generator: Cross-section/slice generation for internal cavity exposure
- voxelizer: Mesh-to-voxel conversion
- pipeline: Complete dataset generation pipeline

Usage:
    from src.data.generation import DatasetGenerator
    
    generator = DatasetGenerator(config)
    generator.process_mesh_directory(input_dir, output_dir)

Author: TAWRA Team
Date: January 2026
"""

from .mesh_processing import MeshProcessor
from .silhouette_renderer import SilhouetteRenderer, VIEW_CONFIG
from .section_generator import SectionGenerator, SECTION_CONFIG
from .voxelizer import Voxelizer
from .pipeline import DatasetGenerator, GenerationConfig

__all__ = [
    'MeshProcessor',
    'SilhouetteRenderer',
    'VIEW_CONFIG',
    'SectionGenerator', 
    'SECTION_CONFIG',
    'Voxelizer',
    'DatasetGenerator',
    'GenerationConfig',
]
