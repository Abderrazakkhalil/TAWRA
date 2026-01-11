"""
TAWRA Data Module
=================

Provides dataset loading and generation utilities.

Components:
- dataset: TAWRADataset class for loading pre-processed data
- generation: Pipeline for generating datasets from 3D meshes

Usage:
    # Loading existing dataset
    from src.data import TAWRADataset
    dataset = TAWRADataset(data_dir="path/to/data")
    silhouettes, voxels = dataset.get_random_sample()
    
    # With section views for cavity detection
    silhouettes, sections, voxels = dataset.get_random_sample(include_sections=True)
    
    # Generating new dataset
    from src.data.generation import DatasetGenerator, GenerationConfig
    config = GenerationConfig(generate_sections=True)
    generator = DatasetGenerator(config)
    generator.process_mesh_directory(input_dir, output_dir)
"""

from .dataset import (
    TAWRADataset, 
    get_default_dataset, 
    load_single_asset, 
    VIEW_NAMES,
    SECTION_NAMES
)

__all__ = [
    'TAWRADataset', 
    'get_default_dataset', 
    'load_single_asset', 
    'VIEW_NAMES',
    'SECTION_NAMES'
]
