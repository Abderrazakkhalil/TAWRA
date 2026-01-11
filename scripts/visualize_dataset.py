#!/usr/bin/env python3
"""
Dataset Visualization Script
============================

Visualizes samples from the generated dataset, showing:
- 6 orthographic silhouettes
- 3 section views (XY, XZ, YZ planes)
- 3D voxel grid visualization

Usage:
    python scripts/visualize_dataset.py --data data/processed --samples 5
    python scripts/visualize_dataset.py --data data/processed --output outputs/visualizations

Author: TAWRA Team
Date: January 2026
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, List, Dict
import random

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA LOADING
# =============================================================================

SILHOUETTE_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
SECTION_NAMES = ['section_xy', 'section_xz', 'section_yz']


def load_sample(sample_dir: Path) -> Optional[Dict]:
    """
    Load a single sample from the dataset.
    
    Args:
        sample_dir: Path to sample directory
        
    Returns:
        Dictionary with silhouettes, sections, voxels, and metadata
    """
    sample = {
        'name': sample_dir.name,
        'silhouettes': {},
        'sections': {},
        'voxels': None
    }
    
    # Load silhouettes
    silhouette_dir = sample_dir / 'silhouettes'
    if silhouette_dir.exists():
        for name in SILHOUETTE_NAMES:
            img_path = silhouette_dir / f'{name}.png'
            if img_path.exists():
                sample['silhouettes'][name] = np.array(Image.open(img_path))
    
    # Load sections
    section_dir = sample_dir / 'sections'
    if section_dir.exists():
        for name in SECTION_NAMES:
            img_path = section_dir / f'{name}.png'
            if img_path.exists():
                sample['sections'][name] = np.array(Image.open(img_path))
    
    # Load voxels
    voxel_path = sample_dir / 'voxels_64.npy'
    if voxel_path.exists():
        sample['voxels'] = np.load(voxel_path)
    
    return sample


def get_sample_dirs(data_dir: Path, max_samples: int = None) -> List[Path]:
    """Get list of sample directories."""
    sample_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if max_samples and len(sample_dirs) > max_samples:
        random.shuffle(sample_dirs)
        sample_dirs = sample_dirs[:max_samples]
    
    return sorted(sample_dirs)


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_sample(sample: Dict, save_path: Optional[Path] = None, show: bool = True):
    """
    Create a comprehensive visualization of a single sample.
    
    Layout:
    - Top row: 6 silhouettes
    - Middle row: 3 sections + 3D voxel view
    - Uses 3x4 subplot grid
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Title
    fig.suptitle(f"Sample: {sample['name']}", fontsize=14, fontweight='bold')
    
    # ==========
    # Silhouettes (top two rows)
    # ==========
    silhouette_positions = {
        'front': (0, 0), 'back': (0, 1), 'left': (0, 2), 
        'right': (0, 3), 'top': (1, 0), 'bottom': (1, 1)
    }
    
    for name, pos in silhouette_positions.items():
        ax = fig.add_subplot(3, 4, pos[0] * 4 + pos[1] + 1)
        if name in sample['silhouettes']:
            ax.imshow(sample['silhouettes'][name], cmap='gray', vmin=0, vmax=255)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{name.capitalize()}', fontsize=10)
        ax.axis('off')
    
    # ==========
    # Sections (bottom row)
    # ==========
    section_titles = {
        'section_xy': 'Section XY (Z=0)',
        'section_xz': 'Section XZ (Y=0)',
        'section_yz': 'Section YZ (X=0)'
    }
    
    for i, name in enumerate(SECTION_NAMES):
        ax = fig.add_subplot(3, 4, 9 + i)  # Bottom row, first 3 positions
        if name in sample['sections']:
            ax.imshow(sample['sections'][name], cmap='gray', vmin=0, vmax=255)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(section_titles.get(name, name), fontsize=10)
        ax.axis('off')
    
    # ==========
    # 3D Voxel Visualization
    # ==========
    ax3d = fig.add_subplot(3, 4, 12, projection='3d')
    
    if sample['voxels'] is not None:
        voxels = sample['voxels']
        
        # Downsample for visualization if too large
        if voxels.shape[0] > 32:
            step = voxels.shape[0] // 32
            voxels = voxels[::step, ::step, ::step]
        
        # Create voxel plot
        occupied = voxels > 0.5
        ax3d.voxels(occupied, facecolors='steelblue', edgecolors='gray', 
                    alpha=0.7, linewidth=0.2)
        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Y')
        ax3d.set_zlabel('Z')
        ax3d.set_title('Voxel Grid', fontsize=10)
        
        # Set equal aspect ratio
        max_range = max(voxels.shape) / 2
        mid = [s / 2 for s in voxels.shape]
        ax3d.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax3d.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax3d.set_zlim(mid[2] - max_range, mid[2] + max_range)
    else:
        ax3d.text(0.5, 0.5, 0.5, 'N/A', ha='center', va='center', transform=ax3d.transAxes)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved visualization to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_grid(samples: List[Dict], save_path: Optional[Path] = None, show: bool = True):
    """
    Create a grid overview of multiple samples.
    
    Shows front silhouette, one section, and sample name for each.
    """
    n_samples = len(samples)
    n_cols = min(5, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols * 2, figsize=(n_cols * 4, n_rows * 2.5))
    fig.suptitle('Dataset Overview', fontsize=14, fontweight='bold')
    
    # Flatten axes for easy indexing
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, sample in enumerate(samples):
        row = i // n_cols
        col = i % n_cols
        
        # Silhouette column
        ax_sil = axes[row, col * 2]
        if 'front' in sample['silhouettes']:
            ax_sil.imshow(sample['silhouettes']['front'], cmap='gray', vmin=0, vmax=255)
        ax_sil.set_title(sample['name'][:20] + '...' if len(sample['name']) > 20 else sample['name'], fontsize=8)
        ax_sil.axis('off')
        
        # Section column
        ax_sec = axes[row, col * 2 + 1]
        if 'section_xy' in sample['sections']:
            ax_sec.imshow(sample['sections']['section_xy'], cmap='gray', vmin=0, vmax=255)
            ax_sec.set_title('XY Section', fontsize=8)
        ax_sec.axis('off')
    
    # Hide unused axes
    for i in range(n_samples, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col * 2].axis('off')
        axes[row, col * 2 + 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved grid visualization to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Visualize generated dataset samples',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data', type=str, default='data/processed',
                        help='Path to processed data directory')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for saved visualizations')
    parser.add_argument('--no-show', action='store_true',
                        help='Do not display plots (only save)')
    parser.add_argument('--grid-only', action='store_true',
                        help='Only show grid overview, not individual samples')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    # Validate data directory
    data_dir = Path(args.data)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)
    
    # Create output directory if specified
    output_dir = None
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get sample directories
    sample_dirs = get_sample_dirs(data_dir, args.samples)
    
    if not sample_dirs:
        logger.error("No samples found in data directory")
        sys.exit(1)
    
    logger.info(f"Found {len(sample_dirs)} samples to visualize")
    
    # Load samples
    samples = []
    for sample_dir in sample_dirs:
        sample = load_sample(sample_dir)
        if sample:
            samples.append(sample)
            logger.info(f"Loaded: {sample['name']}")
    
    # Create grid overview
    grid_path = output_dir / 'dataset_overview.png' if output_dir else None
    visualize_grid(samples, save_path=grid_path, show=not args.no_show)
    
    # Individual sample visualizations
    if not args.grid_only:
        for sample in samples:
            save_path = output_dir / f"{sample['name']}.png" if output_dir else None
            visualize_sample(sample, save_path=save_path, show=not args.no_show)
    
    logger.info("Visualization complete!")


if __name__ == '__main__':
    main()
