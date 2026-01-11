"""
Voxelizer Module
================

Converts 3D meshes to voxel grids for RL training.

The voxelization process:
1. Determine voxel pitch (spacing) from resolution
2. Create a grid of voxel centers
3. Mark voxels as filled if they intersect the mesh

Output is a binary 3D array suitable for:
- Ground truth for RL training
- Visual Hull comparison
- IoU evaluation

Author: TAWRA Team
Date: January 2026
"""

import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


def _get_trimesh():
    """Lazy import trimesh."""
    try:
        import trimesh
        return trimesh
    except ImportError:
        raise ImportError("trimesh is required. Install with: pip install trimesh")


class Voxelizer:
    """
    Converts meshes to voxel grids.
    
    Usage:
        voxelizer = Voxelizer(resolution=64)
        voxels = voxelizer.voxelize(mesh)
        # voxels is np.ndarray of shape (64, 64, 64)
    """
    
    def __init__(
        self,
        resolution: int = 64,
        fill_interior: bool = True
    ):
        """
        Initialize the voxelizer.
        
        Args:
            resolution: Output voxel grid resolution (D x D x D)
            fill_interior: If True, fill interior voxels; otherwise surface only
        """
        self.resolution = resolution
        self.fill_interior = fill_interior
    
    def voxelize(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> np.ndarray:
        """
        Convert a mesh to a voxel grid.
        
        Args:
            mesh: Normalized mesh (expected in [-0.5, 0.5]^3)
            
        Returns:
            Binary voxel grid of shape (resolution, resolution, resolution)
        """
        trimesh = _get_trimesh()
        
        try:
            # Compute voxel pitch (size of each voxel)
            # For a mesh in [-0.5, 0.5]^3, total extent is 1.0
            pitch = 1.0 / self.resolution
            
            # Voxelize the mesh
            voxel_grid = mesh.voxelized(pitch=pitch)
            
            # Fill interior if requested
            if self.fill_interior and hasattr(voxel_grid, 'fill'):
                voxel_grid = voxel_grid.fill()
            
            # Get the dense matrix
            matrix = voxel_grid.matrix.astype(np.float32)
            
            # Ensure correct output size (handle edge cases)
            result = self._fit_to_resolution(matrix)
            
            return result
            
        except Exception as e:
            logger.error(f"Voxelization failed: {e}")
            return np.zeros((self.resolution,) * 3, dtype=np.float32)
    
    def _fit_to_resolution(
        self,
        matrix: np.ndarray
    ) -> np.ndarray:
        """
        Fit voxel matrix to target resolution.
        
        Handles cases where voxelization produces different sizes due to
        mesh bounds or numerical precision.
        """
        result = np.zeros((self.resolution,) * 3, dtype=np.float32)
        
        # Compute how to center the voxels
        for i in range(3):
            if matrix.shape[i] > self.resolution:
                # Crop from center
                start = (matrix.shape[i] - self.resolution) // 2
                if i == 0:
                    matrix = matrix[start:start + self.resolution, :, :]
                elif i == 1:
                    matrix = matrix[:, start:start + self.resolution, :]
                else:
                    matrix = matrix[:, :, start:start + self.resolution]
        
        # Compute sizes to copy
        sizes = [min(matrix.shape[i], self.resolution) for i in range(3)]
        offsets = [(self.resolution - sizes[i]) // 2 for i in range(3)]
        
        # Copy into result (centered)
        result[
            offsets[0]:offsets[0] + sizes[0],
            offsets[1]:offsets[1] + sizes[1],
            offsets[2]:offsets[2] + sizes[2]
        ] = matrix[:sizes[0], :sizes[1], :sizes[2]]
        
        return result
    
    def voxelize_with_stats(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> tuple:
        """
        Voxelize mesh and return statistics.
        
        Args:
            mesh: Normalized mesh
            
        Returns:
            Tuple of (voxel_grid, stats_dict)
        """
        voxels = self.voxelize(mesh)
        
        filled_voxels = (voxels > 0.5).sum()
        total_voxels = voxels.size
        fill_ratio = filled_voxels / total_voxels
        
        stats = {
            'resolution': self.resolution,
            'filled_voxels': int(filled_voxels),
            'total_voxels': int(total_voxels),
            'fill_ratio': float(fill_ratio),
            'volume_estimate': float(fill_ratio),  # Since mesh is in unit cube
        }
        
        return voxels, stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def voxelize_mesh(
    mesh: 'trimesh.Trimesh',
    resolution: int = 64
) -> np.ndarray:
    """
    Convenience function to voxelize a mesh.
    
    Args:
        mesh: Normalized mesh
        resolution: Output resolution
        
    Returns:
        Binary voxel grid
    """
    voxelizer = Voxelizer(resolution=resolution)
    return voxelizer.voxelize(mesh)


def compute_voxel_iou(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5
) -> float:
    """
    Compute Intersection over Union between two voxel grids.
    
    Args:
        pred: Predicted voxel grid
        target: Ground truth voxel grid
        threshold: Binarization threshold
        
    Returns:
        IoU score in [0, 1]
    """
    pred_binary = pred > threshold
    target_binary = target > threshold
    
    intersection = (pred_binary & target_binary).sum()
    union = (pred_binary | target_binary).sum()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return float(intersection / union)
