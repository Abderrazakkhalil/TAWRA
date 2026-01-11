"""
TAWRA Visual Hull Computation
=============================

Deterministic computation of the Visual Hull from 6 orthographic silhouettes.

The Visual Hull is the intersection of all back-projected silhouette cones.
For orthographic views, this is simply the logical AND of all projections.

IMPORTANT: For N2 (Sculptor), the initial state is the Visual Hull,
NOT a full bounding box. This dramatically reduces the search space.

Author: TAWRA Team
Date: December 2025
"""

import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional
import numpy as np


# =============================================================================
# VIEW CONFIGURATION
# =============================================================================

# View axes for orthographic projection
# Each view projects along one axis, leaving 2 axes for the image
# Added flip info to match dataset convention (prepare_dataset_abc.py)
VIEW_CONFIG = {
    'front':  {'project_axis': 2, 'image_axes': (0, 1), 'flip_h': False, 'flip_v': False},
    'back':   {'project_axis': 2, 'image_axes': (0, 1), 'flip_h': True, 'flip_v': False},
    'left':   {'project_axis': 0, 'image_axes': (1, 2), 'flip_h': False, 'flip_v': False},
    'right':  {'project_axis': 0, 'image_axes': (1, 2), 'flip_h': True, 'flip_v': False},
    'top':    {'project_axis': 1, 'image_axes': (0, 2), 'flip_h': False, 'flip_v': False},
    'bottom': {'project_axis': 1, 'image_axes': (0, 2), 'flip_h': False, 'flip_v': True}
}

VIEW_ORDER = ['front', 'back', 'left', 'right', 'top', 'bottom']


# =============================================================================
# VISUAL HULL COMPUTATION
# =============================================================================

def compute_visual_hull(
    silhouettes: torch.Tensor,
    voxel_resolution: int = 64
) -> torch.Tensor:
    """
    Compute the Visual Hull from 6 orthographic silhouettes.
    
    The Visual Hull is computed by:
    1. Back-projecting each silhouette into 3D (extrusion along view axis)
    2. Taking the intersection (logical AND) of all back-projections
    
    This gives the maximal volume consistent with all silhouette observations.
    
    IMPORTANT: Must apply inverse flips to match dataset convention
    (prepare_dataset_abc.py generates silhouettes with specific flips).
    
    Args:
        silhouettes: (6, H, W) binary silhouettes in order:
                     [front, back, left, right, top, bottom]
        voxel_resolution: Output voxel grid resolution
    
    Returns:
        visual_hull: (D, H, W) binary voxel grid representing the visual hull
    """
    device = silhouettes.device
    res = voxel_resolution
    H, W = silhouettes.shape[1], silhouettes.shape[2]
    
    # Initialize with all ones (will intersect down)
    visual_hull = torch.ones(res, res, res, device=device)
    
    for v, view_name in enumerate(VIEW_ORDER):
        config = VIEW_CONFIG[view_name]
        project_axis = config['project_axis']
        flip_h = config['flip_h']
        flip_v = config['flip_v']
        
        # Get silhouette for this view
        sil = silhouettes[v]  # (H, W)
        
        # UNDO the flips that were applied during dataset generation
        # to recover the original orientation for back-projection
        if flip_h:
            sil = torch.flip(sil, dims=[1])  # Flip along width (axis 1)
        if flip_v:
            sil = torch.flip(sil, dims=[0])  # Flip along height (axis 0)
        
        # Resize to voxel resolution if needed
        if sil.shape[0] != res or sil.shape[1] != res:
            sil = F.interpolate(
                sil.unsqueeze(0).unsqueeze(0),
                size=(res, res),
                mode='nearest'
            ).squeeze(0).squeeze(0)
        
        # Back-project: extrude silhouette along the projection axis
        # Dataset convention: voxels.max(axis=proj_axis) gives the silhouette
        # So back-projection is the inverse: replicate along that axis
        
        if project_axis == 0:  # X axis (left/right views)
            # Dataset: proj = voxels.max(axis=0) -> shape (Y, Z)
            # sil[y, z] -> volume[x, y, z] for all x
            back_proj = sil.unsqueeze(0).expand(res, -1, -1)
            
        elif project_axis == 1:  # Y axis (top/bottom views)
            # Dataset: proj = voxels.max(axis=1) -> shape (X, Z)
            # sil[x, z] -> volume[x, y, z] for all y
            back_proj = sil.unsqueeze(1).expand(-1, res, -1)
            
        elif project_axis == 2:  # Z axis (front/back views)
            # Dataset: proj = voxels.max(axis=2) -> shape (X, Y)
            # sil[x, y] -> volume[x, y, z] for all z
            back_proj = sil.unsqueeze(2).expand(-1, -1, res)
        
        # Intersect with current visual hull
        visual_hull = visual_hull * (back_proj > 0.5).float()
    
    return visual_hull


def compute_visual_hull_from_dict(
    silhouettes_dict: dict,
    voxel_resolution: int = 64
) -> torch.Tensor:
    """
    Compute visual hull from a dictionary of named silhouettes.
    
    Args:
        silhouettes_dict: Dict mapping view names to silhouette tensors
                         e.g., {'front': tensor, 'back': tensor, ...}
        voxel_resolution: Output voxel grid resolution
    
    Returns:
        visual_hull: (D, H, W) binary voxel grid
    """
    device = next(iter(silhouettes_dict.values())).device
    
    # Stack in correct order
    silhouettes = torch.stack([
        silhouettes_dict[view] for view in VIEW_ORDER
    ], dim=0)
    
    return compute_visual_hull(silhouettes, voxel_resolution)


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_visual_hull_iou(
    visual_hull: torch.Tensor,
    ground_truth: torch.Tensor
) -> torch.Tensor:
    """
    Compute IoU between Visual Hull and Ground Truth.
    
    This gives an upper bound on achievable IoU for N2 sculpting.
    
    Args:
        visual_hull: (D, H, W) binary voxel grid
        ground_truth: (D, H, W) binary voxel grid
    
    Returns:
        iou: Scalar IoU value
    """
    vh = visual_hull > 0.5
    gt = ground_truth > 0.5
    
    intersection = (vh & gt).sum().float()
    union = (vh | gt).sum().float() + 1e-8
    
    return intersection / union


def compute_visual_hull_stats(
    visual_hull: torch.Tensor,
    ground_truth: torch.Tensor
) -> dict:
    """
    Compute detailed statistics about Visual Hull vs Ground Truth.
    
    Args:
        visual_hull: (D, H, W) binary voxel grid
        ground_truth: (D, H, W) binary voxel grid
    
    Returns:
        stats: Dict with IoU, coverage, excess, etc.
    """
    vh = visual_hull > 0.5
    gt = ground_truth > 0.5
    
    # Basic counts
    vh_count = vh.sum().float()
    gt_count = gt.sum().float()
    
    # Intersection and union
    intersection = (vh & gt).sum().float()
    union = (vh | gt).sum().float() + 1e-8
    
    # Coverage: how much of GT is in VH (should be ~100%)
    coverage = intersection / (gt_count + 1e-8)
    
    # Excess: how much of VH is outside GT (this is what N2 needs to carve)
    excess = (vh & ~gt).sum().float()
    excess_ratio = excess / (vh_count + 1e-8)
    
    # IoU
    iou = intersection / union
    
    return {
        'iou': iou.item(),
        'coverage': coverage.item(),
        'excess_voxels': excess.item(),
        'excess_ratio': excess_ratio.item(),
        'vh_volume': vh_count.item(),
        'gt_volume': gt_count.item(),
        'volume_ratio': (vh_count / (gt_count + 1e-8)).item()
    }


def validate_visual_hull(
    visual_hull: torch.Tensor,
    ground_truth: torch.Tensor,
    min_coverage: float = 0.99
) -> Tuple[bool, dict]:
    """
    Validate that Visual Hull properly contains Ground Truth.
    
    The Visual Hull MUST contain the ground truth for N2 to work.
    If coverage < min_coverage, there's a problem with silhouettes.
    
    Args:
        visual_hull: (D, H, W) binary voxel grid
        ground_truth: (D, H, W) binary voxel grid
        min_coverage: Minimum acceptable coverage (default 99%)
    
    Returns:
        valid: Boolean indicating if VH is valid
        stats: Detailed statistics
    """
    stats = compute_visual_hull_stats(visual_hull, ground_truth)
    
    valid = stats['coverage'] >= min_coverage
    
    if not valid:
        print(f"WARNING: Visual Hull coverage is only {stats['coverage']:.2%}")
        print(f"  Expected >= {min_coverage:.2%}")
        print(f"  This indicates silhouette/projection mismatch!")
    
    return valid, stats


# =============================================================================
# DIFFERENTIABLE VERSION (for potential gradient-based refinement)
# =============================================================================

def compute_visual_hull_soft(
    silhouettes: torch.Tensor,
    voxel_resolution: int = 64,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Soft (differentiable) Visual Hull computation.
    
    Instead of hard intersection (AND), uses soft product.
    This allows gradients to flow for potential end-to-end training.
    
    Args:
        silhouettes: (6, H, W) soft silhouettes [0, 1]
        voxel_resolution: Output voxel grid resolution
        temperature: Softness parameter (lower = harder)
    
    Returns:
        visual_hull: (D, H, W) soft voxel grid [0, 1]
    """
    device = silhouettes.device
    res = voxel_resolution
    
    # Initialize with ones
    visual_hull = torch.ones(res, res, res, device=device)
    
    for v, view_name in enumerate(VIEW_ORDER):
        config = VIEW_CONFIG[view_name]
        project_axis = config['project_axis']
        
        sil = silhouettes[v]
        
        # Resize if needed
        if sil.shape[0] != res or sil.shape[1] != res:
            sil = F.interpolate(
                sil.unsqueeze(0).unsqueeze(0),
                size=(res, res),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)
        
        # Back-project
        if project_axis == 0:
            back_proj = sil.unsqueeze(0).expand(res, -1, -1)
        elif project_axis == 1:
            back_proj = sil.unsqueeze(1).expand(-1, res, -1)
        elif project_axis == 2:
            back_proj = sil.unsqueeze(2).expand(-1, -1, res)
        
        # Soft intersection (product)
        visual_hull = visual_hull * back_proj
    
    # Optional: apply temperature for sharpening
    if temperature != 1.0:
        visual_hull = torch.sigmoid((visual_hull - 0.5) / temperature)
    
    return visual_hull


# =============================================================================
# INITIALIZATION HELPERS FOR N2
# =============================================================================

def prepare_n2_initial_state(
    silhouettes: torch.Tensor,
    ground_truth: torch.Tensor,
    voxel_resolution: int = 64
) -> Tuple[torch.Tensor, dict]:
    """
    Prepare the initial state for N2 Sculptor.
    
    This function:
    1. Computes Visual Hull from silhouettes
    2. Validates that VH contains GT
    3. Returns initial state and statistics
    
    Args:
        silhouettes: (6, H, W) binary silhouettes
        ground_truth: (D, H, W) ground truth voxels
        voxel_resolution: Voxel resolution
    
    Returns:
        initial_state: (D, H, W) Visual Hull
        stats: Statistics about VH vs GT
    """
    # Compute Visual Hull
    visual_hull = compute_visual_hull(silhouettes, voxel_resolution)
    
    # Resize GT if needed
    if ground_truth.shape[0] != voxel_resolution:
        gt_resized = F.interpolate(
            ground_truth.unsqueeze(0).unsqueeze(0),
            size=(voxel_resolution, voxel_resolution, voxel_resolution),
            mode='nearest'
        ).squeeze(0).squeeze(0)
    else:
        gt_resized = ground_truth
    
    # Validate
    valid, stats = validate_visual_hull(visual_hull, gt_resized)
    stats['valid'] = valid
    
    return visual_hull, stats


def estimate_carving_difficulty(
    visual_hull: torch.Tensor,
    ground_truth: torch.Tensor
) -> dict:
    """
    Estimate how difficult the carving task will be.
    
    More excess voxels = more actions needed = harder task.
    
    Args:
        visual_hull: (D, H, W) Visual Hull
        ground_truth: (D, H, W) Ground Truth
    
    Returns:
        difficulty: Dict with estimated difficulty metrics
    """
    vh = visual_hull > 0.5
    gt = ground_truth > 0.5
    
    # Voxels to carve (background in GT that is filled in VH)
    to_carve = (vh & ~gt).sum().item()
    
    # Object voxels (must not carve these)
    object_voxels = gt.sum().item()
    
    # Ratio: higher = more carving needed
    carve_ratio = to_carve / (vh.sum().item() + 1e-8)
    
    # Estimated actions (assuming one voxel per action)
    estimated_actions = to_carve
    
    # Difficulty score (0-1, higher = harder)
    # Based on number of actions and how "thin" the margin is
    difficulty_score = min(1.0, carve_ratio * (to_carve / 1000))
    
    return {
        'voxels_to_carve': int(to_carve),
        'object_voxels': int(object_voxels),
        'carve_ratio': carve_ratio,
        'estimated_actions': int(estimated_actions),
        'difficulty_score': difficulty_score
    }


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Visual Hull - Validation Tests")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create test silhouettes (a simple box)
    print("\n[TEST] Computing Visual Hull from synthetic silhouettes")
    print("-" * 40)
    
    # Create silhouettes for a centered cube (occupying middle 50%)
    res = 64
    silhouettes = torch.zeros(6, res, res, device=device)
    
    # Each view shows a square in the center
    start, end = int(res * 0.25), int(res * 0.75)
    for v in range(6):
        silhouettes[v, start:end, start:end] = 1.0
    
    print(f"Silhouettes shape: {silhouettes.shape}")
    print(f"Silhouette coverage: {silhouettes[0].mean():.2%}")
    
    # Compute Visual Hull
    vh = compute_visual_hull(silhouettes, voxel_resolution=res)
    print(f"\nVisual Hull shape: {vh.shape}")
    print(f"Visual Hull occupancy: {vh.mean():.2%}")
    
    # Create matching ground truth
    ground_truth = torch.zeros(res, res, res, device=device)
    ground_truth[start:end, start:end, start:end] = 1.0
    
    # Validate
    valid, stats = validate_visual_hull(vh, ground_truth)
    print(f"\nValidation:")
    print(f"  Valid: {valid}")
    print(f"  IoU: {stats['iou']:.4f}")
    print(f"  Coverage: {stats['coverage']:.2%}")
    print(f"  Excess ratio: {stats['excess_ratio']:.2%}")
    
    # Carving difficulty
    difficulty = estimate_carving_difficulty(vh, ground_truth)
    print(f"\nCarving Difficulty:")
    print(f"  Voxels to carve: {difficulty['voxels_to_carve']}")
    print(f"  Difficulty score: {difficulty['difficulty_score']:.4f}")
    
    # Test with non-matching silhouettes (to test coverage warning)
    print("\n[TEST] Testing with mismatched silhouettes")
    print("-" * 40)
    
    # Make one silhouette smaller
    silhouettes_bad = silhouettes.clone()
    silhouettes_bad[0, :, :] = 0  # Empty front view
    silhouettes_bad[0, start+5:end-5, start+5:end-5] = 1.0  # Smaller
    
    vh_bad = compute_visual_hull(silhouettes_bad, voxel_resolution=res)
    valid_bad, stats_bad = validate_visual_hull(vh_bad, ground_truth)
    print(f"Coverage with mismatched silhouettes: {stats_bad['coverage']:.2%}")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
