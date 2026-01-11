"""
TAWRA Silhouette Preprocessing
==============================

Legitimate preprocessing functions for aligning silhouette images
WITHOUT using the ground truth 3D voxels.

The key insight: silhouettes from different sources may be offset/scaled differently.
We can align them using only 2D information (center of mass, bounding box).

This is NOT cheating - we're cleaning the input, not using the answer to create the question.

Author: TAWRA Team
Date: December 2025
"""

import numpy as np
from typing import Tuple, Optional
from scipy.ndimage import center_of_mass, shift
import warnings


def recenter_silhouette(
    image: np.ndarray,
    target_center: Optional[Tuple[float, float]] = None,
    fill_value: float = 0.0
) -> np.ndarray:
    """
    Recenter a binary silhouette image by its center of mass.
    
    This aligns the object's centroid to the image center, ensuring
    consistency between silhouettes and voxel grids.
    
    Args:
        image: (H, W) binary image with values in [0, 1]
        target_center: (y, x) target center. Defaults to image center.
        fill_value: Value to fill empty regions after shift
    
    Returns:
        Recentered image of same shape
    """
    h, w = image.shape
    
    # Default target: image center
    if target_center is None:
        target_center = (h / 2, w / 2)
    
    # Find center of mass (centroid of white pixels)
    # Returns (y, x) coordinates
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Ignore NaN warnings
        cy, cx = center_of_mass(image)
    
    # Handle empty image
    if np.isnan(cy) or np.isnan(cx):
        return image.copy()
    
    # Compute shift needed to move centroid to target
    shift_y = target_center[0] - cy
    shift_x = target_center[1] - cx
    
    # Apply shift
    # mode='constant' fills borders with cval
    recentered = shift(
        image, 
        shift=[shift_y, shift_x], 
        mode='constant', 
        cval=fill_value,
        order=1  # Bilinear interpolation for smooth shift
    )
    
    # Re-binarize to remove interpolation artifacts
    recentered = (recentered > 0.5).astype(np.float32)
    
    return recentered


def recenter_silhouette_by_bbox(
    image: np.ndarray,
    fill_value: float = 0.0
) -> np.ndarray:
    """
    Recenter a binary silhouette by its bounding box center.
    
    Alternative to center_of_mass that's more robust for 
    objects with holes or uneven density.
    
    Args:
        image: (H, W) binary image
        fill_value: Value to fill empty regions
    
    Returns:
        Recentered image
    """
    h, w = image.shape
    
    # Find bounding box
    rows = np.any(image > 0.5, axis=1)
    cols = np.any(image > 0.5, axis=0)
    
    if not rows.any() or not cols.any():
        return image.copy()
    
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]
    
    # Bounding box center
    bbox_cy = (row_min + row_max) / 2
    bbox_cx = (col_min + col_max) / 2
    
    # Target: image center
    target_cy = h / 2
    target_cx = w / 2
    
    # Compute shift
    shift_y = target_cy - bbox_cy
    shift_x = target_cx - bbox_cx
    
    # Apply shift
    recentered = shift(
        image,
        shift=[shift_y, shift_x],
        mode='constant',
        cval=fill_value,
        order=1
    )
    
    # Re-binarize
    recentered = (recentered > 0.5).astype(np.float32)
    
    return recentered


def normalize_silhouette_scale(
    image: np.ndarray,
    target_coverage: float = 0.5,
    min_coverage: float = 0.01
) -> np.ndarray:
    """
    Normalize the scale of a silhouette to a target coverage.
    
    This helps align objects of different apparent sizes.
    
    Args:
        image: (H, W) binary image
        target_coverage: Desired fraction of image covered by object
        min_coverage: Minimum coverage to attempt scaling
    
    Returns:
        Rescaled and recentered image
    """
    from scipy.ndimage import zoom
    
    h, w = image.shape
    current_coverage = image.mean()
    
    if current_coverage < min_coverage:
        return image.copy()
    
    # Compute scale factor
    # coverage scales with area (scale^2)
    scale = np.sqrt(target_coverage / current_coverage)
    
    # Limit scale to reasonable range
    scale = np.clip(scale, 0.5, 2.0)
    
    if abs(scale - 1.0) < 0.05:
        return image.copy()
    
    # Zoom image
    scaled = zoom(image, scale, order=1, mode='constant', cval=0)
    
    # Crop or pad to original size
    sh, sw = scaled.shape
    result = np.zeros((h, w), dtype=np.float32)
    
    # Compute paste coordinates
    src_y1 = max(0, (sh - h) // 2)
    src_y2 = min(sh, src_y1 + h)
    src_x1 = max(0, (sw - w) // 2)
    src_x2 = min(sw, src_x1 + w)
    
    dst_y1 = max(0, (h - sh) // 2)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    dst_x1 = max(0, (w - sw) // 2)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    
    result[dst_y1:dst_y2, dst_x1:dst_x2] = scaled[src_y1:src_y2, src_x1:src_x2]
    
    # Re-binarize
    result = (result > 0.5).astype(np.float32)
    
    return result


def preprocess_silhouettes(
    silhouettes: np.ndarray,
    recenter: bool = True,
    use_bbox: bool = False,
    normalize_scale: bool = False,
    target_coverage: float = 0.5
) -> np.ndarray:
    """
    Preprocess a batch of silhouettes for Visual Hull computation.
    
    Args:
        silhouettes: (N, H, W) batch of binary silhouettes
        recenter: Whether to recenter each silhouette
        use_bbox: Use bounding box center instead of center of mass
        normalize_scale: Whether to normalize scales
        target_coverage: Target coverage for scale normalization
    
    Returns:
        Preprocessed silhouettes
    """
    result = np.zeros_like(silhouettes)
    
    for i in range(silhouettes.shape[0]):
        sil = silhouettes[i].copy()
        
        # Normalize scale first (if enabled)
        if normalize_scale:
            sil = normalize_silhouette_scale(sil, target_coverage)
        
        # Then recenter
        if recenter:
            if use_bbox:
                sil = recenter_silhouette_by_bbox(sil)
            else:
                sil = recenter_silhouette(sil)
        
        result[i] = sil
    
    return result


def compute_silhouette_alignment_stats(
    silhouettes: np.ndarray
) -> dict:
    """
    Compute statistics about silhouette alignment.
    
    Useful for diagnosing misalignment issues.
    
    Args:
        silhouettes: (N, H, W) batch of silhouettes
    
    Returns:
        Dict with alignment statistics
    """
    n, h, w = silhouettes.shape
    target_center = (h / 2, w / 2)
    
    offsets = []
    coverages = []
    
    for i in range(n):
        sil = silhouettes[i]
        coverage = sil.mean()
        coverages.append(coverage)
        
        if coverage > 0.01:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cy, cx = center_of_mass(sil)
            
            if not np.isnan(cy) and not np.isnan(cx):
                offset = np.sqrt((cy - target_center[0])**2 + (cx - target_center[1])**2)
                offsets.append(offset)
    
    return {
        'mean_offset': np.mean(offsets) if offsets else 0.0,
        'max_offset': np.max(offsets) if offsets else 0.0,
        'mean_coverage': np.mean(coverages),
        'std_coverage': np.std(coverages),
        'n_valid': len(offsets)
    }


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Preprocessing Tests")
    print("=" * 60)
    
    # Create test image - off-center circle
    h, w = 64, 64
    y, x = np.ogrid[:h, :w]
    
    # Circle at (20, 40) instead of center (32, 32)
    cx, cy = 40, 20
    radius = 10
    test_image = ((x - cx)**2 + (y - cy)**2 < radius**2).astype(np.float32)
    
    print(f"\nOriginal image:")
    print(f"  Shape: {test_image.shape}")
    print(f"  Coverage: {test_image.mean():.4f}")
    
    # Find original center of mass
    oy, ox = center_of_mass(test_image)
    print(f"  Center of mass: ({oy:.1f}, {ox:.1f})")
    print(f"  Target center: ({h/2}, {w/2})")
    
    # Recenter
    recentered = recenter_silhouette(test_image)
    ny, nx = center_of_mass(recentered)
    
    print(f"\nRecentered image:")
    print(f"  Coverage: {recentered.mean():.4f}")
    print(f"  New center: ({ny:.1f}, {nx:.1f})")
    print(f"  Offset from target: {np.sqrt((ny-h/2)**2 + (nx-w/2)**2):.2f}")
    
    # Test batch processing
    batch = np.stack([test_image, test_image, test_image], axis=0)
    processed = preprocess_silhouettes(batch)
    
    stats = compute_silhouette_alignment_stats(batch)
    print(f"\nOriginal batch stats: offset={stats['mean_offset']:.2f}")
    
    stats = compute_silhouette_alignment_stats(processed)
    print(f"Processed batch stats: offset={stats['mean_offset']:.2f}")
    
    print("\n" + "=" * 60)
    print("✓ Preprocessing tests complete!")
    print("=" * 60)
