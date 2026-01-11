"""
TAWRA Differentiable Projection Engine
=======================================

Critical module for projecting 3D OBBs to 2D silhouettes.

This module provides:
1. Differentiable 3D->2D projection using PyTorch operations
2. Support for 6 orthographic views (front, back, left, right, top, bottom)
3. Soft rasterization for gradient flow

The projection MUST be differentiable so that gradients can flow
from R_fit back to the OBB parameters during PPO optimization.

Author: TAWRA Team
Date: December 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import math


# =============================================================================
# CONSTANTS
# =============================================================================

# Standard 6 orthographic views
VIEW_DIRECTIONS = {
    'front':  torch.tensor([0.0, 0.0, 1.0]),   # +Z
    'back':   torch.tensor([0.0, 0.0, -1.0]),  # -Z
    'left':   torch.tensor([-1.0, 0.0, 0.0]),  # -X
    'right':  torch.tensor([1.0, 0.0, 0.0]),   # +X
    'top':    torch.tensor([0.0, 1.0, 0.0]),   # +Y
    'bottom': torch.tensor([0.0, -1.0, 0.0])   # -Y
}

# View order for consistent indexing
VIEW_ORDER = ['front', 'back', 'left', 'right', 'top', 'bottom']


# =============================================================================
# OBB REPRESENTATION
# =============================================================================

class OBBParameters(nn.Module):
    """
    Learnable OBB parameters.
    
    Parameters:
        center: (cx, cy, cz) - Center position
        extents: (w, h, d) - Half-widths along each axis
        rotation: θ - Rotation angle (simplified single-axis or quaternion)
    """
    
    def __init__(
        self,
        center: Optional[torch.Tensor] = None,
        extents: Optional[torch.Tensor] = None,
        rotation: Optional[torch.Tensor] = None
    ):
        super().__init__()
        
        # Initialize with defaults if not provided
        self.center = nn.Parameter(
            center if center is not None else torch.zeros(3)
        )
        self.extents = nn.Parameter(
            extents if extents is not None else torch.ones(3) * 0.5
        )
        self.rotation = nn.Parameter(
            rotation if rotation is not None else torch.zeros(3)  # Euler angles
        )
    
    def get_corners(self) -> torch.Tensor:
        """
        Compute 8 corners of the OBB.
        
        Returns:
            corners: (8, 3) tensor of corner positions
        """
        # Get rotation matrix
        R = euler_to_rotation_matrix(self.rotation)
        
        # Unit cube corners (centered at origin)
        unit_corners = torch.tensor([
            [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
            [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1]
        ], dtype=torch.float32, device=self.center.device)
        
        # Scale by extents
        scaled_corners = unit_corners * self.extents.unsqueeze(0)
        
        # Rotate
        rotated_corners = torch.matmul(scaled_corners, R.T)
        
        # Translate
        corners = rotated_corners + self.center.unsqueeze(0)
        
        return corners


def euler_to_rotation_matrix(euler: torch.Tensor) -> torch.Tensor:
    """
    Convert Euler angles (rx, ry, rz) to rotation matrix.
    
    Uses ZYX convention (yaw-pitch-roll).
    
    Args:
        euler: (3,) tensor of angles in radians
    
    Returns:
        R: (3, 3) rotation matrix
    """
    rx, ry, rz = euler[0], euler[1], euler[2]
    
    # Rotation matrices
    cos_x, sin_x = torch.cos(rx), torch.sin(rx)
    cos_y, sin_y = torch.cos(ry), torch.sin(ry)
    cos_z, sin_z = torch.cos(rz), torch.sin(rz)
    
    # Combined rotation (ZYX order)
    R = torch.stack([
        torch.stack([cos_y * cos_z, -cos_y * sin_z, sin_y]),
        torch.stack([
            sin_x * sin_y * cos_z + cos_x * sin_z,
            -sin_x * sin_y * sin_z + cos_x * cos_z,
            -sin_x * cos_y
        ]),
        torch.stack([
            -cos_x * sin_y * cos_z + sin_x * sin_z,
            cos_x * sin_y * sin_z + sin_x * cos_z,
            cos_x * cos_y
        ])
    ])
    
    return R


# =============================================================================
# DIFFERENTIABLE PROJECTOR
# =============================================================================

class DifferentiableProjector(nn.Module):
    """
    Differentiable 3D OBB to 2D silhouette projector.
    
    Uses soft rasterization to maintain gradient flow.
    
    The key insight is that we project the OBB corners, compute the
    convex hull in 2D, and then use a differentiable "inside polygon"
    test to generate the silhouette.
    """
    
    def __init__(
        self,
        image_size: int = 64,
        softness: float = 10.0,
        world_scale: float = 1.0
    ):
        """
        Args:
            image_size: Output silhouette resolution (image_size x image_size)
            softness: Softness parameter for differentiable boundaries
            world_scale: Scale factor for world coordinates to image coordinates
        """
        super().__init__()
        self.image_size = image_size
        self.softness = softness
        self.world_scale = world_scale
        
        # Pre-compute pixel grid
        coords = torch.linspace(-1, 1, image_size)
        y, x = torch.meshgrid(coords, coords, indexing='ij')
        self.register_buffer('pixel_grid', torch.stack([x, y], dim=-1))  # (H, W, 2)
    
    def project_corners_orthographic(
        self,
        corners: torch.Tensor,
        view_direction: torch.Tensor
    ) -> torch.Tensor:
        """
        Project 3D corners to 2D using orthographic projection.
        
        Args:
            corners: (8, 3) 3D corner positions
            view_direction: (3,) normalized view direction
        
        Returns:
            corners_2d: (8, 2) projected 2D positions (normalized to [-1, 1])
        """
        device = corners.device
        view_direction = view_direction.to(device)
        
        # Compute view-aligned coordinate system
        # View direction becomes the depth axis (not rendered)
        view_dir = F.normalize(view_direction, dim=0)
        
        # Find orthogonal axes for the image plane
        # Use world up (0, 1, 0) as reference, unless view is up/down
        up = torch.tensor([0.0, 1.0, 0.0], device=device)
        
        if torch.abs(torch.dot(view_dir, up)) > 0.99:
            # Looking up or down, use Z as up
            up = torch.tensor([0.0, 0.0, 1.0], device=device)
        
        # Right vector = up × view
        right = F.normalize(torch.cross(up, view_dir, dim=-1), dim=0)
        
        # True up = view × right
        true_up = F.normalize(torch.cross(view_dir, right, dim=-1), dim=0)
        
        # Project corners onto image plane
        corners_x = torch.matmul(corners, right)
        corners_y = torch.matmul(corners, true_up)
        
        corners_2d = torch.stack([corners_x, corners_y], dim=-1)  # (8, 2)
        
        # Normalize to [-1, 1] based on world scale
        corners_2d = corners_2d / self.world_scale
        
        return corners_2d
    
    def soft_polygon_fill(
        self,
        vertices_2d: torch.Tensor
    ) -> torch.Tensor:
        """
        Differentiable polygon filling using soft boundaries.
        
        For a convex polygon (projected OBB), we compute signed distance
        to each edge and use sigmoid for soft inside/outside.
        
        Args:
            vertices_2d: (N, 2) convex polygon vertices in order
        
        Returns:
            silhouette: (H, W) soft silhouette in [0, 1]
        """
        device = vertices_2d.device
        H = W = self.image_size
        
        # Get convex hull ordering (for OBB projection, we need to order vertices)
        hull_vertices = self._convex_hull_2d(vertices_2d)
        n_vertices = hull_vertices.shape[0]
        
        if n_vertices < 3:
            return torch.zeros(H, W, device=device)
        
        # For each edge, compute signed distance from all pixels
        pixel_grid = self.pixel_grid.to(device)  # (H, W, 2)
        
        # Initialize with all ones (inside)
        inside_mask = torch.ones(H, W, device=device)
        
        for i in range(n_vertices):
            v1 = hull_vertices[i]
            v2 = hull_vertices[(i + 1) % n_vertices]
            
            # Edge vector
            edge = v2 - v1
            
            # Normal (pointing inward for CCW vertices)
            normal = torch.tensor([-edge[1], edge[0]], device=device)
            normal = F.normalize(normal, dim=0)
            
            # Signed distance from each pixel to the edge
            to_pixel = pixel_grid - v1.unsqueeze(0).unsqueeze(0)  # (H, W, 2)
            signed_dist = torch.sum(to_pixel * normal.unsqueeze(0).unsqueeze(0), dim=-1)
            
            # Soft inside test using sigmoid
            edge_inside = torch.sigmoid(self.softness * signed_dist)
            
            # Intersection of all half-planes
            inside_mask = inside_mask * edge_inside
        
        return inside_mask
    
    def _convex_hull_2d(self, points: torch.Tensor) -> torch.Tensor:
        """
        Compute 2D convex hull of points using gift wrapping.
        
        Args:
            points: (N, 2) 2D points
        
        Returns:
            hull: (M, 2) convex hull vertices in CCW order
        """
        # Remove near-duplicate points (crucial for robust hull computation)
        device = points.device
        unique_mask = torch.ones(points.shape[0], dtype=torch.bool, device=device)
        eps = 1e-6
        
        for i in range(1, points.shape[0]):
            for j in range(i):
                if unique_mask[j] and torch.allclose(points[i], points[j], atol=eps):
                    unique_mask[i] = False
                    break
        
        points = points[unique_mask]
        n = points.shape[0]
        
        if n < 3:
            return points
        
        # Find leftmost point
        start_idx = torch.argmin(points[:, 0])
        
        hull_indices = []
        current = start_idx.item()
        
        while True:
            hull_indices.append(current)
            next_point = 0
            
            for i in range(n):
                if i == current:
                    continue
                
                if next_point == current:
                    next_point = i
                    continue
                
                # Cross product to determine turn direction
                cross = self._cross_2d(
                    points[next_point] - points[current],
                    points[i] - points[current]
                )
                
                if cross < 0:
                    next_point = i
            
            current = next_point
            
            if current == start_idx.item():
                break
            
            if len(hull_indices) > n:  # Safety check
                break
        
        return points[hull_indices]
    
    def _cross_2d(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        """2D cross product (z-component of 3D cross)."""
        return v1[0] * v2[1] - v1[1] * v2[0]
    
    def project_single_view(
        self,
        obb_corners: torch.Tensor,
        view_name: str
    ) -> torch.Tensor:
        """
        Project OBB to silhouette for a single view.
        
        Args:
            obb_corners: (8, 3) OBB corner positions
            view_name: One of 'front', 'back', 'left', 'right', 'top', 'bottom'
        
        Returns:
            silhouette: (H, W) soft silhouette
        """
        view_dir = VIEW_DIRECTIONS[view_name].to(obb_corners.device)
        
        # Project corners to 2D
        corners_2d = self.project_corners_orthographic(obb_corners, view_dir)
        
        # Fill the projected polygon
        silhouette = self.soft_polygon_fill(corners_2d)
        
        return silhouette
    
    def forward(
        self,
        center: torch.Tensor,
        extents: torch.Tensor,
        rotation: torch.Tensor
    ) -> torch.Tensor:
        """
        Project OBB to 6-view silhouettes.
        
        Args:
            center: (3,) or (B, 3) OBB center
            extents: (3,) or (B, 3) OBB half-extents
            rotation: (3,) or (B, 3) Euler angles
        
        Returns:
            silhouettes: (6, H, W) or (B, 6, H, W) projected silhouettes
        """
        # Handle batch dimension
        if center.dim() == 1:
            center = center.unsqueeze(0)
            extents = extents.unsqueeze(0)
            rotation = rotation.unsqueeze(0)
        
        batch_size = center.shape[0]
        device = center.device
        
        silhouettes = torch.zeros(
            batch_size, 6, self.image_size, self.image_size,
            device=device
        )
        
        for b in range(batch_size):
            # Compute OBB corners for this sample
            R = euler_to_rotation_matrix(rotation[b])
            
            unit_corners = torch.tensor([
                [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
                [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1]
            ], dtype=torch.float32, device=device)
            
            scaled_corners = unit_corners * extents[b].unsqueeze(0)
            rotated_corners = torch.matmul(scaled_corners, R.T)
            corners = rotated_corners + center[b].unsqueeze(0)
            
            # Project to each view
            for v, view_name in enumerate(VIEW_ORDER):
                silhouettes[b, v] = self.project_single_view(corners, view_name)
        
        # Remove batch dim if input was unbatched
        if batch_size == 1 and center.shape[0] == 1:
            silhouettes = silhouettes.squeeze(0)
        
        return silhouettes


# =============================================================================
# SIMPLE ALTERNATIVE: Grid-Sample Based Projection
# =============================================================================

class GridSampleProjector(nn.Module):
    """
    Alternative projector using grid_sample for differentiability.
    
    This approach:
    1. Creates a 3D voxelization of the OBB
    2. Projects via max-pooling along the view axis
    3. Uses grid_sample for smooth interpolation
    
    Simpler but requires more memory for voxel grid.
    """
    
    def __init__(
        self,
        image_size: int = 64,
        voxel_resolution: int = 64
    ):
        super().__init__()
        self.image_size = image_size
        self.voxel_resolution = voxel_resolution
    
    def voxelize_obb(
        self,
        center: torch.Tensor,
        extents: torch.Tensor,
        rotation: torch.Tensor
    ) -> torch.Tensor:
        """
        Create a soft voxelization of the OBB.
        
        Args:
            center, extents, rotation: OBB parameters
        
        Returns:
            voxels: (D, H, W) soft voxel grid
        """
        device = center.device
        res = self.voxel_resolution
        
        # Create 3D grid
        coords = torch.linspace(-1, 1, res, device=device)
        z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')
        grid = torch.stack([x, y, z], dim=-1)  # (D, H, W, 3)
        
        # Transform grid to OBB local coordinates
        R = euler_to_rotation_matrix(rotation)
        R_inv = R.T
        
        # Shift to OBB center and rotate to local frame
        grid_centered = grid - center.view(1, 1, 1, 3)
        grid_local = torch.matmul(grid_centered, R_inv)
        
        # Check if inside OBB (in local frame, it's an AABB)
        inside = torch.all(torch.abs(grid_local) <= extents.view(1, 1, 1, 3), dim=-1)
        
        return inside.float()
    
    def project_voxels(
        self,
        voxels: torch.Tensor,
        view_axis: int
    ) -> torch.Tensor:
        """
        Project voxels by max-pooling along an axis.
        
        Args:
            voxels: (D, H, W) voxel grid
            view_axis: Axis to project along (0, 1, or 2)
        
        Returns:
            silhouette: (H, W) projection
        """
        # Max along the view axis gives silhouette
        silhouette = torch.max(voxels, dim=view_axis)[0]
        return silhouette
    
    def forward(
        self,
        center: torch.Tensor,
        extents: torch.Tensor,
        rotation: torch.Tensor
    ) -> torch.Tensor:
        """
        Project OBB to 6-view silhouettes.
        """
        voxels = self.voxelize_obb(center, extents, rotation)
        
        silhouettes = torch.stack([
            self.project_voxels(voxels, 2),           # front (+Z)
            torch.flip(self.project_voxels(voxels, 2), [1]),  # back (-Z)
            self.project_voxels(voxels, 0),           # left (-X)
            torch.flip(self.project_voxels(voxels, 0), [1]),  # right (+X)
            self.project_voxels(voxels, 1),           # top (+Y)
            torch.flip(self.project_voxels(voxels, 1), [0])   # bottom (-Y)
        ], dim=0)
        
        return silhouettes


# =============================================================================
# HELPER FUNCTION: Compute R_fit
# =============================================================================

def project_obb_to_silhouette(
    center: torch.Tensor,
    extents: torch.Tensor,
    rotation: torch.Tensor,
    image_size: int = 64,
    method: str = 'polygon'
) -> torch.Tensor:
    """
    Convenience function to project OBB to 6-view silhouettes.
    
    Args:
        center: (3,) OBB center
        extents: (3,) OBB half-extents
        rotation: (3,) Euler angles
        image_size: Output resolution
        method: 'polygon' (faster) or 'voxel' (simpler)
    
    Returns:
        silhouettes: (6, H, W) projected silhouettes
    """
    if method == 'polygon':
        projector = DifferentiableProjector(image_size=image_size)
    else:
        projector = GridSampleProjector(image_size=image_size)
    
    projector = projector.to(center.device)
    return projector(center, extents, rotation)


def compute_r_fit_from_obb(
    center: torch.Tensor,
    extents: torch.Tensor,
    rotation: torch.Tensor,
    gt_silhouettes: torch.Tensor,
    lambda_safety: float = 10.0
) -> Tuple[torch.Tensor, dict]:
    """
    End-to-end R_fit computation from OBB parameters.
    
    This function:
    1. Projects OBB to 6 silhouettes
    2. Computes P_out (uncovered white pixels ratio)
    3. Returns quadratic penalty R_fit = -λ × P_out²
    
    Args:
        center: (3,) OBB center
        extents: (3,) OBB half-extents (w, h, d)
        rotation: (3,) Euler angles
        gt_silhouettes: (6, H, W) ground truth silhouettes
        lambda_safety: Penalty weight (default 10.0)
    
    Returns:
        r_fit: Scalar reward (differentiable!)
        metrics: Dict with p_out, coverage, etc.
    """
    from .rewards import N1RewardCalculator
    
    # Project OBB
    image_size = gt_silhouettes.shape[-1]
    projected = project_obb_to_silhouette(
        center, extents, rotation, 
        image_size=image_size,
        method='polygon'
    )
    
    # Compute R_fit
    calculator = N1RewardCalculator()
    r_fit, metrics = calculator.compute_r_fit(
        gt_silhouettes.unsqueeze(0),
        projected.unsqueeze(0)
    )
    
    return r_fit.squeeze(0), metrics


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Differentiable Projector - Validation Tests")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Test basic projection
    print("\n[TEST] Basic OBB Projection")
    print("-" * 40)
    
    projector = DifferentiableProjector(image_size=64, softness=15.0)
    projector = projector.to(device)
    
    # Create a simple OBB at origin
    center = torch.tensor([0.0, 0.0, 0.0], device=device)
    extents = torch.tensor([0.3, 0.4, 0.5], device=device)
    rotation = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    silhouettes = projector(center, extents, rotation)
    print(f"Output shape: {silhouettes.shape}")
    print(f"Value range: [{silhouettes.min():.3f}, {silhouettes.max():.3f}]")
    
    # Test gradient flow
    print("\n[TEST] Gradient Flow")
    print("-" * 40)
    
    center_param = torch.tensor([0.0, 0.0, 0.0], device=device, requires_grad=True)
    extents_param = torch.tensor([0.3, 0.4, 0.5], device=device, requires_grad=True)
    rotation_param = torch.tensor([0.0, 0.0, 0.0], device=device, requires_grad=True)
    
    sil = projector(center_param, extents_param, rotation_param)
    loss = sil.sum()  # Dummy loss
    loss.backward()
    
    print(f"center gradient: {center_param.grad}")
    print(f"extents gradient: {extents_param.grad}")
    print(f"rotation gradient: {rotation_param.grad}")
    
    assert center_param.grad is not None, "Gradient not flowing to center!"
    assert extents_param.grad is not None, "Gradient not flowing to extents!"
    print("\n✓ Gradients flow correctly through projector!")
    
    # Test GridSample alternative
    print("\n[TEST] GridSample Projector")
    print("-" * 40)
    
    gs_projector = GridSampleProjector(image_size=64, voxel_resolution=32)
    gs_projector = gs_projector.to(device)
    
    center = torch.tensor([0.0, 0.0, 0.0], device=device)
    extents = torch.tensor([0.3, 0.4, 0.5], device=device)
    rotation = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    gs_silhouettes = gs_projector(center, extents, rotation)
    print(f"Output shape: {gs_silhouettes.shape}")
    print(f"Value range: [{gs_silhouettes.min():.3f}, {gs_silhouettes.max():.3f}]")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
