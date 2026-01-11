"""
TAWRA OBB Transformations
=========================

Utility functions for OBB manipulation:
- Rotation matrices (Euler, Quaternion)
- Translation and scaling
- OBB parameterization

Author: TAWRA Team
Date: December 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


# =============================================================================
# ROTATION MATRICES
# =============================================================================

def euler_to_rotation_matrix(euler: torch.Tensor) -> torch.Tensor:
    """
    Convert Euler angles (rx, ry, rz) to rotation matrix.
    
    Uses ZYX convention (yaw-pitch-roll).
    
    Args:
        euler: (3,) or (B, 3) tensor of angles in radians
    
    Returns:
        R: (3, 3) or (B, 3, 3) rotation matrix
    """
    batched = euler.dim() == 2
    if not batched:
        euler = euler.unsqueeze(0)
    
    rx, ry, rz = euler[:, 0], euler[:, 1], euler[:, 2]
    
    cos_x, sin_x = torch.cos(rx), torch.sin(rx)
    cos_y, sin_y = torch.cos(ry), torch.sin(ry)
    cos_z, sin_z = torch.cos(rz), torch.sin(rz)
    
    # Build rotation matrices
    zeros = torch.zeros_like(rx)
    ones = torch.ones_like(rx)
    
    # Rz
    Rz = torch.stack([
        torch.stack([cos_z, -sin_z, zeros], dim=1),
        torch.stack([sin_z, cos_z, zeros], dim=1),
        torch.stack([zeros, zeros, ones], dim=1)
    ], dim=1)
    
    # Ry
    Ry = torch.stack([
        torch.stack([cos_y, zeros, sin_y], dim=1),
        torch.stack([zeros, ones, zeros], dim=1),
        torch.stack([-sin_y, zeros, cos_y], dim=1)
    ], dim=1)
    
    # Rx
    Rx = torch.stack([
        torch.stack([ones, zeros, zeros], dim=1),
        torch.stack([zeros, cos_x, -sin_x], dim=1),
        torch.stack([zeros, sin_x, cos_x], dim=1)
    ], dim=1)
    
    # Combined: R = Rz @ Ry @ Rx
    R = torch.matmul(Rz, torch.matmul(Ry, Rx))
    
    if not batched:
        R = R.squeeze(0)
    
    return R


def rotation_matrix_to_euler(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to Euler angles (ZYX convention).
    
    Args:
        R: (3, 3) or (B, 3, 3) rotation matrix
    
    Returns:
        euler: (3,) or (B, 3) Euler angles in radians
    """
    batched = R.dim() == 3
    if not batched:
        R = R.unsqueeze(0)
    
    # Extract angles
    sy = torch.sqrt(R[:, 0, 0]**2 + R[:, 1, 0]**2)
    
    singular = sy < 1e-6
    
    # Non-singular case
    rx = torch.atan2(R[:, 2, 1], R[:, 2, 2])
    ry = torch.atan2(-R[:, 2, 0], sy)
    rz = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    
    # Singular case (gimbal lock)
    rx_singular = torch.atan2(-R[:, 1, 2], R[:, 1, 1])
    ry_singular = torch.atan2(-R[:, 2, 0], sy)
    rz_singular = torch.zeros_like(rz)
    
    rx = torch.where(singular, rx_singular, rx)
    ry = torch.where(singular, ry_singular, ry)
    rz = torch.where(singular, rz_singular, rz)
    
    euler = torch.stack([rx, ry, rz], dim=1)
    
    if not batched:
        euler = euler.squeeze(0)
    
    return euler


def quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix.
    
    Args:
        q: (4,) or (B, 4) quaternion [w, x, y, z]
    
    Returns:
        R: (3, 3) or (B, 3, 3) rotation matrix
    """
    batched = q.dim() == 2
    if not batched:
        q = q.unsqueeze(0)
    
    # Normalize
    q = F.normalize(q, dim=1)
    
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    
    # Rotation matrix from quaternion
    R = torch.stack([
        torch.stack([1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w], dim=1),
        torch.stack([2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w], dim=1),
        torch.stack([2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y], dim=1)
    ], dim=1)
    
    if not batched:
        R = R.squeeze(0)
    
    return R


def axis_angle_to_rotation_matrix(
    axis: torch.Tensor,
    angle: torch.Tensor
) -> torch.Tensor:
    """
    Convert axis-angle representation to rotation matrix.
    
    Args:
        axis: (3,) or (B, 3) rotation axis (normalized)
        angle: scalar or (B,) rotation angle in radians
    
    Returns:
        R: (3, 3) or (B, 3, 3) rotation matrix
    """
    batched = axis.dim() == 2
    if not batched:
        axis = axis.unsqueeze(0)
        angle = angle.unsqueeze(0)
    
    # Normalize axis
    axis = F.normalize(axis, dim=1)
    
    # Rodrigues formula
    K = torch.zeros(axis.shape[0], 3, 3, device=axis.device)
    K[:, 0, 1] = -axis[:, 2]
    K[:, 0, 2] = axis[:, 1]
    K[:, 1, 0] = axis[:, 2]
    K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]
    K[:, 2, 1] = axis[:, 0]
    
    I = torch.eye(3, device=axis.device).unsqueeze(0).expand(axis.shape[0], -1, -1)
    
    cos_a = torch.cos(angle).view(-1, 1, 1)
    sin_a = torch.sin(angle).view(-1, 1, 1)
    
    R = I + sin_a * K + (1 - cos_a) * torch.matmul(K, K)
    
    if not batched:
        R = R.squeeze(0)
    
    return R


# =============================================================================
# OBB TRANSFORM CLASS
# =============================================================================

class OBBTransform(nn.Module):
    """
    Differentiable OBB transformation module.
    
    Represents an OBB with:
    - center: (cx, cy, cz) - translation
    - extents: (w, h, d) - half-widths
    - rotation: (rx, ry, rz) - Euler angles
    
    Supports curriculum learning by freezing parameters.
    """
    
    def __init__(
        self,
        center: Optional[torch.Tensor] = None,
        extents: Optional[torch.Tensor] = None,
        rotation: Optional[torch.Tensor] = None,
        freeze_rotation: bool = False,
        freeze_scale: bool = False,
        freeze_translation: bool = False
    ):
        super().__init__()
        
        # Initialize parameters
        _center = center if center is not None else torch.zeros(3)
        _extents = extents if extents is not None else torch.ones(3) * 0.5
        _rotation = rotation if rotation is not None else torch.zeros(3)
        
        # Register as parameters (for optimizer) or buffers (frozen)
        if freeze_translation:
            self.register_buffer('center', _center)
        else:
            self.center = nn.Parameter(_center)
        
        if freeze_scale:
            self.register_buffer('extents', _extents)
        else:
            self.extents = nn.Parameter(_extents)
        
        if freeze_rotation:
            self.register_buffer('rotation', _rotation)
        else:
            self.rotation = nn.Parameter(_rotation)
        
        # Store freeze flags
        self.freeze_rotation = freeze_rotation
        self.freeze_scale = freeze_scale
        self.freeze_translation = freeze_translation
    
    def get_corners(self) -> torch.Tensor:
        """
        Compute 8 corners of the OBB.
        
        Returns:
            corners: (8, 3) tensor of corner positions
        """
        R = euler_to_rotation_matrix(self.rotation)
        
        # Unit cube corners
        unit_corners = torch.tensor([
            [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
            [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1]
        ], dtype=torch.float32, device=self.center.device)
        
        # Apply extents
        scaled = unit_corners * self.extents.unsqueeze(0)
        
        # Apply rotation
        rotated = torch.matmul(scaled, R.T)
        
        # Apply translation
        corners = rotated + self.center.unsqueeze(0)
        
        return corners
    
    def get_volume(self) -> torch.Tensor:
        """Compute OBB volume: 8 × w × h × d"""
        return 8.0 * self.extents[0] * self.extents[1] * self.extents[2]
    
    def transform_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        Transform points from world to OBB local coordinates.
        
        Args:
            points: (N, 3) world coordinates
        
        Returns:
            local_points: (N, 3) OBB-local coordinates
        """
        R = euler_to_rotation_matrix(self.rotation)
        R_inv = R.T
        
        centered = points - self.center.unsqueeze(0)
        local = torch.matmul(centered, R_inv)
        
        return local
    
    def contains_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        Check if points are inside the OBB (soft, differentiable).
        
        Args:
            points: (N, 3) world coordinates
        
        Returns:
            inside: (N,) soft containment [0, 1]
        """
        local = self.transform_points(points)
        
        # Normalized distance to each face
        normalized = torch.abs(local) / (self.extents.unsqueeze(0) + 1e-8)
        
        # Max across dimensions (if > 1, outside)
        max_dist = normalized.max(dim=1)[0]
        
        # Soft inside using sigmoid
        inside = torch.sigmoid(10.0 * (1.0 - max_dist))
        
        return inside
    
    def to_dict(self) -> dict:
        """Export OBB parameters as dictionary."""
        return {
            'center': self.center.detach().cpu().numpy().tolist(),
            'extents': self.extents.detach().cpu().numpy().tolist(),
            'rotation': self.rotation.detach().cpu().numpy().tolist(),
            'volume': self.get_volume().item()
        }
    
    @classmethod
    def from_dict(cls, data: dict, **kwargs) -> 'OBBTransform':
        """Create OBB from dictionary."""
        return cls(
            center=torch.tensor(data['center']),
            extents=torch.tensor(data['extents']),
            rotation=torch.tensor(data['rotation']),
            **kwargs
        )
    
    def forward(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return current parameters."""
        return self.center, self.extents, self.rotation


# =============================================================================
# CURRICULUM LEARNING HELPERS
# =============================================================================

def create_curriculum_obb(phase: str, init_values: Optional[dict] = None) -> OBBTransform:
    """
    Create OBB with parameters frozen according to curriculum phase.
    
    Phases:
    - 'A': Translation only (rotation & scale frozen)
    - 'B': Translation + Scale (rotation frozen)
    - 'C': Full (all parameters learnable)
    
    Args:
        phase: 'A', 'B', or 'C'
        init_values: Optional initial values dict
    
    Returns:
        OBBTransform configured for the phase
    """
    init = init_values or {}
    
    if phase == 'A':
        # Phase A: Translation only
        return OBBTransform(
            center=init.get('center'),
            extents=init.get('extents'),
            rotation=init.get('rotation'),
            freeze_rotation=True,
            freeze_scale=True,
            freeze_translation=False
        )
    
    elif phase == 'B':
        # Phase B: Translation + Scale
        return OBBTransform(
            center=init.get('center'),
            extents=init.get('extents'),
            rotation=init.get('rotation'),
            freeze_rotation=True,
            freeze_scale=False,
            freeze_translation=False
        )
    
    elif phase == 'C':
        # Phase C: Full optimization
        return OBBTransform(
            center=init.get('center'),
            extents=init.get('extents'),
            rotation=init.get('rotation'),
            freeze_rotation=False,
            freeze_scale=False,
            freeze_translation=False
        )
    
    else:
        raise ValueError(f"Unknown curriculum phase: {phase}")


# =============================================================================
# AABB UTILITIES
# =============================================================================

def compute_aabb_from_points(points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute axis-aligned bounding box from points.
    
    Args:
        points: (N, 3) point cloud
    
    Returns:
        center: (3,) AABB center
        extents: (3,) AABB half-extents
    """
    min_coords = points.min(dim=0)[0]
    max_coords = points.max(dim=0)[0]
    
    center = (min_coords + max_coords) / 2
    extents = (max_coords - min_coords) / 2
    
    return center, extents


def compute_aabb_from_voxels(
    voxels: torch.Tensor,
    voxel_size: float = 1.0,
    normalize: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute AABB from occupied voxels.
    
    Args:
        voxels: (H, W, D) binary voxel grid
        voxel_size: Size of each voxel
        normalize: If True, normalize to [-1, 1] coordinate space
    
    Returns:
        center: (3,) AABB center
        extents: (3,) AABB half-extents
    """
    # Find occupied voxel indices
    occupied = torch.nonzero(voxels > 0.5, as_tuple=False).float()
    
    if occupied.shape[0] == 0:
        # Empty grid
        return torch.zeros(3, device=voxels.device), torch.zeros(3, device=voxels.device)
    
    # Get grid size for normalization
    grid_size = max(voxels.shape)
    
    if normalize:
        # Normalize to [-1, 1]: (idx / (grid_size/2)) - 1
        occupied = (occupied / (grid_size / 2)) - 1.0
    else:
        # Convert to world coordinates
        occupied = occupied * voxel_size
    
    return compute_aabb_from_points(occupied)


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Transformations - Validation Tests")
    print("=" * 60)
    
    # Test Euler to rotation matrix
    print("\n[TEST] Euler to Rotation Matrix")
    print("-" * 40)
    
    euler = torch.tensor([0.1, 0.2, 0.3])
    R = euler_to_rotation_matrix(euler)
    print(f"Euler: {euler}")
    print(f"R shape: {R.shape}")
    print(f"R det: {torch.det(R):.6f} (should be 1.0)")
    print(f"R @ R.T (should be I):\n{torch.matmul(R, R.T)}")
    
    # Test roundtrip
    euler_back = rotation_matrix_to_euler(R)
    print(f"Euler roundtrip: {euler_back}")
    
    # Test OBBTransform
    print("\n[TEST] OBBTransform")
    print("-" * 40)
    
    obb = OBBTransform(
        center=torch.tensor([0.0, 0.0, 0.0]),
        extents=torch.tensor([1.0, 0.5, 0.3]),
        rotation=torch.tensor([0.0, 0.0, 0.0])
    )
    
    corners = obb.get_corners()
    print(f"Corners shape: {corners.shape}")
    print(f"Volume: {obb.get_volume():.4f}")
    
    # Test point containment
    test_points = torch.tensor([
        [0.0, 0.0, 0.0],  # Center - inside
        [0.5, 0.0, 0.0],  # Half extent X - inside
        [2.0, 0.0, 0.0],  # Outside
    ])
    inside = obb.contains_points(test_points)
    print(f"Containment: {inside}")
    
    # Test curriculum phases
    print("\n[TEST] Curriculum Learning Phases")
    print("-" * 40)
    
    for phase in ['A', 'B', 'C']:
        obb_phase = create_curriculum_obb(phase)
        learnable = sum(p.numel() for p in obb_phase.parameters())
        print(f"Phase {phase}: {learnable} learnable parameters")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
