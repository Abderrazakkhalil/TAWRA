"""
Section (Slice) Generator Module
================================

Generates cross-section views of 3D meshes to expose internal structure.

This module addresses the Visual Hull limitation where internal cavities
and hollow regions cannot be detected from exterior silhouettes alone.

Section View ("Coupe") Description:
-----------------------------------
- Definition: A physical cross-section through the center of the object
- Algorithm: Pixel-Plane Intersection (Point-in-Mesh) sampling
- Output: Binary mask indicating where the slicing plane intersects solid material

The section view explicitly exposes internal structures, enabling the model
to better reason about cavities and hollow regions.

**Key Design Decision: Point-in-Mesh Approach**
-----------------------------------------------
Instead of computing geometric mesh-plane intersections (which produce
hollow outlines from edge contours), we use a volumetric sampling approach:

1. Generate a grid of 3D points on the cutting plane (128x128 = 16,384 points)
2. For each point, query: "Is this inside the mesh volume?"
3. Inside → White (255), Outside → Black (0)

This guarantees that hollow objects (cups, tubes) render as solid rings
(solid walls, empty center) rather than wireframe outlines.

Available Section Types:
- XY plane (Z=0): Horizontal slice through object center
- XZ plane (Y=0): Vertical slice (front-back)
- YZ plane (X=0): Vertical slice (left-right)
- Camera-aligned: Section relative to each camera view

Author: TAWRA Team
Date: January 2026
"""

import logging
from typing import Dict, Optional, Tuple, List
import numpy as np

logger = logging.getLogger(__name__)


def _get_trimesh():
    """Lazy import trimesh."""
    try:
        import trimesh
        return trimesh
    except ImportError:
        raise ImportError("trimesh is required. Install with: pip install trimesh")


# =============================================================================
# SECTION CONFIGURATION
# =============================================================================

# Section plane configurations
# Each section is defined by its normal vector (the axis perpendicular to the slice)
SECTION_CONFIG = {
    'section_xy': {
        'plane_normal': np.array([0, 0, 1], dtype=np.float32),  # XY plane, normal along Z
        'description': 'Horizontal cross-section (top-down view of slice)',
    },
    'section_xz': {
        'plane_normal': np.array([0, 1, 0], dtype=np.float32),  # XZ plane, normal along Y
        'description': 'Vertical cross-section (front view of slice)',
    },
    'section_yz': {
        'plane_normal': np.array([1, 0, 0], dtype=np.float32),  # YZ plane, normal along X
        'description': 'Vertical cross-section (side view of slice)',
    },
}

# Standard section order
SECTION_NAMES = ['section_xy', 'section_xz', 'section_yz']


# =============================================================================
# SECTION GENERATOR
# =============================================================================

class SectionGenerator:
    """
    Generates cross-section (slice) views from 3D meshes using Point-in-Mesh sampling.
    
    **Volumetric Sampling Approach:**
    Rather than computing geometric mesh-plane intersections (which produce
    hollow wireframe outlines), this generator uses a fundamentally different
    approach that samples the 3D volume directly:
    
    1. Create a grid of 3D points on the cutting plane
    2. For each point, test if it's inside the mesh using trimesh.contains()
    3. Inside → White (solid material), Outside → Black (void/air)
    
    This guarantees that:
    - A hollow Cup cut transversely → Solid Ring (white walls, black center)
    - A solid Sphere cut → Solid Disk
    - A tube → Two concentric rings (outer wall, inner void, inner wall)
    
    Cross-sections reveal internal structure that exterior silhouettes cannot capture:
    - Hollow interiors (cups, bowls, tubes)
    - Internal cavities (handles, holes)
    - Wall thickness information
    - Nested structures
    
    Usage:
        generator = SectionGenerator(resolution=128)
        sections = generator.generate_all_sections(mesh)
        # sections is Dict[str, np.ndarray] with shape (128, 128)
        
        # Or generate camera-aligned section for a specific view
        section = generator.generate_camera_section(mesh, 'front')
    """
    
    def __init__(
        self,
        resolution: int = 128,
        plane_origin: Optional[np.ndarray] = None,
        mesh_extent: float = 1.0
    ):
        """
        Initialize the section generator.
        
        Args:
            resolution: Output image resolution (creates resolution×resolution grid)
            plane_origin: Point on the cutting plane (default: origin [0,0,0])
            mesh_extent: Expected extent of the normalized mesh (default: 1.0 for [-0.5, 0.5]^3)
        """
        self.resolution = resolution
        self.plane_origin = plane_origin if plane_origin is not None else np.array([0.0, 0.0, 0.0])
        self.mesh_extent = mesh_extent
    
    def generate_section(
        self,
        mesh: 'trimesh.Trimesh',
        plane_normal: np.ndarray,
        plane_origin: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate a cross-section image using Point-in-Mesh volumetric sampling.
        
        The algorithm:
        1. Create a 2D grid of coordinates on the cutting plane
        2. Map each 2D pixel to a 3D point on the plane in mesh space
        3. Query trimesh.contains() to test which points are inside the mesh
        4. Points inside → 255 (white), outside → 0 (black)
        
        This approach directly samples the volume, guaranteeing solid-filled
        sections regardless of mesh topology or watertightness.
        
        Args:
            mesh: Normalized mesh in [-0.5, 0.5]^3
            plane_normal: Normal vector of the cutting plane (perpendicular axis)
            plane_origin: Point on the plane (default: use instance default)
            
        Returns:
            Binary section image (H, W) with values 0 or 255
        """
        if plane_origin is None:
            plane_origin = self.plane_origin.copy()
        else:
            plane_origin = np.asarray(plane_origin, dtype=np.float64)
        
        # Normalize plane normal
        plane_normal = np.asarray(plane_normal, dtype=np.float64)
        plane_normal = plane_normal / np.linalg.norm(plane_normal)
        
        # Initialize empty image
        image = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        
        try:
            # Step 1: Create orthonormal basis vectors for the cutting plane
            axis_u, axis_v = self._create_plane_basis(plane_normal)
            
            # Step 2: Generate grid of 2D coordinates on the plane
            half_extent = self.mesh_extent / 2.0
            margin = 0.05 * self.mesh_extent
            
            coords = np.linspace(-half_extent + margin, half_extent - margin, self.resolution)
            u_grid, v_grid = np.meshgrid(coords, coords, indexing='xy')
            
            u_flat = u_grid.flatten()
            v_flat = v_grid.flatten()
            
            # Step 3: Convert 2D plane coordinates to 3D points
            points_3d = (
                plane_origin[np.newaxis, :] +
                u_flat[:, np.newaxis] * axis_u[np.newaxis, :] +
                v_flat[:, np.newaxis] * axis_v[np.newaxis, :]
            )
            
            # Step 4: Test which points are inside the mesh
            # Try mesh.contains() first, fall back to ray-casting if memory error
            try:
                inside = mesh.contains(points_3d)
            except (MemoryError, ValueError) as mem_err:
                logger.debug(f"mesh.contains() failed, using ray-based fallback: {mem_err}")
                inside = self._ray_based_contains(mesh, points_3d, plane_normal)
            
            # Step 5: Reshape to image and convert to uint8
            inside_grid = inside.reshape((self.resolution, self.resolution))
            
            # Flip vertically for image coordinates (origin at top-left)
            inside_grid = np.flipud(inside_grid)
            
            # Convert to binary image (0 or 255)
            image = (inside_grid.astype(np.uint8)) * 255
            
            # Log coverage for debugging
            coverage = inside.mean() * 100
            logger.debug(f"Section coverage: {coverage:.1f}% of pixels inside mesh")
            
        except Exception as e:
            logger.warning(f"Section generation failed: {e}")
        
        return image
    
    def _ray_based_contains(
        self,
        mesh: 'trimesh.Trimesh',
        points: np.ndarray,
        ray_direction: np.ndarray
    ) -> np.ndarray:
        """
        Fallback containment test using ray casting.
        
        For each point, cast a ray and count intersections.
        Odd number of intersections → inside the mesh.
        
        This is slower than mesh.contains() but more memory-efficient
        for very complex meshes.
        
        Args:
            mesh: The mesh to test against
            points: Array of 3D points (N, 3)
            ray_direction: Direction for ray casting
            
        Returns:
            Boolean array indicating which points are inside
        """
        try:
            # Use ray casting: odd number of intersections = inside
            ray_origins = points
            ray_directions = np.tile(ray_direction, (len(points), 1))
            
            # Get intersection locations
            locations, ray_indices, _ = mesh.ray.intersects_location(
                ray_origins=ray_origins,
                ray_directions=ray_directions
            )
            
            # Count intersections per ray
            inside = np.zeros(len(points), dtype=bool)
            if len(ray_indices) > 0:
                unique_rays, counts = np.unique(ray_indices, return_counts=True)
                # Odd number of intersections → inside
                inside[unique_rays] = (counts % 2 == 1)
            
            return inside
            
        except Exception:
            # If even ray casting fails, return all False
            return np.zeros(len(points), dtype=bool)
    
    def _create_plane_basis(self, plane_normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create orthonormal basis vectors for the cutting plane.
        
        Given a plane normal N, we need two orthogonal vectors U and V
        that lie in the plane (i.e., both perpendicular to N).
        
        Args:
            plane_normal: Unit normal vector of the plane
            
        Returns:
            Tuple (axis_u, axis_v) of orthonormal basis vectors in the plane
        """
        # Choose a reference vector not parallel to the normal
        # Use (1,0,0) unless normal is nearly parallel to X-axis
        if abs(plane_normal[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([0.0, 1.0, 0.0])
        
        # First basis vector: cross product of reference and normal
        axis_u = np.cross(plane_normal, ref)
        axis_u = axis_u / np.linalg.norm(axis_u)
        
        # Second basis vector: cross product of normal and first axis
        axis_v = np.cross(plane_normal, axis_u)
        axis_v = axis_v / np.linalg.norm(axis_v)
        
        return axis_u, axis_v
    
    def generate_all_sections(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> Dict[str, np.ndarray]:
        """
        Generate all standard cross-sections (XY, XZ, YZ planes).
        
        Args:
            mesh: Normalized mesh
            
        Returns:
            Dictionary mapping section names to images
        """
        sections = {}
        
        for section_name in SECTION_NAMES:
            config = SECTION_CONFIG[section_name]
            sections[section_name] = self.generate_section(
                mesh,
                config['plane_normal']
            )
        
        return sections
    
    def generate_camera_section(
        self,
        mesh: 'trimesh.Trimesh',
        camera_view: str = 'front'
    ) -> np.ndarray:
        """
        Generate a section view aligned with a camera view.
        
        This creates a cross-section that would be seen if the camera
        could "cut through" the object at its center (Z=0 in camera frame).
        
        For each camera view:
        - front/back: Section with XY plane (normal along Z)
        - left/right: Section with YZ plane (normal along X)
        - top/bottom: Section with XZ plane (normal along Y)
        
        Args:
            mesh: Normalized mesh
            camera_view: One of 'front', 'back', 'left', 'right', 'top', 'bottom'
            
        Returns:
            Binary section image
        """
        # Map camera views to section planes
        view_to_section = {
            'front': 'section_xy',   # Cut horizontally
            'back': 'section_xy',
            'left': 'section_yz',    # Cut from side
            'right': 'section_yz',
            'top': 'section_xz',     # Cut vertically
            'bottom': 'section_xz',
        }
        
        if camera_view not in view_to_section:
            raise ValueError(f"Unknown camera view: {camera_view}")
        
        section_name = view_to_section[camera_view]
        config = SECTION_CONFIG[section_name]
        
        return self.generate_section(mesh, config['plane_normal'])
    
    def generate_multi_slice(
        self,
        mesh: 'trimesh.Trimesh',
        plane_normal: np.ndarray,
        n_slices: int = 5,
        range_fraction: float = 0.8
    ) -> List[np.ndarray]:
        """
        Generate multiple parallel cross-sections through the object.
        
        This provides a more complete view of internal structure by
        sampling at multiple depths.
        
        Args:
            mesh: Normalized mesh
            plane_normal: Normal vector of cutting planes
            n_slices: Number of slices to generate
            range_fraction: Fraction of object extent to cover (0.8 = 80%)
            
        Returns:
            List of section images from front to back
        """
        plane_normal = np.asarray(plane_normal, dtype=np.float64)
        plane_normal = plane_normal / np.linalg.norm(plane_normal)
        
        # Compute slice positions along the normal direction
        # Object is in [-0.5, 0.5], so we slice from -0.4 to 0.4 (80%)
        half_range = 0.5 * range_fraction
        positions = np.linspace(-half_range, half_range, n_slices)
        
        slices = []
        for pos in positions:
            origin = plane_normal * pos
            section = self.generate_section(mesh, plane_normal, origin)
            slices.append(section)
        
        return slices
    
    def generate_as_array(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> np.ndarray:
        """
        Generate all sections and stack into a single array.
        
        Args:
            mesh: Normalized mesh
            
        Returns:
            Array of shape (3, H, W) with sections in SECTION_NAMES order
        """
        sections = self.generate_all_sections(mesh)
        return np.stack([sections[name] for name in SECTION_NAMES], axis=0)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def generate_sections(
    mesh: 'trimesh.Trimesh',
    resolution: int = 256
) -> Dict[str, np.ndarray]:
    """
    Convenience function to generate all cross-sections.
    
    Args:
        mesh: Normalized mesh
        resolution: Output resolution
        
    Returns:
        Dictionary of section images
    """
    generator = SectionGenerator(resolution=resolution)
    return generator.generate_all_sections(mesh)


def generate_section_from_voxels(
    voxels: np.ndarray,
    plane_axis: int = 2,
    slice_position: Optional[int] = None,
    resolution: int = 128
) -> np.ndarray:
    """
    Generate a cross-section image from a voxel grid.
    
    This extracts a single slice from the voxel grid, which is useful
    for validation or when perfect alignment with voxels is required.
    
    Args:
        voxels: 3D voxel grid of shape (D, D, D)
        plane_axis: Axis perpendicular to the slice (0=X, 1=Y, 2=Z)
        slice_position: Position along the axis (default: center)
        resolution: Output image resolution
        
    Returns:
        Binary section image
    """
    from PIL import Image
    
    voxel_res = voxels.shape[plane_axis]
    
    if slice_position is None:
        slice_position = voxel_res // 2
    
    # Extract slice
    if plane_axis == 0:
        section = voxels[slice_position, :, :]
    elif plane_axis == 1:
        section = voxels[:, slice_position, :]
    else:  # plane_axis == 2
        section = voxels[:, :, slice_position]
    
    # Binarize
    section = (section > 0.5).astype(np.uint8) * 255
    
    # Resize to target resolution
    img = Image.fromarray(section, mode='L')
    img = img.resize((resolution, resolution), Image.NEAREST)
    
    return np.array(img)


def compute_cavity_ratio(
    silhouette: np.ndarray,
    section: np.ndarray
) -> float:
    """
    Compute the ratio of internal cavity area to silhouette area.
    
    This metric indicates how "hollow" an object is. A high ratio
    suggests the object has significant internal cavities that the
    Visual Hull cannot capture.
    
    Args:
        silhouette: Binary silhouette image
        section: Binary section image (from same viewing direction)
        
    Returns:
        Cavity ratio in [0, 1]. Higher = more hollow.
    """
    sil_area = (silhouette > 127).sum()
    sec_area = (section > 127).sum()
    
    if sil_area == 0:
        return 0.0
    
    # Cavity ratio = (silhouette_area - section_area) / silhouette_area
    # This represents the "missing" interior relative to the silhouette
    cavity = max(0, sil_area - sec_area)
    return float(cavity / sil_area)
