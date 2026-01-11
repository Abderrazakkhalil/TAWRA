"""
Silhouette Renderer Module
==========================

Generates orthographic silhouettes from 3D meshes using ray casting.

Supports 6 canonical views:
- Front (+Z looking at -Z)
- Back (-Z looking at +Z)
- Left (-X looking at +X)
- Right (+X looking at -X)
- Top (+Y looking at -Y)
- Bottom (-Y looking at +Y)

The silhouettes are binary masks (0 = background, 255 = object).

Author: TAWRA Team
Date: January 2026
"""

import logging
from typing import Dict, Tuple, Optional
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
# VIEW CONFIGURATION
# =============================================================================

# Camera configurations for 6 orthographic views
# Format: (camera_direction, up_vector, flip_h, flip_v)
# - camera_direction: Direction the camera is looking FROM (toward origin)
# - up_vector: Camera up direction
# - flip_h/flip_v: Post-processing flips for consistent orientation

VIEW_CONFIG = {
    'front': {
        'camera_dir': np.array([0, 0, 1], dtype=np.float32),   # +Z
        'up_vector': np.array([0, 1, 0], dtype=np.float32),
        'flip_h': False,
        'flip_v': False,
        'project_axis': 2,  # For Visual Hull back-projection
    },
    'back': {
        'camera_dir': np.array([0, 0, -1], dtype=np.float32),  # -Z
        'up_vector': np.array([0, 1, 0], dtype=np.float32),
        'flip_h': True,  # Flip horizontal for consistency
        'flip_v': False,
        'project_axis': 2,
    },
    'left': {
        'camera_dir': np.array([-1, 0, 0], dtype=np.float32),  # -X
        'up_vector': np.array([0, 1, 0], dtype=np.float32),
        'flip_h': False,
        'flip_v': False,
        'project_axis': 0,
    },
    'right': {
        'camera_dir': np.array([1, 0, 0], dtype=np.float32),   # +X
        'up_vector': np.array([0, 1, 0], dtype=np.float32),
        'flip_h': True,
        'flip_v': False,
        'project_axis': 0,
    },
    'top': {
        'camera_dir': np.array([0, 1, 0], dtype=np.float32),   # +Y
        'up_vector': np.array([0, 0, -1], dtype=np.float32),
        'flip_h': False,
        'flip_v': False,
        'project_axis': 1,
    },
    'bottom': {
        'camera_dir': np.array([0, -1, 0], dtype=np.float32),  # -Y
        'up_vector': np.array([0, 0, 1], dtype=np.float32),
        'flip_h': False,
        'flip_v': True,  # Flip vertical for consistency
        'project_axis': 1,
    },
}

# Standard view order (consistent across codebase)
VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']


# =============================================================================
# SILHOUETTE RENDERER
# =============================================================================

class SilhouetteRenderer:
    """
    Generates orthographic silhouettes using ray casting.
    
    The renderer shoots parallel rays through a grid and marks hits on the mesh.
    This produces accurate binary silhouettes for any mesh geometry.
    
    Usage:
        renderer = SilhouetteRenderer(resolution=256)
        silhouettes = renderer.render_all_views(mesh)
        # silhouettes is Dict[str, np.ndarray] with shape (256, 256)
    """
    
    def __init__(
        self,
        resolution: int = 256,
        extent: float = 0.6,
        ray_distance: float = 1.5
    ):
        """
        Initialize the renderer.
        
        Args:
            resolution: Output image resolution (default 256x256)
            extent: Grid extent in normalized coordinates [-extent, extent]
            ray_distance: Distance from which rays originate
        """
        self.resolution = resolution
        self.extent = extent
        self.ray_distance = ray_distance
        
        # Pre-compute ray grid (shared across all views)
        self._setup_ray_grid()
    
    def _setup_ray_grid(self):
        """Pre-compute the 2D grid for ray origins."""
        t = np.linspace(-self.extent, self.extent, self.resolution)
        self.grid_x, self.grid_y = np.meshgrid(t, t)
        self.n_rays = self.resolution * self.resolution
    
    def render_view(
        self,
        mesh: 'trimesh.Trimesh',
        view_name: str
    ) -> np.ndarray:
        """
        Render a single orthographic view.
        
        Args:
            mesh: Normalized mesh (in [-0.5, 0.5]^3)
            view_name: One of VIEW_NAMES
            
        Returns:
            Binary silhouette image (H, W) with values 0 or 255
        """
        if view_name not in VIEW_CONFIG:
            raise ValueError(f"Unknown view: {view_name}. Must be one of {VIEW_NAMES}")
        
        config = VIEW_CONFIG[view_name]
        return self._render_from_direction(
            mesh,
            config['camera_dir'],
            config['up_vector'],
            config['flip_h'],
            config['flip_v']
        )
    
    def _render_from_direction(
        self,
        mesh: 'trimesh.Trimesh',
        camera_dir: np.ndarray,
        up_vector: np.ndarray,
        flip_h: bool = False,
        flip_v: bool = False
    ) -> np.ndarray:
        """
        Render silhouette from a specific camera direction.
        
        Args:
            mesh: Normalized mesh
            camera_dir: Direction camera looks FROM
            up_vector: Camera up direction
            flip_h: Flip horizontally after rendering
            flip_v: Flip vertically after rendering
            
        Returns:
            Binary silhouette (H, W) with values 0 or 255
        """
        # Normalize vectors
        cam_dir = camera_dir / np.linalg.norm(camera_dir)
        up = up_vector / np.linalg.norm(up_vector)
        
        # Compute orthonormal camera basis
        right = np.cross(cam_dir, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, cam_dir)
        up = up / np.linalg.norm(up)
        
        # Compute ray origins on plane perpendicular to camera direction
        ray_origins = (
            cam_dir * self.ray_distance +
            right[np.newaxis, :] * self.grid_x.flatten()[:, np.newaxis] +
            up[np.newaxis, :] * self.grid_y.flatten()[:, np.newaxis]
        )
        
        # All rays point toward origin
        ray_directions = np.tile(-cam_dir, (self.n_rays, 1))
        
        # Initialize empty silhouette
        silhouette = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        
        try:
            # Cast rays and find hits
            _, index_ray, _ = mesh.ray.intersects_location(
                ray_origins=ray_origins,
                ray_directions=ray_directions
            )
            
            if len(index_ray) > 0:
                # Mark hit pixels
                hit_rays = np.unique(index_ray)
                hit_y = hit_rays // self.resolution
                hit_x = hit_rays % self.resolution
                # Flip Y for image coordinates (top-down)
                hit_y = self.resolution - 1 - hit_y
                silhouette[hit_y, hit_x] = 255
                
        except Exception as e:
            # Fallback to projection-based rendering if ray casting fails
            logger.debug(f"Ray casting unavailable: {e}, using projection fallback")
            silhouette = self._render_projection_fallback(mesh, cam_dir, right, up)
        
        # Apply post-processing flips
        if flip_h:
            silhouette = np.flip(silhouette, axis=1)
        if flip_v:
            silhouette = np.flip(silhouette, axis=0)
        
        return np.ascontiguousarray(silhouette)
    
    def _render_projection_fallback(
        self,
        mesh: 'trimesh.Trimesh',
        cam_dir: np.ndarray,
        right: np.ndarray,
        up: np.ndarray
    ) -> np.ndarray:
        """
        Fallback rendering using triangle projection (no ray casting required).
        
        Projects mesh triangles onto the image plane and fills them to create
        the silhouette. Works without rtree dependency.
        
        Args:
            mesh: The mesh to render
            cam_dir: Camera direction (normalized)
            right: Camera right vector
            up: Camera up vector
            
        Returns:
            Binary silhouette image
        """
        from PIL import Image, ImageDraw
        
        # Create image
        img = Image.new('L', (self.resolution, self.resolution), 0)
        draw = ImageDraw.Draw(img)
        
        # Get mesh vertices and faces
        vertices = np.array(mesh.vertices)
        faces = np.array(mesh.faces)
        
        # Project vertices onto 2D camera plane
        # For each vertex, compute (u, v) coordinates
        u = np.dot(vertices, right)  # horizontal position
        v = np.dot(vertices, up)     # vertical position
        
        # Map to image coordinates
        # Mesh is normalized to [-0.5, 0.5], extent is typically 0.6
        scale = self.resolution / (2 * self.extent)
        offset = self.resolution / 2
        
        u_px = (u * scale + offset).astype(np.int32)
        v_px = (self.resolution - 1 - (v * scale + offset)).astype(np.int32)  # Flip Y
        
        # Draw each triangle
        for face in faces:
            pts = [(u_px[face[0]], v_px[face[0]]),
                   (u_px[face[1]], v_px[face[1]]),
                   (u_px[face[2]], v_px[face[2]])]
            draw.polygon(pts, fill=255)
        
        return np.array(img, dtype=np.uint8)
    
    def render_all_views(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> Dict[str, np.ndarray]:
        """
        Render all 6 canonical orthographic views.
        
        Args:
            mesh: Normalized mesh
            
        Returns:
            Dictionary mapping view names to silhouette images
        """
        silhouettes = {}
        
        for view_name in VIEW_NAMES:
            silhouettes[view_name] = self.render_view(mesh, view_name)
        
        return silhouettes
    
    def render_as_array(
        self,
        mesh: 'trimesh.Trimesh'
    ) -> np.ndarray:
        """
        Render all views and stack into a single array.
        
        Args:
            mesh: Normalized mesh
            
        Returns:
            Array of shape (6, H, W) with silhouettes in VIEW_NAMES order
        """
        silhouettes = self.render_all_views(mesh)
        return np.stack([silhouettes[name] for name in VIEW_NAMES], axis=0)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def render_silhouettes(
    mesh: 'trimesh.Trimesh',
    resolution: int = 256
) -> Dict[str, np.ndarray]:
    """
    Convenience function to render all silhouettes.
    
    Args:
        mesh: Normalized mesh
        resolution: Output resolution
        
    Returns:
        Dictionary of silhouettes
    """
    renderer = SilhouetteRenderer(resolution=resolution)
    return renderer.render_all_views(mesh)


def generate_silhouettes_from_voxels(
    voxels: np.ndarray,
    resolution: int = 128
) -> Dict[str, np.ndarray]:
    """
    Generate silhouettes from voxel grid via max projection.
    
    This is useful when perfect alignment with voxels is required
    (e.g., for Visual Hull validation).
    
    Args:
        voxels: 3D voxel grid of shape (D, D, D)
        resolution: Output image resolution
        
    Returns:
        Dictionary of silhouettes
    """
    from PIL import Image
    
    # View projections: (axis, flip_h, flip_v)
    view_projections = {
        'front':  (2, False, False),
        'back':   (2, True, False),
        'left':   (0, False, False),
        'right':  (0, True, False),
        'top':    (1, False, False),
        'bottom': (1, False, True),
    }
    
    silhouettes = {}
    
    for view_name, (axis, flip_h, flip_v) in view_projections.items():
        # Max projection along axis
        proj = voxels.max(axis=axis)
        
        # Apply flips
        if flip_h:
            proj = np.flip(proj, axis=1)
        if flip_v:
            proj = np.flip(proj, axis=0)
        
        # Binarize and convert to uint8
        proj_binary = (proj > 0.5).astype(np.uint8) * 255
        
        # Resize to target resolution
        img = Image.fromarray(proj_binary, mode='L')
        img = img.resize((resolution, resolution), Image.NEAREST)
        
        silhouettes[view_name] = np.array(img)
    
    return silhouettes
