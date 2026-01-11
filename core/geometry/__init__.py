# Geometry submodule
"""
Geometry Module
===============
- projections.py: Differentiable 3D->2D projection engine
- visual_hull.py: Deterministic view intersection
- transformations.py: OBB utilities (rotation, translation, scale)
"""

from .projections import DifferentiableProjector, project_obb_to_silhouette
from .transformations import OBBTransform, euler_to_rotation_matrix
from .visual_hull import compute_visual_hull
