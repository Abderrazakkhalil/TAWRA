"""
Unit Tests for Geometry Core
============================
CRITICAL: These tests validate the mathematical foundation of the entire pipeline.
ALL tests must pass before training.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.core.geometry import (
    OBB,
    euler_to_rotation_matrix,
    rotation_matrix_to_euler,
    is_rotation_matrix,
    obb_to_voxel_grid_vectorized,
    compute_iou_voxel,
    compute_iou_obb,
    compute_coverage,
    compute_principal_direction,
    compute_obb_principal_direction,
    compute_cosine_similarity,
    compute_volume_ratio,
    validate_obb,
    validate_voxel_grid,
)


class TestOBBDataStructure(unittest.TestCase):
    """Tests for OBB data structure."""
    
    def test_obb_creation(self):
        """OBB can be created with valid parameters."""
        obb = OBB(
            center=np.array([0.0, 0.0, 0.0]),
            dimensions=np.array([0.5, 0.3, 0.2]),
            rotation=np.array([0.0, 0.0, 0.0])
        )
        self.assertEqual(obb.center.shape, (3,))
        self.assertEqual(obb.dimensions.shape, (3,))
        self.assertEqual(obb.rotation.shape, (3,))
    
    def test_obb_volume_positive(self):
        """OBB volume is always positive for valid dimensions."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.5, 0.3, 0.2]),
            rotation=np.zeros(3)
        )
        self.assertGreater(obb.volume, 0)
        self.assertAlmostEqual(obb.volume, 0.5 * 0.3 * 0.2, places=6)
    
    def test_obb_to_array(self):
        """OBB can be converted to flat array."""
        obb = OBB(
            center=np.array([0.1, 0.2, 0.3]),
            dimensions=np.array([0.5, 0.3, 0.2]),
            rotation=np.array([0.1, 0.2, 0.3])
        )
        arr = obb.to_array()
        self.assertEqual(len(arr), 9)
    
    def test_obb_from_array(self):
        """OBB can be created from flat array."""
        arr = np.array([0.1, 0.2, 0.3, 0.5, 0.3, 0.2, 0.1, 0.2, 0.3])
        obb = OBB.from_array(arr)
        np.testing.assert_array_almost_equal(obb.center, arr[:3])
        np.testing.assert_array_almost_equal(obb.dimensions, arr[3:6])
        np.testing.assert_array_almost_equal(obb.rotation, arr[6:9])
    
    def test_obb_roundtrip(self):
        """OBB to_array/from_array roundtrip preserves data."""
        original = OBB(
            center=np.array([0.1, -0.2, 0.3]),
            dimensions=np.array([0.5, 0.3, 0.2]),
            rotation=np.array([0.1, -0.2, 0.3])
        )
        reconstructed = OBB.from_array(original.to_array())
        np.testing.assert_array_almost_equal(original.center, reconstructed.center)
        np.testing.assert_array_almost_equal(original.dimensions, reconstructed.dimensions)
        np.testing.assert_array_almost_equal(original.rotation, reconstructed.rotation)


class TestRotationMathematics(unittest.TestCase):
    """Tests for rotation matrix operations."""
    
    def test_identity_rotation(self):
        """Zero Euler angles produce identity matrix."""
        R = euler_to_rotation_matrix(np.zeros(3))
        np.testing.assert_array_almost_equal(R, np.eye(3), decimal=6)
    
    def test_rotation_matrix_is_orthogonal(self):
        """Generated rotation matrices are orthogonal."""
        for _ in range(10):
            angles = np.random.uniform(-np.pi, np.pi, 3)
            R = euler_to_rotation_matrix(angles)
            self.assertTrue(is_rotation_matrix(R), f"Failed for angles {angles}")
    
    def test_rotation_determinant_is_one(self):
        """Rotation matrices have determinant = 1."""
        for _ in range(10):
            angles = np.random.uniform(-np.pi, np.pi, 3)
            R = euler_to_rotation_matrix(angles)
            det = np.linalg.det(R)
            self.assertAlmostEqual(det, 1.0, places=5)
    
    def test_euler_roundtrip(self):
        """Euler to matrix to Euler roundtrip (approximate)."""
        # Note: Euler angles have gimbal lock, so this is approximate
        angles = np.array([0.1, 0.2, 0.3])
        R = euler_to_rotation_matrix(angles)
        recovered = rotation_matrix_to_euler(R)
        R_recovered = euler_to_rotation_matrix(recovered)
        np.testing.assert_array_almost_equal(R, R_recovered, decimal=5)
    
    def test_x_rotation_90_degrees(self):
        """90 degree X rotation works correctly."""
        R = euler_to_rotation_matrix(np.array([np.pi/2, 0, 0]))
        # Z axis should become -Y axis
        z_axis = np.array([0, 0, 1])
        rotated = R @ z_axis
        expected = np.array([0, -1, 0])
        np.testing.assert_array_almost_equal(rotated, expected, decimal=5)


class TestVoxelization(unittest.TestCase):
    """Tests for OBB to voxel grid conversion."""
    
    def test_unit_cube_centered(self):
        """Centered unit cube produces voxels in center."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.5, 0.5, 0.5]),
            rotation=np.zeros(3)
        )
        grid = obb_to_voxel_grid_vectorized(obb, resolution=16)
        
        # Should have voxels in the center
        center_region = grid[4:12, 4:12, 4:12]
        self.assertGreater(center_region.sum(), 0)
    
    def test_voxel_grid_binary(self):
        """Voxel grid contains only 0 and 1."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.3, 0.3]),
            rotation=np.random.uniform(-1, 1, 3)
        )
        grid = obb_to_voxel_grid_vectorized(obb, resolution=32)
        unique_vals = np.unique(grid)
        self.assertTrue(np.all((unique_vals >= 0) & (unique_vals <= 1)))
    
    def test_voxel_grid_non_empty(self):
        """Voxel grid is not empty for valid OBB."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.3, 0.3]),
            rotation=np.zeros(3)
        )
        grid = obb_to_voxel_grid_vectorized(obb, resolution=32)
        self.assertGreater(grid.sum(), 0)
    
    def test_rotation_changes_voxels(self):
        """Rotating OBB changes voxel positions."""
        obb_no_rot = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.4, 0.2, 0.1]),
            rotation=np.zeros(3)
        )
        obb_rotated = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.4, 0.2, 0.1]),
            rotation=np.array([0, 0, np.pi/4])  # 45 degree Z rotation
        )
        
        grid_no_rot = obb_to_voxel_grid_vectorized(obb_no_rot, resolution=32)
        grid_rotated = obb_to_voxel_grid_vectorized(obb_rotated, resolution=32)
        
        # Grids should be different
        difference = np.sum(np.abs(grid_no_rot - grid_rotated))
        self.assertGreater(difference, 0)


class TestIoUCalculation(unittest.TestCase):
    """Tests for IoU calculation."""
    
    def test_self_iou_is_one(self):
        """IoU of grid with itself is 1.0."""
        grid = np.random.randint(0, 2, (32, 32, 32)).astype(np.float32)
        iou = compute_iou_voxel(grid, grid)
        self.assertAlmostEqual(iou, 1.0, places=5)
    
    def test_disjoint_iou_is_zero(self):
        """IoU of disjoint grids is 0.0."""
        grid_a = np.zeros((32, 32, 32), dtype=np.float32)
        grid_b = np.zeros((32, 32, 32), dtype=np.float32)
        grid_a[:16, :, :] = 1.0
        grid_b[16:, :, :] = 1.0
        
        iou = compute_iou_voxel(grid_a, grid_b)
        self.assertAlmostEqual(iou, 0.0, places=5)
    
    def test_iou_in_range(self):
        """IoU is always in [0, 1]."""
        for _ in range(10):
            grid_a = np.random.randint(0, 2, (16, 16, 16)).astype(np.float32)
            grid_b = np.random.randint(0, 2, (16, 16, 16)).astype(np.float32)
            iou = compute_iou_voxel(grid_a, grid_b)
            self.assertGreaterEqual(iou, 0.0)
            self.assertLessEqual(iou, 1.0)
    
    def test_obb_self_iou_high(self):
        """OBB IoU with itself should be very high."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.4, 0.2]),
            rotation=np.array([0.1, 0.2, 0.3])
        )
        iou = compute_iou_obb(obb, obb, resolution=32)
        self.assertGreater(iou, 0.99)


class TestCoverage(unittest.TestCase):
    """Tests for coverage calculation."""
    
    def test_full_coverage(self):
        """Coverage is 1.0 when OBB fully contains object."""
        object_grid = np.zeros((32, 32, 32), dtype=np.float32)
        object_grid[12:20, 12:20, 12:20] = 1.0  # Small object in center
        
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.9, 0.9, 0.9]),  # Large box
            rotation=np.zeros(3)
        )
        
        coverage = compute_coverage(obb, object_grid, resolution=32)
        self.assertGreater(coverage, 0.95)
    
    def test_partial_coverage(self):
        """Coverage is partial when OBB doesn't fully contain object."""
        object_grid = np.zeros((32, 32, 32), dtype=np.float32)
        object_grid[:, :, :] = 1.0  # Object fills entire space
        
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.3, 0.3]),  # Small box
            rotation=np.zeros(3)
        )
        
        coverage = compute_coverage(obb, object_grid, resolution=32)
        self.assertLess(coverage, 0.5)
        self.assertGreater(coverage, 0.0)
    
    def test_coverage_in_range(self):
        """Coverage is always in [0, 1]."""
        for _ in range(10):
            object_grid = np.random.randint(0, 2, (16, 16, 16)).astype(np.float32)
            obb = OBB(
                center=np.random.uniform(-0.3, 0.3, 3),
                dimensions=np.random.uniform(0.1, 0.5, 3),
                rotation=np.random.uniform(-1, 1, 3)
            )
            coverage = compute_coverage(obb, object_grid, resolution=16)
            self.assertGreaterEqual(coverage, 0.0)
            self.assertLessEqual(coverage, 1.0)


class TestDirectionSimilarity(unittest.TestCase):
    """Tests for direction and cosine similarity."""
    
    def test_same_direction_similarity_one(self):
        """Same direction has similarity 1.0."""
        v = np.array([1.0, 0.0, 0.0])
        sim = compute_cosine_similarity(v, v)
        self.assertAlmostEqual(sim, 1.0, places=5)
    
    def test_opposite_direction_similarity_one(self):
        """Opposite direction has similarity 1.0 (absolute value)."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([-1.0, 0.0, 0.0])
        sim = compute_cosine_similarity(v1, v2)
        self.assertAlmostEqual(sim, 1.0, places=5)
    
    def test_perpendicular_similarity_zero(self):
        """Perpendicular directions have similarity 0.0."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        sim = compute_cosine_similarity(v1, v2)
        self.assertAlmostEqual(sim, 0.0, places=5)
    
    def test_similarity_in_range(self):
        """Similarity is always in [0, 1]."""
        for _ in range(10):
            v1 = np.random.randn(3)
            v2 = np.random.randn(3)
            sim = compute_cosine_similarity(v1, v2)
            self.assertGreaterEqual(sim, 0.0)
            self.assertLessEqual(sim, 1.0)
    
    def test_principal_direction_normalized(self):
        """Principal direction is normalized."""
        grid = np.random.randint(0, 2, (16, 16, 16)).astype(np.float32)
        if grid.sum() > 0:
            direction = compute_principal_direction(grid)
            norm = np.linalg.norm(direction)
            self.assertAlmostEqual(norm, 1.0, places=5)


class TestVolumeRatio(unittest.TestCase):
    """Tests for volume ratio calculation."""
    
    def test_volume_ratio_positive(self):
        """Volume ratio is always positive."""
        object_grid = np.random.randint(0, 2, (16, 16, 16)).astype(np.float32)
        if object_grid.sum() > 0:
            obb = OBB(
                center=np.zeros(3),
                dimensions=np.array([0.3, 0.3, 0.3]),
                rotation=np.zeros(3)
            )
            ratio = compute_volume_ratio(obb, object_grid)
            self.assertGreaterEqual(ratio, 0.0)
    
    def test_larger_obb_higher_ratio(self):
        """Larger OBB has higher volume ratio."""
        object_grid = np.zeros((32, 32, 32), dtype=np.float32)
        object_grid[10:22, 10:22, 10:22] = 1.0
        
        small_obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.2, 0.2, 0.2]),
            rotation=np.zeros(3)
        )
        large_obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.5, 0.5, 0.5]),
            rotation=np.zeros(3)
        )
        
        ratio_small = compute_volume_ratio(small_obb, object_grid)
        ratio_large = compute_volume_ratio(large_obb, object_grid)
        
        self.assertGreater(ratio_large, ratio_small)


class TestValidation(unittest.TestCase):
    """Tests for validation functions."""
    
    def test_valid_obb(self):
        """Valid OBB passes validation."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.3, 0.3]),
            rotation=np.zeros(3)
        )
        is_valid, msg = validate_obb(obb)
        self.assertTrue(is_valid)
    
    def test_invalid_obb_zero_dimension(self):
        """OBB with zero dimension fails validation."""
        obb = OBB(
            center=np.zeros(3),
            dimensions=np.array([0.3, 0.0, 0.3]),  # Zero height
            rotation=np.zeros(3)
        )
        is_valid, msg = validate_obb(obb)
        self.assertFalse(is_valid)
    
    def test_valid_voxel_grid(self):
        """Valid voxel grid passes validation."""
        grid = np.random.randint(0, 2, (32, 32, 32)).astype(np.float32)
        is_valid, msg = validate_voxel_grid(grid)
        self.assertTrue(is_valid)
    
    def test_invalid_voxel_grid_2d(self):
        """2D array fails voxel grid validation."""
        grid = np.zeros((32, 32), dtype=np.float32)
        is_valid, msg = validate_voxel_grid(grid)
        self.assertFalse(is_valid)


if __name__ == "__main__":
    print("=" * 70)
    print("GEOMETRY CORE - UNIT TESTS")
    print("=" * 70)
    print()
    
    # Run with verbosity
    unittest.main(verbosity=2)
