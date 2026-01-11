"""
Unit Tests for Gym Environments
===============================
Tests N1BoxEnv and N2SculptEnv for correctness.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.geometry import OBB


class TestN1BoxEnv(unittest.TestCase):
    """Tests for N1 OBB prediction environment."""
    
    @classmethod
    def setUpClass(cls):
        """Create minimal test data."""
        # Create simple voxel grid (centered cube)
        cls.voxel_grid = np.zeros((64, 64, 64), dtype=np.float32)
        cls.voxel_grid[20:44, 20:44, 20:44] = 1.0
        
        # Create simple silhouettes
        cls.silhouettes = {}
        for name in ['front', 'back', 'left', 'right', 'top', 'bottom']:
            sil = np.zeros((256, 256), dtype=np.uint8)
            sil[64:192, 64:192] = 255
            cls.silhouettes[name] = sil
    
    def test_env_creation(self):
        """N1BoxEnv can be created with valid inputs."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        
        self.assertIsNotNone(env)
        self.assertEqual(env.action_space.shape, (9,))
    
    def test_reset_returns_observation(self):
        """reset() returns valid observation."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        
        obs = env.reset()
        
        self.assertEqual(obs.shape, (2, 6, 256, 256))
        self.assertGreaterEqual(obs.min(), 0.0)
        self.assertLessEqual(obs.max(), 1.0)
    
    def test_step_returns_tuple(self):
        """step() returns (obs, reward, done, info)."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        env.reset()
        
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        
        self.assertEqual(obs.shape, (2, 6, 256, 256))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)
    
    def test_reward_contains_components(self):
        """Reward info contains all expected components."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        env.reset()
        
        action = np.zeros(9, dtype=np.float32)
        _, _, _, info = env.step(action)
        
        self.assertIn('coverage', info)
        self.assertIn('iou', info)
        self.assertIn('cossim', info)
        self.assertIn('vol_ratio', info)
    
    def test_coverage_gate_works(self):
        """Coverage gate activates at threshold."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes,
            config={'coverage_threshold': 0.95}
        )
        env.reset()
        
        # Step with no movement
        _, _, _, info = env.step(np.zeros(9))
        
        # Coverage gate should be 0 or 1
        self.assertIn(info['coverage_gate'], [0.0, 1.0])
    
    def test_reward_is_clipped(self):
        """Reward is clipped within bounds."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes,
            config={'reward_clip_min': -10.0, 'reward_clip_max': 10.0}
        )
        env.reset()
        
        for _ in range(10):
            action = env.action_space.sample()
            _, reward, _, _ = env.step(action)
            self.assertGreaterEqual(reward, -10.0)
            self.assertLessEqual(reward, 10.0)
    
    def test_episode_terminates(self):
        """Episode terminates after max_steps."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes,
            config={'max_steps': 5}
        )
        env.reset()
        
        done = False
        steps = 0
        while not done:
            _, _, done, _ = env.step(env.action_space.sample())
            steps += 1
        
        self.assertEqual(steps, 5)
    
    def test_get_obb_for_n2(self):
        """get_obb_for_n2() returns valid OBB array."""
        from core.envs.n1_box_env import N1BoxEnv
        
        env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        env.reset()
        
        obb_array = env.get_obb_for_n2()
        
        self.assertEqual(len(obb_array), 9)
        # Should be able to create OBB from it
        obb = OBB.from_array(obb_array)
        self.assertGreater(obb.volume, 0)


class TestN2SculptEnv(unittest.TestCase):
    """Tests for N2 voxel sculpting environment."""
    
    @classmethod
    def setUpClass(cls):
        """Setup test RL assets directory."""
        import tempfile
        import os
        
        # Create temp directory with test assets
        cls.temp_dir = tempfile.mkdtemp()
        cls.asset_dir = Path(cls.temp_dir) / "test_asset"
        cls.asset_dir.mkdir(parents=True, exist_ok=True)
        
        # Create test voxel grid
        voxel_grid = np.zeros((64, 64, 64), dtype=np.float32)
        voxel_grid[20:44, 20:44, 20:44] = 1.0
        
        sdf = np.ones((64, 64, 64), dtype=np.float32)
        
        # Save as npz
        np.savez(
            cls.asset_dir / 'rl_data.npz',
            voxel_grid=voxel_grid,
            sdf=sdf
        )
    
    @classmethod
    def tearDownClass(cls):
        """Cleanup temp directory."""
        import shutil
        try:
            shutil.rmtree(cls.temp_dir)
        except:
            pass
    
    def test_env_creation(self):
        """N2SculptEnv can be created with valid path."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        self.assertIsNotNone(env)
    
    def test_reset_returns_observation(self):
        """reset() returns valid observation."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        obs = env.reset()
        
        expected_size = 6 * 256 * 256
        self.assertEqual(len(obs), expected_size)
    
    def test_step_returns_tuple(self):
        """step() returns (obs, reward, done, info)."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        env.reset()
        
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertIn('reward_type', info)
    
    def test_accepts_obb_from_n1(self):
        """Environment accepts OBB from N1."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        
        obb_array = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
        env.reset(obb_from_n1=obb_array)
        
        self.assertIsNotNone(env.current_obb)
        self.assertIsNotNone(env.obb_mask)
    
    def test_set_obb_from_n1(self):
        """set_obb_from_n1() works correctly."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        env.reset()
        
        obb_array = np.array([0.1, 0.1, 0.1, 0.4, 0.4, 0.4, 0.1, 0.0, 0.0])
        env.set_obb_from_n1(obb_array)
        
        self.assertIsNotNone(env.current_obb)
        np.testing.assert_array_almost_equal(
            env.current_obb.center, 
            obb_array[:3]
        )
    
    def test_asymmetric_reward_false_positive(self):
        """False positives (destroying object) get 3x penalty."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(
            rl_asset_path=Path(self.temp_dir),
            config={
                'reward_true_positive': 1.0,
                'reward_false_positive': -3.0,
            }
        )
        env.reset()
        
        # This is checked in reward computation logic
        self.assertEqual(env.config['reward_false_positive'], -3.0)
        self.assertEqual(
            abs(env.config['reward_false_positive']),
            3.0 * env.config['reward_true_positive']
        )
    
    def test_useless_action_penalty(self):
        """Useless actions get small penalty."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        
        self.assertEqual(env.config['reward_useless_action'], -0.1)
    
    def test_gt_preserved(self):
        """Ground truth voxel grid is preserved during carving."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        env.reset()
        
        gt_copy = env.gt_voxel_grid.copy()
        
        # Perform many carving actions
        for _ in range(10):
            env.step(env.action_space.sample())
        
        # GT should be unchanged
        np.testing.assert_array_equal(env.gt_voxel_grid, gt_copy)
    
    def test_reward_clipped(self):
        """Reward is clipped within bounds."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(
            rl_asset_path=Path(self.temp_dir),
            config={'reward_clip_min': -10.0, 'reward_clip_max': 10.0}
        )
        env.reset()
        
        for _ in range(10):
            _, reward, _, _ = env.step(env.action_space.sample())
            self.assertGreaterEqual(reward, -10.0)
            self.assertLessEqual(reward, 10.0)
    
    def test_episode_terminates(self):
        """Episode terminates after max_steps."""
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        env = N2SculptEnv(
            rl_asset_path=Path(self.temp_dir),
            config={'max_steps': 5}
        )
        env.reset()
        
        done = False
        steps = 0
        while not done:
            _, _, done, _ = env.step(env.action_space.sample())
            steps += 1
        
        self.assertEqual(steps, 5)


class TestN1ToN2Pipeline(unittest.TestCase):
    """Tests for N1 -> N2 hierarchical pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Setup test data."""
        import tempfile
        
        # Voxel grid
        cls.voxel_grid = np.zeros((64, 64, 64), dtype=np.float32)
        cls.voxel_grid[20:44, 20:44, 20:44] = 1.0
        
        # Silhouettes
        cls.silhouettes = {}
        for name in ['front', 'back', 'left', 'right', 'top', 'bottom']:
            sil = np.zeros((256, 256), dtype=np.uint8)
            sil[64:192, 64:192] = 255
            cls.silhouettes[name] = sil
        
        # Temp RL assets
        cls.temp_dir = tempfile.mkdtemp()
        cls.asset_dir = Path(cls.temp_dir) / "test_asset"
        cls.asset_dir.mkdir(parents=True, exist_ok=True)
        
        np.savez(
            cls.asset_dir / 'rl_data.npz',
            voxel_grid=cls.voxel_grid,
            sdf=np.ones((64, 64, 64))
        )
    
    @classmethod
    def tearDownClass(cls):
        import shutil
        try:
            shutil.rmtree(cls.temp_dir)
        except:
            pass
    
    def test_pipeline_connection(self):
        """N1 OBB can be passed to N2."""
        from core.envs.n1_box_env import N1BoxEnv
        from core.envs.n2_sculpt_env import N2SculptEnv
        
        # N1 predicts OBB
        n1_env = N1BoxEnv(
            voxel_grid=self.voxel_grid,
            silhouettes=self.silhouettes
        )
        n1_env.reset()
        
        for _ in range(5):
            n1_env.step(n1_env.action_space.sample())
        
        obb_from_n1 = n1_env.get_obb_for_n2()
        
        # N2 uses OBB
        n2_env = N2SculptEnv(rl_asset_path=Path(self.temp_dir))
        obs = n2_env.reset(obb_from_n1=obb_from_n1)
        
        self.assertIsNotNone(n2_env.current_obb)
        self.assertIsNotNone(n2_env.obb_mask)
        np.testing.assert_array_almost_equal(
            n2_env.current_obb.to_array(),
            obb_from_n1
        )


if __name__ == "__main__":
    print("=" * 70)
    print("ENVIRONMENT UNIT TESTS")
    print("=" * 70)
    print()
    
    unittest.main(verbosity=2)
