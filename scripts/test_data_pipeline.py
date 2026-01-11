"""
Test script for the data generation pipeline.

Validates that all components work correctly together.

Usage:
    python scripts/test_data_pipeline.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    from src.data.generation import (
        MeshProcessor,
        SilhouetteRenderer,
        SectionGenerator,
        Voxelizer,
        DatasetGenerator,
        GenerationConfig,
        VIEW_CONFIG,
        SECTION_CONFIG,
    )
    
    from src.data import (
        TAWRADataset,
        VIEW_NAMES,
        SECTION_NAMES,
    )
    
    print("  ✓ All imports successful")
    return True


def test_configuration():
    """Test configuration classes."""
    print("Testing configuration...")
    
    from src.data.generation import GenerationConfig
    
    config = GenerationConfig(
        image_resolution=128,
        voxel_resolution=32,
        generate_sections=True,
    )
    
    assert config.image_resolution == 128
    assert config.voxel_resolution == 32
    assert config.generate_sections is True
    assert 'front' in config.silhouette_views
    assert 'section_xy' in config.section_views
    
    print("  ✓ Configuration tests passed")
    return True


def test_view_configs():
    """Test view configuration dictionaries."""
    print("Testing view configurations...")
    
    from src.data.generation import VIEW_CONFIG, SECTION_CONFIG
    import numpy as np
    
    # Check silhouette views
    expected_views = ['front', 'back', 'left', 'right', 'top', 'bottom']
    for view in expected_views:
        assert view in VIEW_CONFIG, f"Missing view: {view}"
        config = VIEW_CONFIG[view]
        assert 'camera_dir' in config
        assert 'up_vector' in config
        assert config['camera_dir'].shape == (3,)
    
    # Check section configs
    expected_sections = ['section_xy', 'section_xz', 'section_yz']
    for section in expected_sections:
        assert section in SECTION_CONFIG, f"Missing section: {section}"
        config = SECTION_CONFIG[section]
        assert 'plane_normal' in config
        assert config['plane_normal'].shape == (3,)
    
    print("  ✓ View configuration tests passed")
    return True


def test_renderer_initialization():
    """Test renderer initialization without mesh."""
    print("Testing renderer initialization...")
    
    from src.data.generation import SilhouetteRenderer, SectionGenerator, Voxelizer
    
    # Test silhouette renderer
    renderer = SilhouetteRenderer(resolution=128)
    assert renderer.resolution == 128
    assert renderer.n_rays == 128 * 128
    
    # Test section generator
    section_gen = SectionGenerator(resolution=128)
    assert section_gen.resolution == 128
    
    # Test voxelizer
    voxelizer = Voxelizer(resolution=32)
    assert voxelizer.resolution == 32
    
    print("  ✓ Renderer initialization tests passed")
    return True


def test_dataset_loader():
    """Test dataset loader configuration."""
    print("Testing dataset loader...")
    
    from src.data import TAWRADataset, VIEW_NAMES, SECTION_NAMES
    
    # Check view names
    assert len(VIEW_NAMES) == 6
    assert 'front' in VIEW_NAMES
    assert 'back' in VIEW_NAMES
    
    # Check section names
    assert len(SECTION_NAMES) == 3
    assert 'section_xy' in SECTION_NAMES
    
    print("  ✓ Dataset loader tests passed")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("TAWRA Data Pipeline Test Suite")
    print("=" * 60)
    print()
    
    tests = [
        test_imports,
        test_configuration,
        test_view_configs,
        test_renderer_initialization,
        test_dataset_loader,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed}/{len(tests)} tests passed")
    
    if failed > 0:
        print(f"         {failed} tests FAILED")
        sys.exit(1)
    else:
        print("All tests passed! ✓")
        sys.exit(0)


if __name__ == "__main__":
    main()
