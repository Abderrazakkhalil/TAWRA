#!/usr/bin/env python3
"""Quick diagnostic of project state."""

import sys
from pathlib import Path

project_root = Path(__file__).parent

print("TAWRA PROJECT DIAGNOSTICS")
print("=" * 70)
print()

# 1. Check structure
print("1. DIRECTORY STRUCTURE:")
required_dirs = [
    'core',
    'core/geometry',
    'core/envs',
    'data',
    'data/rl_assets',
    'scripts',
    'tests',
    'utils',
]

for d in required_dirs:
    path = project_root / d
    status = "✓" if path.exists() else "✗"
    print(f"  {status} {d}")

print()

# 2. Check key files
print("2. KEY FILES:")
key_files = [
    'README.md',
    'STRUCTURE.md',
    'requirements.txt',
    'configs/main.yaml',
    'core/__init__.py',
    'core/rewards.py',
]

for f in key_files:
    path = project_root / f
    status = "✓" if path.exists() else "✗"
    print(f"  {status} {f}")

print()

# 3. Check imports
print("3. CRITICAL IMPORTS:")
sys.path.insert(0, str(project_root))

imports_to_test = [
    ('numpy', 'NumPy'),
    ('torch', 'PyTorch'),
    ('trimesh', 'Trimesh'),
    ('PIL', 'Pillow'),
]

for module_name, display_name in imports_to_test:
    try:
        __import__(module_name)
        print(f"  ✓ {display_name}")
    except ImportError as e:
        print(f"  ✗ {display_name}: {e}")

print()

# 4. Check project modules
print("4. PROJECT MODULES:")
project_modules = [
    'core',
    'core.geometry',
    'core.envs',
    'utils',
]

for mod in project_modules:
    try:
        __import__(mod)
        print(f"  ✓ {mod}")
    except Exception as e:
        print(f"  ✗ {mod}: {e}")

print()

# 5. Check data
print("5. DATA:")
rl_assets = project_root / 'data' / 'rl_assets'
if rl_assets.exists():
    num_assets = len([d for d in rl_assets.iterdir() if d.is_dir()])
    print(f"  RL assets: {num_assets} assets")
    if num_assets == 0:
        print(f"  ⚠ No assets generated yet - run: python scripts/prepare_data.py")
else:
    print(f"  ✗ RL assets directory not found")

print()
print("=" * 70)
print("Run: python scripts/prepare_data.py --max 100")
print("Then: python scripts/step2_train_n1.py")
print()
