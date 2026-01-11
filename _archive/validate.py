#!/usr/bin/env python3
"""Quick validation script."""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
result = subprocess.run([
    sys.executable,
    str(PROJECT_ROOT / 'scripts' / 'validate_all.py')
])
sys.exit(result.returncode)
