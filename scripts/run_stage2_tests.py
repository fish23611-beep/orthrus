#!/usr/bin/env python3
"""Run selected tests in a label-free worktree; config resolution uses no labels."""
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import pytest
with patch('config._resolve_ground_truth_dir',return_value='/tmp/stage2_unused_labels/'):
    code=pytest.main(sys.argv[1:])
raise SystemExit(code)
