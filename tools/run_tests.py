"""Run existing geometry, causality and GRU tests with no dataset access."""
import sys
import unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'trajectory_prediction')]
suite=unittest.defaultTestLoader.discover(str(root/'trajectory_prediction'),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
