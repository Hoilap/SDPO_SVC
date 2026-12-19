"""Apply the existing FP32 prefix and full-spectrum analysis to one checkpoint."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "math_prefix99_controls_20261202"))
import measure

measure.ROOT = root
measure.main()
