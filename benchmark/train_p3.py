"""mjlab train entry point with the dataset tasks registered (see p3_tasks.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_tasks  # noqa: E402,F401  (registers P3-Tracking-Flat-<robot>)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
