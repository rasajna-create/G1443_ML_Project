"""
Run in the SAME environment you trained in (so versions match the pickled models):

    python scripts/make_requirements.py

Writes requirements.txt with exact versions of the packages the pickles depend on
(numpy, pandas, scikit-learn, scipy, joblib) plus flask and gunicorn, and writes
.python-version with your local Python major.minor.

Why exact pins: joblib/pickle files are only guaranteed to load under the
scikit-learn (and numpy) version that created them.
"""

import os
import sys
from importlib.metadata import version

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINNED = ["numpy", "pandas", "scikit-learn", "scipy", "joblib"]

lines = [f"{p}=={version(p)}" for p in PINNED]
lines += ["flask>=3.0,<4", "gunicorn>=22.0"]

with open(os.path.join(ROOT, "requirements.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

with open(os.path.join(ROOT, ".python-version"), "w", encoding="utf-8") as fh:
    fh.write(f"{sys.version_info.major}.{sys.version_info.minor}\n")

print("requirements.txt:")
print("\n".join("  " + line for line in lines))
print(f".python-version: {sys.version_info.major}.{sys.version_info.minor}")
