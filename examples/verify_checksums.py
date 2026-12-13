"""Check every file of the dataset against SHA256SUMS.txt.

  python examples/verify_checksums.py <dataset root>
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import obstacleforce as of  # noqa: E402

if __name__ == "__main__":
    bad = of.Dataset(sys.argv[1]).verify()
    print("all files OK" if not bad else f"{len(bad)} files missing or different:\n" + "\n".join(bad[:50]))
    sys.exit(1 if bad else 0)
