"""Build the optional count kernel locally with a GCC-compatible C compiler."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / ("_counts.dll" if sys.platform == "win32" else "_counts.so")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="gcc" if sys.platform == "win32" else "cc")
    args = parser.parse_args()
    cmd = [args.cc, "-O3", "-std=c99", "-shared"]
    if sys.platform != "win32":
        cmd.append("-fPIC")
    subprocess.run([*cmd, str(ROOT / "counts.c"), "-o", str(LIBRARY)], check=True, cwd=ROOT)
    print(LIBRARY.name)


if __name__ == "__main__":
    main()
