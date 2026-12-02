"""Compatibility alias for tools/quantization_sweep.py."""
from tools.quantization_sweep import main
import sys

if __name__ == "__main__":
    sys.exit(main())
