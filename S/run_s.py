"""Evaluate this letter with the shared action expert."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_v3"))
from benchmark_full import main

if __name__ == "__main__":
    sys.argv.extend(["--shapes", "S"])
    main()
