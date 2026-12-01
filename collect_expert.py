"""Collect forward closed-loop expert trajectories."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'expert_v3'),str(ROOT/'src')]
from collection import main
if __name__=='__main__': main(ROOT)
