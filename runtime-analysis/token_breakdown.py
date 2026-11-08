"""CLI: per-token kernel breakdown of an nsys cuda_gpu_trace CSV (thorbench.analysis.token_summary)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thorbench.analysis import token_steps, token_summary  # noqa: E402,F401

if __name__ == "__main__":
    print(json.dumps(token_summary(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]), indent=1))
