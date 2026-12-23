
import csv
import importlib.metadata
import io
import json
import logging
import statistics
import sys
from pathlib import Path

import torch
import triton
import flag_gems
from triton.testing import do_bench

results = Path(sys.argv[1])
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
metadata = {
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton.__version__,
    "flag_gems": importlib.metadata.version("flag-gems"),
    "seed": 42,
    "warmup_ms": 25,
    "measurement_ms": 100,
    "trials": 5,
    "operation": "forward softmax, dim=-1, eager, GPU timing",
}
(results / "environment.json").write_text(json.dumps(metadata, indent=2))
print(json.dumps(metadata, indent=2))

rows = []
for dtype in (torch.float32, torch.float16):
    for shape in ((128, 256), (1024, 1024), (4096, 4096)):
        x = torch.randn(shape, dtype=dtype, device="cuda")
        def operation():
            return torch.nn.functional.softmax(x, dim=-1)

        with torch.inference_mode():
            expected = operation()
            # Confirm the Python Softmax implementation actually ran.
            logger = logging.getLogger("flag_gems.ops.softmax")
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            previous_level = logger.level
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
            try:
                with flag_gems.use_gems(include=["softmax"]):
                    actual = operation()
                    torch.cuda.synchronize()
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)
            if "GEMS SOFTMAX" not in stream.getvalue():
                raise RuntimeError("Could not verify FlagGems Softmax dispatch")
            torch.testing.assert_close(actual, expected)
            max_abs = (actual.float() - expected.float()).abs().max().item()
            native_ms, gems_ms = [], []
            def measure_native():
                return float(do_bench(operation, warmup=25, rep=100, return_mode="median"))
            def measure_gems():
                with flag_gems.use_gems(include=["softmax"]):
                    return float(do_bench(operation, warmup=25, rep=100, return_mode="median"))
            for trial in range(5):
                if trial % 2 == 0:
                    native_ms.append(measure_native())
                    gems_ms.append(measure_gems())
                else:
                    gems_ms.append(measure_gems())
                    native_ms.append(measure_native())
        base = statistics.median(native_ms)
        candidate = statistics.median(gems_ms)
        row = {
            "dtype": str(dtype),
            "rows": shape[0],
            "columns": shape[1],
            "correct": True,
            "max_absolute_error": max_abs,
            "pytorch_ms": base,
            "flaggems_ms": candidate,
            "speedup": base / candidate,
            "pytorch_trials_ms": json.dumps(native_ms),
            "flaggems_trials_ms": json.dumps(gems_ms),
        }
        rows.append(row)
        print(row, flush=True)

with (results / "softmax_results.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("Experiment complete:", results / "softmax_results.csv")