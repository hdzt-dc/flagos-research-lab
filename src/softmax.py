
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
import os
if os.environ.get('LAB_COMMIT'):
    import latest
    latest.verify(flag_gems)
from triton.testing import do_bench

results = Path(sys.argv[1])
op = sys.argv[2] if len(sys.argv)>2 else 'softmax'
import discovery, environments
catalog = json.loads((Path(__file__).parent/'catalog.json').read_text(encoding='utf8'))
catalog=discovery.attach(catalog,discovery.read_json(Path(__file__).parent/'seed.json',{}),environments.GEMS)
assert op in catalog and catalog[op]['library']=='FlagGems'
spec = catalog[op]
kernel = op
dtype_choice = sys.argv[3] if len(sys.argv)>3 else 'all'
shape_choice = sys.argv[4] if len(sys.argv)>4 else 'all'
function = getattr(torch,op) if spec.get('adapter')=='unary' else getattr(torch.nn.functional,op,None)
torch.set_float32_matmul_precision('highest')
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
metadata = {
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton.__version__,
    "flag_gems": os.environ.get("LAB_COMMIT") or importlib.metadata.version("flag-gems"),
    "seed": 42,
    "warmup_ms": 25,
    "measurement_ms": 100,
    "trials": 5,
    "operation": 'forward softmax, dim=-1, eager, GPU timing' if op=='softmax' else 'MM C=A@B, N=512, TF32 disabled, eager v1' if op=='mm' else 'forward '+op+', eager v1',
}
metadata['loaded_commit']=os.environ.get('LAB_COMMIT')
(results / "environment.json").write_text(json.dumps(metadata, indent=2))
print(json.dumps(metadata, indent=2))

rows = []
for dtype_name in spec['dtypes']:
    if dtype_choice not in ('all',dtype_name): continue
    dtype=getattr(torch,dtype_name)
    for i,shape in enumerate(spec['shapes']):
        if shape_choice not in ('all',str(i)): continue
        # Reset for each shape: a subset gets exactly the same tensor as a full run.
        torch.cuda.manual_seed_all(42)
        x = torch.randn(shape, dtype=dtype, device="cuda")
        weight = torch.randn((shape[1],512),dtype=dtype,device='cuda') if op=='mm' else None
        def operation():
            if op=='mm': return torch.mm(x,weight)
            if op=='softmax': return function(x,dim=-1)
            if op=='gelu': return function(x,approximate='none')
            return function(x)

        with torch.inference_mode():
            expected = operation()
            # Confirm the Python Softmax implementation actually ran.
            logger = logging.getLogger("flag_gems.ops."+kernel)
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            previous_level = logger.level
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
            try:
                with flag_gems.use_gems(include=[kernel]):
                    actual = operation()
                    torch.cuda.synchronize()
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)
            if not any(line.strip() in ("GEMS "+kernel.upper(),"GEMS "+kernel.upper()+" FORWARD") for line in stream.getvalue().splitlines()):
                raise RuntimeError("Could not verify FlagGems dispatch")
            torch.testing.assert_close(actual, expected)
            max_abs = (actual.float() - expected.float()).abs().max().item()
            native_ms, gems_ms = [], []
            def measure_native():
                return float(do_bench(operation, warmup=25, rep=100, return_mode="median"))
            def measure_gems():
                with flag_gems.use_gems(include=[kernel]):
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
