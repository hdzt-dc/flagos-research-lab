import sys,json,statistics,platform,os
from pathlib import Path
import torch,triton,flag_blas
if os.environ.get('LAB_COMMIT'):
    import latest
    latest.verify(flag_blas)
from flag_blas.ops.level1.axpy import saxpy,daxpy

out=Path(sys.argv[1])
dtype_choice=sys.argv[2] if len(sys.argv)>2 else 'all'
shape_choice=sys.argv[3] if len(sys.argv)>3 else 'all' 
print('FlagBLAS loaded:',flag_blas.__file__,flush=True)
torch.manual_seed(42)
meta=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,torch_cuda=torch.version.cuda,
          triton=triton.__version__,flag_blas=os.environ.get('LAB_COMMIT') or '33195309435dbf73933c4f25553a5c498c2e4629',
          python=platform.python_version(),seed=42,operation='AXPY alpha=0.5 stride=1 vs torch.add_',
          warmup=10,samples=31,trials=5)
if os.environ.get('LAB_AXPY_IMPORT_PATCH'):
    meta['operation']+=' / '+os.environ['LAB_AXPY_IMPORT_PATCH']
meta['loaded_commit']=os.environ.get('LAB_COMMIT')
(out/'environment.json').write_text(json.dumps(meta))
rows=[]
def measure(fn):
    times=[]
    for i in range(41):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        y.copy_(original)
        start.record()
        fn()
        end.record()
        end.synchronize()
        if i>=10: times.append(start.elapsed_time(end))
    return statistics.median(times)

with torch.inference_mode():
    for dtype,impl in [(torch.float32,saxpy),(torch.float64,daxpy)]:
        if dtype_choice not in ('all',str(dtype).split('.')[-1]): continue
        for i,n in enumerate((32768,1048576,16777216)):
            if shape_choice not in ('all',str(i)): continue
            torch.cuda.manual_seed_all(42)
            x=torch.randn(n,device='cuda',dtype=dtype)
            original=torch.randn_like(x)
            y=original.clone()
            def native(): y.add_(x,alpha=0.5)
            def candidate(): impl(n,0.5,x,1,y,1)
            expected=original.clone().add_(x,alpha=0.5)
            candidate()
            torch.testing.assert_close(y,expected)
            err=(y-expected).abs().max().item()
            a,b=[],[]
            for t in range(5):
                for fn,series in [(native,a),(candidate,b)][::1 if t%2==0 else -1]:
                    series.append(measure(fn))
                    torch.testing.assert_close(y,expected)
            p,q=map(statistics.median,(a,b))
            rows.append(dict(dtype=str(dtype),rows=1,columns=n,correct=True,max_absolute_error=err,
                             pytorch_ms=p,flagblas_ms=q,speedup=p/q,pytorch_trials_ms=a,flagblas_trials_ms=b))
            print(rows[-1])
(out/'rows.json').write_text(json.dumps(rows))
