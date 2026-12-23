from pathlib import Path
def isolate_axpy(base):
    """Only for the pinned source archive on SM 12.0. Keep AXPY unchanged."""
    init=base/'src/flag_blas/runtime/backend/_nvidia/ops/__init__.py'
    text=init.read_text(encoding='utf8')
    prefix='from flag_blas.runtime.backend._nvidia.hopper.ops.'
    imports=[line for line in text.splitlines() if line.startswith(prefix)]
    exports='__all__ = ["sgemm", "hgemm", "bfgemm", "ctpmv"]'
    if imports!=[prefix+n+' import '+n for n in ('bfgemm','hgemm','sgemm')] or exports not in text:
        raise RuntimeError('Unexpected NVIDIA imports')
    new='\n'.join(line for line in text.splitlines() if not line.startswith(prefix))+'\n'
    new=new.replace(exports,'__all__ = ["ctpmv"]')
    compile(new,str(init),'exec')
    init.write_text(new,encoding='utf8')

