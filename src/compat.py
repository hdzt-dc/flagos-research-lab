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


PATCH='skip-hopper-gemm-v1'
REV='ac2db173595827a4d2feeb95b1e4b3dec7418ea3'
INIT='src/flag_blas/runtime/backend/_nvidia/ops/__init__.py'

INIT_HASH='9f473c7ae8bc89c32feab0fc8fb23504e935933be6542ac495c4209ac1b0cdee'

CAP='12.0'
TASKS=('run','prepare')

def known_import_failure(identity, phase, error):
    return (phase=='validate' and identity.get('operation')=='axpy'
            and identity.get('task') in TASKS and identity.get('source')=='上游提交'
            and identity.get('commit')==REV and identity.get('requested_patch')=='none'
            and identity.get('applied_patch')=='none'
            and str(error).strip().endswith("RuntimeError: Import vendor extra lib failed: 'dgemm_hopper'"))

def apply_online(src,revision,cap):
    from hashlib import sha256
    import difflib
    path=src/INIT
    old=path.read_bytes()
    before=sha256(old).hexdigest()
    if (revision!=REV or cap!=CAP or
            before!=INIT_HASH):
        raise ValueError('兼容模式仅支持 SM 12.0 和已核验的 FlagBLAS ac2db1735958 源码')
    isolate_axpy(src)
    new=path.read_bytes()
    if old==new:raise ValueError('兼容补丁未生效')
    diff=''.join(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),INIT,INIT))
    return dict(patch=PATCH,applied_patch=PATCH,before=before,after=sha256(new).hexdigest(),
                patch_sha256=sha256(diff.encode()).hexdigest(),diff=diff)
