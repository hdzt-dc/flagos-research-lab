"""Offline, native GPU round-trip. This is NOT a FlagGems or Triton benchmark."""
from pathlib import Path
import json, os, shutil, subprocess, sys, tempfile, time, zipfile
from environments import export_pack, restore, inspect_python, overlay, python_path

CHECK=r"""
import ctypes as c, json, sys
d=c.WinDLL('nvcuda.dll') if sys.platform=='win32' else c.CDLL('libcuda.so.1')
def call(name,*args):
    rc=getattr(d,name)(*args)
    if rc: raise RuntimeError(name+' failed: '+str(rc))
call('cuInit',0)
dev=c.c_int()
call('cuDeviceGet',c.byref(dev),0)
gpu=c.create_string_buffer(256)
call('cuDeviceGetName',gpu,len(gpu),dev)
ctx=c.c_void_p()
call('cuDevicePrimaryCtxRetain',c.byref(ctx),dev)
call('cuCtxSetCurrent',ctx)
p=c.c_uint64()
n=1024*1024
x=(c.c_uint8*n)()
y=(c.c_uint8*n)()
for i in range(256): x[i]=i
call('cuMemAlloc_v2',c.byref(p),c.c_size_t(n))
try:
    call('cuMemcpyHtoD_v2',p,x,c.c_size_t(n))
    call('cuMemcpyDtoH_v2',y,p,c.c_size_t(n))
    if bytes(x)!=bytes(y): raise ValueError('GPU round-trip mismatch')
    print(json.dumps(dict(gpu=gpu.value.decode(),bytes_checked=n,match=True)))
finally:
    call('cuMemFree_v2',p)
    call('cuCtxSetCurrent',None)
    call('cuDevicePrimaryCtxRelease_v2',dev)
"""

def smoke():
    if sys.platform!='win32': raise RuntimeError('Windows CPython self-test only')
    root=Path(sys.base_prefix)
    profile={'type':'Windows CUDA data transfer only','version':sys.version.split()[0]}
    def run(py):
        return json.loads(subprocess.check_output([str(py),'-I','-B','-c','import lab_cuda_check'],text=True,timeout=60))
    def timed(fn):
        t=time.perf_counter()
        value=fn()
        return round(time.perf_counter()-t,3),value
    report=dict(test='CUDA Driver API, not FlagGems',download_bytes=0,profile=profile)
    with tempfile.TemporaryDirectory(prefix='flagos-probe-',dir=Path.cwd()) as tmp:
        tmp=Path(tmp)
        def create():
            folder=tmp/'build'
            runtime=folder/'runtime'
            runtime.mkdir(parents=True)
            (folder/'bundle.json').write_text(json.dumps(profile))
            for file in [root/'python.exe',*root.glob('*.dll')]:
                shutil.copyfile(file,runtime/file.name)
            shutil.copytree(root/'DLLs',runtime/'DLLs',ignore=shutil.ignore_patterns('*.pdb','*.lib','__pycache__'))
            shutil.copytree(root/'Lib',runtime/'Lib',ignore=shutil.ignore_patterns('site-packages','__pycache__','test','idlelib','tkinter','ensurepip','turtledemo'))
            (runtime/'Lib/lab_cuda_check.py').write_text(CHECK)
            (runtime/('python%d%d._pth'%sys.version_info[:2])).write_text('Lib\nDLLs\n.\n')
            for part in ('env','source'): (folder/part).mkdir()
            (folder/'ready.json').write_text('{}')
            return export_pack(folder,tmp/'probe.tar')
        report['pack_s'],sha=timed(create)
        report['archive_bytes']=(tmp/'probe.tar').stat().st_size
        original=Path(sys.executable)
        info=inspect_python(original)
        if 'lab-cuda-check' in info['packages']: raise RuntimeError('Unexpected existing test package')
        wheel=tmp/'lab_cuda_check-1.0-py3-none-any.whl'
        with zipfile.ZipFile(wheel,'x') as z:
            md='lab_cuda_check-1.0.dist-info/'
            z.writestr('lab_cuda_check.py',CHECK)
            z.writestr(md+'METADATA','Metadata-Version: 2.1\nName: lab-cuda-check\nVersion: 1.0\n')
            z.writestr(md+'WHEEL','Wheel-Version: 1.0\nGenerator: lab\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
            z.writestr(md+'RECORD',''.join(f+',,\n' for f in z.namelist()+[md+'RECORD']))
        def standard():
            restore(tmp/'probe.tar',sha,tmp/'standard',profile)
            return tmp/'standard/runtime/python.exe'
        def repair():
            py=overlay(original,tmp/'repair',inspect_python(original))
            if 'lab-cuda-check' not in inspect_python(py)['packages']:
                subprocess.run([str(py),'-I','-B','-m','pip','--isolated','install','--no-index','--no-cache-dir','--no-deps','--disable-pip-version-check','--quiet',str(wheel)],check=True)
            if inspect_python(py)['packages'].get('lab-cuda-check')!='1.0': raise ValueError('Dependency not loaded')
            return py
        for mode,fn in [('standard',standard),('repair',repair)]:
            elapsed,py=timed(fn)
            cold,result=timed(lambda:run(py))
            warm=[]
            for _ in range(3):
                t,repeat=timed(lambda:run(py))
                if repeat!=result: raise RuntimeError('Inconsistent GPU results')
                warm.append(t)
            report[mode]=dict(prepare_s=elapsed,first_process_s=cold,repeat_process_s=warm,result=result)
        report['original_unchanged']=info==inspect_python(original)
        if not report['original_unchanged'] or report['standard']['result']!=report['repair']['result']:
            raise RuntimeError('Isolation or device check failed')
    report['temp_removed']=not tmp.exists()
    return report

if __name__=='__main__':
    print(json.dumps(smoke(),ensure_ascii=False,indent=2))
