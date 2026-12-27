"""Two independent local runners. No system installs or changes to the original Python."""
from pathlib import Path
import hashlib, json, os, platform, shutil, subprocess, sys, tarfile, tempfile, zipfile
import urllib.request

GEMS='1e0c4401105fdc108f72fd0e7649819f2d94ca3706e61013af0da19df1ae23e1'
BLAS='33195309435dbf73933c4f25553a5c498c2e4629'
TORCH='2.10.0+cu128'
TRITON='3.6.0'
MODES=('standard','repair')
GB=1024**3

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else slow_hash(stream)

def slow_hash(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(2**20),b''): h.update(b)
    return h.hexdigest()

def restore(archive,expected,dest,profile):
    if not hasattr(tarfile,'data_filter'):
        raise RuntimeError('解包需要支持安全解压的 Python 3.10.12+ 或更新补丁版。')
    if len(expected)!=64 or digest(archive)!=expected:
        raise ValueError('环境包校验失败，未启动。请向发送者核对 SHA-256。')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder=Path(temp)/'bundle'
        with tarfile.open(archive,'r:') as tar:
            for item in tar:
                if not item.name.startswith('bundle/') and item.name!='bundle':
                    raise ValueError('Invalid archive root')
                if not (item.isdir() or item.isfile() or item.issym() or item.islnk()):
                    raise ValueError('Unsupported archive entry')
                tar.extract(item,temp,filter='data')
        if json.loads((folder/'bundle.json').read_text())!=profile:
            raise ValueError('标准包与系统、算子库或显卡配置不匹配。')
        if dest.exists(): raise FileExistsError('环境目录已存在')
        folder.rename(dest)

def profile_for(gems,compat):
    return dict(schema=1,os='linux-x86_64',python='3.12',torch=TORCH,triton=TRITON,
                library='FlagGems-5.4.0' if gems else 'FlagBLAS-'+BLAS,sm120=compat)

def key_for(gems,compat):
    return ('gems-540' if gems else 'blas-'+BLAS[:7]+('-sm120' if compat else ''))+'-cu128-r1'

def python_path(folder):
    return folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def source_python():
    explicit=os.environ.get('FLAGOS_LAB_PYTHON')
    if explicit: return Path(explicit).expanduser().absolute()
    previous=Path.home()/'flaggems-exp/.venv/bin/python'
    if previous.is_file(): return previous
    return Path(sys.executable)

PROBE="""import sys,sysconfig,json,importlib.metadata as m
versions={}
for d in m.distributions():
    if d.name: versions.setdefault(d.name.lower().replace('_','-'),d.version)
print(json.dumps(dict(python=sys.version.split()[0],paths=list(dict.fromkeys([sysconfig.get_path('purelib'),sysconfig.get_path('platlib')])),packages=versions)))"""

def inspect_python(py):
    out=subprocess.check_output([str(py),'-I','-B','-c',PROBE],text=True,timeout=25,stderr=subprocess.STDOUT)
    return json.loads(out.splitlines()[-1])

def overlay(source,folder,info):
    """Read the base's site-packages, but install only into an independent venv."""
    py=python_path(folder)
    if not py.exists():
        subprocess.run([str(source),'-I','-B','-m','venv','--without-pip',str(folder)],check=True,timeout=90)
    site=folder/('Lib/site-packages' if os.name=='nt' else 'lib/python'+'.'.join(info['python'].split('.')[:2])+'/site-packages')
    if not site.is_dir(): raise RuntimeError('独立环境目录不完整。')
    paths=info['paths']
    if any(not Path(x).is_absolute() or '\n' in x or '\r' in x for x in paths):
        raise ValueError('Invalid package location')
    (site/'lab-base.pth').write_text(''.join(x+'\n' for x in paths),encoding='utf8')
    return py

def requirements(gems):
    common={'torch':TORCH,'triton':TRITON,'numpy':'','pytest':''}
    if gems: return dict(common,**{'flag-gems':'5.4.0','pyyaml':'6.0.1','distro':'1.9.0','scipy':'','packaging':'','sqlalchemy':'','pandas':'2.3.3'})
    return dict(common,**{'flag-blas':'0.4.0.dev1','cupy-cuda12x':'','distro':'','scipy':'','gitpython':'','pybind11':'','pyyaml':'','sqlalchemy':''})

def live_deps(gems):
    deps=requirements(gems)
    deps.pop('flag-gems' if gems else 'flag-blas',None)
    for k in ('pyyaml','distro'):
        if k in deps:deps[k]=''
    return deps

def gaps(packages,req):
    return {k:v for k,v in req.items() if not packages.get(k) or v and packages[k]!=v}

def host_issues(card):
    issues=[]
    if platform.system()!='Linux' or platform.machine()!='x86_64':
        issues.append('算子实验需要 x86-64 Linux；Windows 请使用 WSL2 Ubuntu。当前仅能诊断和查看记录。')
    if not card: issues.append('未识别 NVIDIA GPU，请核对驱动和 nvidia-smi。')
    else:
        if int(card['driver'].split('.')[0])<570: issues.append('本工具要求驱动主版本至少 570。')
        if not 7.5<=float(card['cap'])<=12: issues.append('计算能力不在 7.5 至 12.0 的初筛范围。')
        if card['memory']<2048: issues.append('总显存不足 2 GiB。')
    if not (shutil.which('gcc') or shutil.which('cc')) and platform.system()=='Linux':
        issues.append('缺少 C 编译器，请先在 Linux 配置 gcc。')
    return issues

def online_key(gems):
    return ('online-'+('gems' if gems else 'blas')+'-cu128-v1')

def plan(home,gems,card,mode,live=False):
    if mode not in MODES: raise ValueError('Unknown environment mode')
    compat=False
    key=online_key(gems) if live else key_for(gems,compat)
    deps=requirements(gems)
    if live:deps=live_deps(gems)
    base=home/mode/key
    archive=home/'packs'/(key+'.tar')
    want=os.environ.get('FLAGOS_LAB_SHA256','').strip().lower()
    cached=(base/'ready.json').exists() and python_path(base/'env').is_file()
    problems=host_issues(card)
    details=[]
    from machine import storage
    disk=storage(home)
    free=(disk['usable'] if disk['usable'] is not None else disk['free'])/GB
    packages=[]
    if disk['usable'] is None:
        details.append('未定位 WSL 对应的 Windows 盘。首次下载前请在 Windows 上核对空间。')
    if platform.system()=='Linux' and free<1:
        problems.append('实验目录可用磁盘空间不足 1 GiB。')
    if mode=='standard':
        if cached: details.append('标准环境已缓存，启动前会重新验证。')
        elif archive.is_file() and len(want)==64:
            details.append('找到环境包，准备时将校验并离线解包。')
            if free<archive.stat().st_size/GB+1: problems.append('可用空间不足以解包。')
        else:
            details.append('尚无已授权的标准包。首次制包需联网下载数 GB；已有包请核对 SHA-256。')
            if archive.is_file(): problems.append('已发现环境包，需设置可信的 FLAGOS_LAB_SHA256 才能导入。')
            if not shutil.which('uv') and not (home/'bootstrap/bin/uv').is_file() and not (Path.home()/'flaggems-exp/bin/uv').is_file():
                details.append('首次制包需要 uv；未发现时会尝试在私有目录安装。')
            if free<12: problems.append('首次制包要求可用磁盘空间至少 12 GiB。')
    else:
        py=source_python()
        if not py.is_file(): problems.append('找不到指定解释器，请检查 FLAGOS_LAB_PYTHON。')
        else:
            try:
                info=inspect_python(python_path(base/'env') if cached else py)
                packages.append(dict(label='Python',installed=info['python'],need='3.12.x',ok=info['python'].startswith('3.12.')))
                details.append('Python '+info['python']+' · '+('已建补充目录' if cached else py.name))
                if platform.system()=='Linux' and not info['python'].startswith('3.12.'): problems.append('本版补齐模式需 Linux Python 3.12，请指定解释器或改选标准环境。')
                for pkg,version in deps.items():
                    got=info['packages'].get(pkg)
                    packages.append(dict(label=pkg,installed=got,need=version or '兼容版本',ok=bool(got and (not version or version==got))))
                    details.append(pkg+'：'+('缺失' if not got else got)+(' → '+version if version and got!=version else ''))
                if not live and not (base/'source').is_dir():
                    details.append('尚需固定版本源码：优先核验本机压缩包，否则从 GitHub 下载。')
                if free<1: problems.append('剩余空间不足 1 GiB。')
            except Exception as e: problems.append('无法读取已有环境：'+str(e))
    if mode=='standard':
        for pkg,v in [('Python','3.12.x'),*deps.items()]:
            if v: packages.append(dict(label=pkg,installed=None,need=v,ok=None))
    fingerprint=None
    if cached and live:
        try:fingerprint=runtime_id(python_path(base/'env'))
        except (OSError,ValueError,subprocess.SubprocessError):pass
    return dict(runtime_id=fingerprint,mode=mode,install_path=str(base/"env"),issues=problems,details=details,disk=disk,packages=packages,key=key,cached=cached,source_note='点击运行时只获取所选库的最新提交，同版复用。' if live else source_status(home,base,gems),
                hint='此处仅检查版本；准备时实际导入并验证 CUDA。')

def source_archives(home):
    name='FlagGems-5.4.0.zip'
    return [home/'packs'/name,Path(os.environ.get('FLAGOS_ASSET_BASE',Path(__file__).resolve().parent))/'assets'/name,
            Path.home()/'flaggems-exp'/name,home/'cache'/name]

def source_status(home,base,gems):
    if (base/'source').is_dir(): return '已找到当前模式解压的源码。'
    if gems and any(f.is_file() for f in source_archives(home)):
        return '找到本地 FlagGems 5.4.0 源码包，运行时先校验，再解压。'
    return '本模式缺少源码，需联网下载。'

def download_source(url,archive,progress):
    import time
    start=time.monotonic()
    progress('正在连接 GitHub 下载源码 · 连接和单次读取超时 30 秒')
    with urllib.request.urlopen(url,timeout=30) as r,archive.open('wb') as w:
        size=0
        while True:
            if time.monotonic()-start>180:
                raise TimeoutError('源码下载超过 180 秒，请检查网络或使用随附的本地源码包。')
            chunk=r.read1(256*1024)
            if not chunk: break
            size+=len(chunk)
            w.write(chunk)
            progress('下载源码 · 已收到 %.2f MiB · %d 秒'%(size/2**20,time.monotonic()-start))

def fetch_source(base,gems,compat,progress=lambda msg:None):
    src=base/'source'
    if src.is_dir():
        progress('复用当前模式已解压的源码')
        return src
    repo,ref=('FlagGems','refs/tags/v5.4.0') if gems else ('FlagBLAS',BLAS)
    home=base.parent.parent
    with tempfile.TemporaryDirectory(dir=base) as t:
        archive=Path(t)/'source.zip'
        local=False
        if gems:
            for path in source_archives(home):
                if not path.is_file(): continue
                progress('校验本地源码 · '+path.parent.name+'/'+path.name)
                shutil.copyfile(path,archive)
                if digest(archive)==GEMS:
                    local=True
                    break
                progress('源码压缩包校验不符，跳过该副本')
        if not local:
            if gems and any(p.is_file() for p in source_archives(home)):
                raise RuntimeError('本地 FlagGems 压缩包均未通过校验，未执行。请重新解压完整发行包。')
            download_source('https://codeload.github.com/flagos-ai/'+repo+'/zip/'+ref,archive,progress)
            if gems:
                progress('核对下载的 FlagGems 源码版本')
                if digest(archive)!=GEMS: raise RuntimeError('FlagGems 源码压缩包校验失败')
                cache=home/'cache'
                cache.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=cache) as d:
                    zpath=Path(d)/'FlagGems-5.4.0.zip'
                    shutil.copyfile(archive,zpath)
                    zpath.replace(cache/zpath.name)
        progress('解压 '+repo+' 源码到当前模式')
        with zipfile.ZipFile(archive) as z:
            root=z.namelist()[0].split('/')[0]
            if not root.startswith(repo+'-') or (not gems and root!=repo+'-'+ref): raise ValueError('Unexpected archive')
            items=z.infolist()
            for i,member in enumerate(items,1):
                z.extract(member,t)
                if i%250==0 or i==len(items): progress(f'解压 {repo} 源码 · {i} / {len(items)} 项')
        tree=Path(t)/root
        if not gems:
            if digest(tree/'src/flag_blas/ops/level1/axpy.py')!='7352e32aaaca38168ee702c3274877d29953f71baca34da426db2730a27102ed':
                raise RuntimeError('AXPY 源码校验失败')
        if compat:
            from compat import isolate_axpy
            isolate_axpy(tree)
        tree.rename(src)
    return src

def _prepared(py,src,mode,outcome,key):
    """Single constructor for every successful prepare() return."""
    return py,src,dict(mode=mode,action=outcome,key=key)

def prepare(home,gems,card,mode,call,env,progress,selected=None):
    live=selected is not None
    report=plan(home,gems,card,mode,live=live)
    if report['issues']: raise RuntimeError('；'.join(report['issues']))
    key=report['key']
    base=home/mode/key
    compat=False
    profile=profile_for(gems,compat)
    archive=home/'packs'/(key+'.tar')
    py=python_path(base/'env')
    src=selected if live else base/'source'
    outcome='cache'
    env.update(PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONDONTWRITEBYTECODE='1',PIP_REQUIRE_VIRTUALENV='1',
               PIP_CACHE_DIR=str(home/'cache/pip'),UV_CACHE_DIR=str(home/'cache/uv'))
    for name in ('PIP_PREFIX','PIP_TARGET','PIP_USER','CONDA_PREFIX','PYTHONUSERBASE','__PYVENV_LAUNCHER__','LAB_AXPY_IMPORT_PATCH'):
        env.pop(name,None)
    if not gems and not live: env['PYTHONPATH']=str(src/'src')
    # Redirect JIT state too, so switching modes does not reuse the other mode's kernels.
    env.update(TRITON_CACHE_DIR=str(home/'cache'/mode/key/'triton'),
               CUDA_CACHE_PATH=str(home/'cache'/mode/key/'cuda'),
               TORCH_EXTENSIONS_DIR=str(home/'cache'/mode/key/'torch-extensions'))
    if mode=='repair':
        env['PYTHONDONTWRITEBYTECODE']='1'
    if compat and not live: env['LAB_AXPY_IMPORT_PATCH']='skip-hopper-gemm-v1'
    if not live and mode=='standard' and base.exists() and not (base/'bundle.json').is_file() and archive.is_file():
        raise RuntimeError('检测到未完成的制包目录。请先将其改名保存，再导入标准包。')
    if not live and mode=='standard' and not base.exists() and archive.is_file():
        progress('正在校验和展开预配置包')
        restore(archive,os.environ.get('FLAGOS_LAB_SHA256','').strip().lower(),base,profile)
        outcome='unpack'
    new_folder=not base.exists()
    base.mkdir(parents=True,exist_ok=True)
    if new_folder:
        (base/'.flagos-lab-owned-v1').write_text(mode+'/'+key,encoding='utf8')
    if mode=='standard':
        env['UV_PYTHON_INSTALL_DIR']=str(base/'managed')
        if not (base/'bundle.json').exists() and not py.exists():
            progress('制作标准环境 · 获取独立 Python 3.12')
            uv=shutil.which('uv') or next((p for p in [home/'bootstrap/bin/uv',Path.home()/'flaggems-exp/bin/uv'] if p.is_file()),None)
            if not uv:
                boot=home/'bootstrap'
                call(sys.executable,'-I','-m','venv',boot)
                call(boot/'bin/python','-I','-m','pip','--isolated','install','uv')
                uv=boot/'bin/uv'
            call(uv,'venv','--managed-python','--python','3.12','--seed',base/'env')
            outcome='build'
        elif (base/'bundle.json').is_file():
            if json.loads((base/'bundle.json').read_text())!=profile: raise RuntimeError('环境配置不匹配')
            # Repoint a relocated CPython venv to the included standalone interpreter.
            cfg=base/'env/pyvenv.cfg'
            if not py.is_file() or not cfg.is_file(): raise RuntimeError('环境包不完整')
            new='home = '+str(base/'runtime/bin')+'\ninclude-system-site-packages = false\nversion = 3.12\n'
            if cfg.read_text()!=new: cfg.write_text(new)
            return _prepared(py,src,mode,outcome,key)
    else:
        origin=source_python()
        info=inspect_python(origin)
        origin_key=str(origin)+'|'+info['python']
        base_key=base/'origin'
        if base_key.exists() and base_key.read_text()!=origin_key:
            raise RuntimeError('已有补充目录属于其他解释器。请重新指定原解释器，或先移走该库的补充目录。')
        base_key.write_text(origin_key)
        progress('复用现有 Python 包 · 创建独立补充目录')
        py=overlay(origin,base/'env',info)
        outcome='cache' if report['cached'] else 'reuse'
        if 'pip' not in inspect_python(py)['packages']:
            call(py,'-I','-m','ensurepip')
    if not live: src=fetch_source(base,gems,compat,progress)
    progress('核对本地依赖版本')
    packages=inspect_python(py)['packages']
    desired=requirements(gems)
    if live:desired=live_deps(gems)
    missing=gaps(packages,desired)
    pip=[py,'-I','-m','pip','--isolated','install','--no-user']
    if 'torch' in missing and shutil.disk_usage(base).free<10*GB:
        raise RuntimeError('CUDA 版 PyTorch 缺失，剩余磁盘空间小于 10 GiB，已暂停。')
    if 'torch' in missing:
        progress('安装 CUDA 版 PyTorch · 可能需要下载数 GB')
        call(*pip,'--index-url','https://download.pytorch.org/whl/cu128','torch=='+TORCH)
    library='flag-gems' if gems else 'flag-blas'
    if missing or not (base/'ready.json').exists():
        progress('校验依赖并补齐：'+', '.join(missing))
        extra=['pytest','scipy','numpy','cupy-cuda12x','distro','gitpython'] if not gems else []
        # Resolve transitive requirements even if the main distributions are present.
        needed=[str(src)+('[test]' if gems else '')]
        if not live and gems and library not in missing:
            needed=['pytest==9.0.3','scipy>=1.15.3,<1.18.0','distro==1.9.0','pandas==2.3.3',
                    'openpyxl==3.1.5','coverage==7.13.5','pytest-md-report==0.8.0','packaging>=26.0','PyYAML==6.0.1','sqlalchemy>=1.4.31,<2.1','numpy']
        if not live and not gems and library not in missing:
            # Always import the specific, optionally patched AXPY code, not a different checkout.
            needed=['packaging','pybind11','PyYAML','sqlalchemy']
        if live:
            # Only install test dependencies here; the runner imports the checkout, not a PyPI wheel.
            needed=['packaging>=26','PyYAML','sqlalchemy>=1.4.31,<2.1','numpy','scipy','pytest','distro']
            needed+=['pandas==2.3.3','openpyxl','coverage','pytest-md-report'] if gems else ['pybind11','gitpython']
        call(*pip,'torch=='+TORCH,'triton=='+TRITON,*extra,*needed)
        if mode=='repair' and missing: outcome='repair'
    if mode=='standard':
        runtime=base/'runtime'
        if not runtime.exists():
            original=Path(subprocess.check_output([str(py),'-I','-c','import sys;print(sys.base_prefix)'],env=env,text=True).strip()).resolve()
            if not original.is_relative_to((base/'managed').resolve()): raise RuntimeError('独立 Python 来源不匹配')
            # Keep all interpreter links inside the archive, not in a user cache.
            shutil.copytree(original,runtime,symlinks=True)
            for name in ('python','python3','python3.12'):
                link=base/'env/bin'/name
                if link.is_symlink(): link.unlink()
                if not link.exists(): link.symlink_to('../../runtime/bin/python3.12')
            (base/'env/pyvenv.cfg').write_text('home = '+str(runtime/'bin')+'\ninclude-system-site-packages = false\nversion = 3.12\n')
        (base/'bundle.json').write_text(json.dumps(profile))
    return _prepared(py,src,mode,outcome,key)

def export_pack(base,out):
    if not (base/'ready.json').is_file(): raise ValueError('请先验证标准环境')
    # Do not distribute local run logs, credentials or compiler caches.
    out.parent.mkdir(parents=True,exist_ok=True)
    def clean(entry):
        parts=Path(entry.name).parts
        if any(x in parts for x in ('__pycache__','.pytest_cache','build','.git','.cache')) or entry.name.endswith(('direct_url.json','.pyc')): return None
        entry.uname=entry.gname=''
        entry.uid=entry.gid=0
        if entry.name=='bundle/env/pyvenv.cfg': return None
        return entry
    import io
    if out.exists(): raise FileExistsError('同名环境包已存在。请先将旧包移走备份。')
    def bundle_size(path):
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())
    if shutil.disk_usage(out.parent).free<sum(bundle_size(base/k) for k in ('source','runtime','env'))+GB:
        raise RuntimeError('空间不足，未导出环境包')
    with tarfile.open(out,'x') as tar:
        for name in ('bundle.json','runtime','env','source'):
            tar.add(base/name,arcname='bundle/'+name,filter=clean)
        data=b'home = ../runtime/bin\ninclude-system-site-packages = false\nversion = 3.12\n'
        cfg=tarfile.TarInfo('bundle/env/pyvenv.cfg')
        cfg.size=len(data)
        tar.addfile(cfg,io.BytesIO(data))
    return digest(out)

def runtime_id(py):
    import hashlib
    return hashlib.sha256(json.dumps(inspect_python(py),sort_keys=True).encode()).hexdigest()
