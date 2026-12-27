"""Storage is measured for the experiment directory, not for the launcher."""
from pathlib import Path
import json, os, platform, shutil, subprocess, sys, time

GiB=2**30
HOST_SCRIPT=r"""
$ErrorActionPreference='Stop'
$name=$env:WSL_DISTRO_NAME
$dist=@(Get-ChildItem -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' | Get-ItemProperty | Where-Object { $_.DistributionName -eq $name })
if($dist.Count -ne 1 -or $dist[0].Version -ne 2){exit 1}
$base=$dist[0].BasePath
if($base.StartsWith('\\?\')){$base=$base.Substring(4)}
$disk=if($dist[0].VhdFileName){$dist[0].VhdFileName}else{'ext4.vhdx'}
if($base -notmatch '^[A-Za-z]:\\' -or !(Test-Path -LiteralPath (Join-Path $base $disk) -PathType Leaf)){exit 2}
$drive=[IO.DriveInfo]::new([IO.Path]::GetPathRoot($base))
@{volume=$drive.Name.Substring(0,2);available=$drive.AvailableFreeSpace;size=$drive.TotalSize} | ConvertTo-Json -Compress
"""

def wsl():
    return sys.platform=='linux' and ('microsoft' in platform.release().lower() or bool(os.getenv('WSL_DISTRO_NAME')))

def host_drive():
    exe=Path('/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
    if not exe.is_file() or not os.getenv('WSL_DISTRO_NAME'): return None
    try:
        raw=subprocess.check_output([str(exe),'-NoProfile','-NonInteractive','-Command',HOST_SCRIPT],
                                    timeout=6,stderr=subprocess.DEVNULL)
        d=json.loads(raw.decode('utf-8-sig'))
        if len(d['volume'])==2 and d['volume'][1]==':' and 0<=d['available']<=d['size']:
            return d
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError): pass
    return None

def storage(home):
    p=next(x for x in [home,*home.parents] if x.exists())
    usage=shutil.disk_usage(p)
    binding=None
    if wsl():
        # Non-root mounts can be mounted Windows folders or separate physical disks.
        if p.stat().st_dev==Path('/').stat().st_dev: binding=host_drive()
        kind='wsl'
        if len(p.parts)>=3 and p.parts[1]=='mnt' and len(p.parts[2])==1 and p.parts[2].isalpha() and Path(*p.parts[:3]).is_mount():
            kind='drive'
            binding=dict(volume=p.parts[2].upper()+':',available=usage.free,size=usage.total)
    else:
        kind='native'
        binding=dict(volume=p.drive or p.anchor,available=usage.free,size=usage.total)
    return dict(kind=kind,free=usage.free,total=usage.total,host=binding,
                usable=min(usage.free,binding['available']) if binding else None)

def cuda_test():
    if sys.platform=='win32':
        from smoke import smoke
        return smoke()
    if not wsl() or not shutil.which('python.exe'):
        raise RuntimeError('需要 Windows Python 和可用的 WSL 互操作。未执行显存测试。')
    root=Path(__file__).resolve().parent
    payload={k:(root/k).read_text(encoding='utf8') for k in ('environments.py','smoke.py')}
    loader="""import tempfile,sys,json,subprocess;from pathlib import Path
with tempfile.TemporaryDirectory(prefix='flagos-transfer-') as d:
    p=Path(d)
    files=json.load(sys.stdin)
    for k in ('environments.py','smoke.py'): (p/k).write_text(files[k],encoding='utf8')
    sys.exit(subprocess.call([sys.executable,'-B','-X','utf8',str(p/'smoke.py')],cwd=d))"""
    raw=subprocess.run(['python.exe','-I','-B','-c',loader],input=json.dumps(payload),text=True,
                       capture_output=True,errors='replace')
    if raw.returncode: raise RuntimeError('Windows 显卡自检失败：'+raw.stderr[-520:])
    return json.loads(raw.stdout)

def diagnose(log):
    if not log: return '请检查上方的环境检测项，再试一次。'
    t=log.lower()
    for terms,helptext in [
        (['no space left','errno 28'],'实验盘空间不足。先检查 Windows 宿主盘和 WSL 文件系统，再重新运行。'),
        (['timed out','connection refused','proxyerror','temporary failure','failed to download','network is unreachable','certificate_verify_failed','urlopen error'],'下载没有完成。请检查 Ubuntu 内能否访问 GitHub、PyPI 和 PyTorch 下载站；Windows 的 localhost 代理不一定能被 WSL 使用。'),
        (['no module named','modulenotfounderror','failed to import','importerror'],'运行环境无法加载组件。先切换到“复用并补齐”查看缺失项，再准备环境。'),
        (['out of memory','outofmemoryerror'],'显存不足。关闭占用显卡的程序，或改用较小的输入规模。'),
        (['cuda driver','no nvidia driver','cuda unavailable','cuda is not available'],'请检查 Ubuntu 能否访问 NVIDIA 驱动。Windows 中能看到显卡并不代表 WSL 已可用。'),
        (['no matching distribution','could not find a version','resolutionimpossible'],'依赖版本不兼容。核对 Python 版本及下载源，或切换到标准环境。'),
        (['assertionerror','incorrect benchmark'],'版本或数值校验未通过。这次结果不会计入成功记录。')]:
        if any(term in t for term in terms): return helptext
    return '展开技术日志查看具体错误。没有通过校验的任务不会保存为成功实验。'
