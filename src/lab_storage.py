"""Local environment storage. The transport addresses resources by id, not file paths."""
from pathlib import Path
from contextlib import contextmanager
import json, os, sys, re, shutil, stat, subprocess, tempfile, secrets, threading, time
from importlib import metadata
import environments as rt
import machine

VERSION=1
MARK='.flagos-lab-owned-v1'
LABELS={'standard':'标准环境包','repair':'复用并补齐'}
CACHES={'pip':('依赖下载 · pip','cache/pip'),'uv':('依赖下载 · uv','cache/uv'),
        'jit-repair':('编译缓存 · 复用并补齐','cache/repair'),
        'jit-standard':('编译缓存 · 标准环境','cache/standard'),
        'gems-src':('FlagGems 源码缓存','upstream/FlagGems'),
        'blas-src':('FlagBLAS 源码缓存','upstream/FlagBLAS')}

def can_remove():
    return os.name=='posix' and shutil.rmtree.avoids_symlink_attacks

def profiles():
    for mode in LABELS:
        for gems,library in ((True,'FlagGems'),(False,'FlagBLAS')):
            for key in dict.fromkeys([rt.online_key(gems),rt.key_for(gems,False),rt.key_for(gems,True)]):
                yield mode,key,library

def plain(p):
    return not (p.is_symlink() or getattr(p,'is_junction',lambda:False)())

def validate_folder(path):
    for p in (path,*path.parents):
        if not plain(p) or (p.exists() and not p.is_dir()):
            raise ValueError('目录含链接或不是文件夹，已停止：'+str(p))
    return path

def file_text(p):
    if plain(p) and p.is_file() and p.stat().st_size<=65536:
        return p.read_text(encoding='utf8')
    return ''

def atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)

def usage(folder):
    # Count files, not the targets of venv links or Windows junctions.
    total=0
    stack=[folder]
    while stack:
        p=stack.pop()
        if not plain(p): continue
        s=p.lstat()
        if stat.S_ISDIR(s.st_mode):
            if p!=folder and p.is_mount(): raise ValueError('目录内存在挂载点，已禁止清理')
            stack.extend(p.iterdir())
        elif stat.S_ISREG(s.st_mode):
            total+=s.st_size
    return total

def metadata_rows(base):
    """Inventory only: never run a managed Python or import a third-party module."""
    env=base/'env'
    sites=[p for p in [*env.glob('lib/python*/site-packages'),env/'Lib/site-packages'] if p.is_dir()]
    rows={}
    for site in sites:
        validate_folder(site)
        sources=[(site,'平台补装' if base.parent.name=='repair' else '标准环境')]
        if base.parent.name=='repair':
            sources.extend((Path(p),'原环境复用') for p in file_text(site/'lab-base.pth').splitlines()
                           if Path(p).is_absolute() and not p.startswith('#'))
        for folder,label in sources:
            for dist in metadata.distributions(path=[str(folder)]):
                try:
                    name=dist.metadata['Name']
                    if not name: continue
                    key=re.sub('[-_.]+','-',name.lower())
                    rows.setdefault(key,dict(name=name,version=dist.version,source=label,path=str(folder)))
                except (ValueError,TypeError,KeyError,OSError,UnicodeError): continue
    return sorted(rows.values(),key=lambda r:r['name'].lower())

def open_local(folder):
    if machine.wsl():
        subprocess.Popen(['/mnt/c/Windows/explorer.exe','.'],cwd=folder)
    elif os.name=='nt': os.startfile(str(folder))
    elif os.environ.get('DISPLAY') and shutil.which('xdg-open'):
        subprocess.Popen(['xdg-open',str(folder)])
    else: raise ValueError('没有可用的文件管理器，请复制路径。')

def windows_path(path):
    if not machine.wsl(): return str(path)
    match=re.match(r'^/mnt/([a-z])(/.*)?$',str(path))
    if match: return match[1].upper()+':'+(match[2] or '/').replace('/','\\')
    return '\\\\wsl.localhost\\'+os.environ.get('WSL_DISTRO_NAME','Ubuntu')+str(path).replace('/','\\')

def probe_folder(parent):
    try:
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            probe=Path(temp)/'probe'
            probe.write_text('test')
            if not os.access(parent,os.X_OK): raise OSError()
            (Path(temp)/'link').symlink_to(probe)
            if (Path(temp)/'link').read_text()!='test': raise OSError()
    except OSError: raise ValueError('此位置不支持实验所需的写入或软链接，请选 Ubuntu 内的目录。')

class LocalStore:
    def __init__(self,home):
        self.home=Path(home).absolute()
        self.config=self.home/'storage-v1.json'
        self.tickets={}
        self.mutex=threading.Lock()

    def configured(self):
        if not plain(self.config): raise ValueError('拒绝链接配置，请检查目录。')
        if not self.config.exists(): return self.home
        obj=json.loads(file_text(self.config))
        if not isinstance(obj,dict):raise ValueError('设置损坏，请恢复默认目录。')
        if obj.get('version')!=VERSION: raise ValueError('存储配置版本不兼容，请恢复默认目录')
        if not isinstance(obj.get('root'),str): raise ValueError('存储记录缺少目录，请恢复默认路径。')
        p=Path(obj['root'])
        if p==self.home: return self.home
        if not p.is_absolute() or p.name!='FlagOS-Lab-Data' or '..' in p.parts:
            raise ValueError('存储配置无效，请恢复默认目录')
        return p

    def root(self):
        p=validate_folder(self.configured())
        if p!=self.home and machine.wsl() and len(p.parts)>2 and p.parts[1]=='mnt' and not Path(*p.parts[:3]).is_mount():
            raise ValueError('自定义磁盘未挂载，请检查磁盘连接，或恢复默认目录。')
        if p!=self.home and (not p.is_dir() or file_text(p/MARK)!=str(self.home)):
            raise ValueError('自定义目录不可用。请检查磁盘连接，或在环境管理中恢复默认路径。')
        return p

    @contextmanager
    def exclusive(self):
        """Serialize changes across launcher instances for the same Linux user."""
        validate_folder(self.home)
        self.home.mkdir(parents=True,exist_ok=True)
        with (self.home/'.env.lock').open('a+b') as f:
            if os.name=='posix':
                import fcntl
                try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: raise ValueError('另一个窗口正在使用环境，请稍后重试。')
            yield

    def change(self,raw):
        if not isinstance(raw,str) or len(raw)>600 or any(ord(c)<32 for c in raw):
            raise ValueError('请输入有效的文件夹路径。')
        raw=raw.strip()
        if not raw:
            atomic(self.config,json.dumps(dict(version=VERSION,root=str(self.home))))
            return
        if os.name=='nt': raise ValueError('请在 Ubuntu 中启动平台后设置实验目录。')
        if re.match(r'^[A-Za-z]:[\\/]',raw):
            if not machine.wsl(): raise ValueError('仅 WSL 支持 Windows 盘符。')
            raw='/mnt/'+raw[0].lower()+'/'+raw[3:].replace('\\','/')
        if not raw.startswith(('/','~/')) or '..' in Path(raw).parts or ':' in raw or '\\' in raw:
            raise ValueError('请输入绝对路径，例如 D:\\Experiments 或 ~/Experiments。')
        parent=Path(raw).expanduser()
        self.activate(parent)

    def activate(self,parent):
        if not parent.is_absolute() or '..' in parent.parts: raise ValueError('需要不含上级跳转的绝对目录。')
        if str(parent).startswith('/mnt/') and machine.wsl():
            drive=Path('/',*parent.parts[1:3])
            if not drive.is_mount(): raise ValueError('磁盘没有挂载，未切换目录。')
        if not parent.is_relative_to(Path.home()) and parent.parts[1:2] not in [('mnt',),('media',),('data',),('srv',)] and not parent.is_relative_to(self.home.parent):
            raise ValueError('请选择用户主目录或已挂载的数据盘。')
        dest=validate_folder(parent/'FlagOS-Lab-Data')
        if dest.is_relative_to(self.home) or self.home.is_relative_to(dest):
            raise ValueError('不能嵌套到默认实验目录中。')
        parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and file_text(dest/MARK)!=str(self.home):
            raise ValueError('同名目录不属于当前用户的实验平台，请换一个空位置。')
        probe_folder(parent)
        if not dest.exists():
            dest.mkdir(mode=0o700)
            atomic(dest/MARK,str(self.home))
        atomic(self.config,json.dumps(dict(version=VERSION,root=str(dest))))

    def resources(self,root):
        yield 'root','运行目录','root',root
        for mode,key,lib in profiles():
            yield mode+':'+key,lib+' · '+LABELS[mode],'env',root/mode/key
        for code,(title,rel) in CACHES.items():
            yield code,title,'cache',root/rel
        for code,title,folder in [('scratch','解压工作区',root/'scratch'),('packs','离线环境包',root/'packs'),('bootstrap','环境管理工具',root/'bootstrap'),
                                  ('history','实验记录与日志',self.home/'runs')]:
            yield code,title,'protected',folder

    def reason(self,path,kind):
        if kind not in ('cache','env'): return '保留'
        if not can_remove(): return '当前系统不支持安全清理'
        if path.is_mount(): return '挂载点不可清理'
        if kind=='env':
            mode=path.parent.name
            try:
                ready=json.loads(file_text(path/'ready.json') or '{}')
                known=isinstance(ready,dict) and ready.get('mode')==mode and ready.get('key')==path.name
            except ValueError: known=False
            managed=file_text(path/MARK)==mode+'/'+path.name
            if not managed and not (known and (path/'env/pyvenv.cfg').is_file()):
                return '无法确认归属，只读'
        # Never remove a site used by another repair env under this profile.
        if kind=='env':
            for other in path.parents[1].glob('repair/*/env/lib/python*/site-packages/lab-base.pth'):
                for line in file_text(other).splitlines():
                    if Path(line).is_absolute() and Path(line).resolve().is_relative_to(path):
                        return '此目录正被补齐环境复用，已保护'
        origin=rt.source_python().absolute()
        if any(x.is_relative_to(path) for x in (origin,origin.resolve(),Path(sys.executable).absolute())):
            return '原解释器位于此处，已保护'
        return ''

    def describe(self,code,title,kind,path,scan=True):
        validate_folder(path)
        exists=path.is_dir()
        item=dict(id=code,title=title,kind=kind,path=str(path),explorer=windows_path(path/"env" if kind=="env" and (path/"env").is_dir() else path),exists=exists,
                  size=None,blocked='尚未创建',ready=False)
        if exists:
            item['blocked']=self.reason(path,kind)
            if scan and kind!='root': item['size']=usage(path)
        if kind=='env':
            mode,key=code.split(':')
            item.update(mode=mode,key=key,live=key.startswith('online-'),venv=str(path/'env'),
                        ready=(path/'ready.json').is_file() and rt.python_path(path/'env').is_file(),
                        origin=file_text(path/'origin').split('|')[0] if mode=='repair' else '')
        return item

    def inventory(self):
        root=self.root()
        rows=[]
        for args in self.resources(root):
            try: rows.append(self.describe(*args))
            except (ValueError,OSError) as ex:
                code,title,kind,path=args
                rows.append(dict(id=code,title=title,kind=kind,path=str(path),size=None,exists=False,blocked=str(ex)))
        return dict(version=VERSION,root=str(root),default=str(self.home),custom=root!=self.home,
                    parent=str(root.parent) if root!=self.home else '',origin=str(rt.source_python()),
                    items=rows,disk=machine.storage(root))

    def find(self,code):
        root=self.root()
        for args in self.resources(root):
            if args[0]==code:
                path=validate_folder(args[-1])
                if not path.is_dir(): raise ValueError('目录尚未创建，请先准备环境。')
                return args
        raise ValueError('没有此管理项。')

    @staticmethod
    def identity(p):
        info=p.lstat()
        return info.st_dev,info.st_ino,info.st_mtime_ns

    def preview(self,code):
        row=self.describe(*self.find(code))
        if row['blocked']: raise ValueError(row['blocked'])
        token=secrets.token_urlsafe(24)
        now=time.monotonic()
        with self.mutex:
            self.tickets={k:v for k,v in self.tickets.items() if v[0]>now}
            if len(self.tickets)>=16: raise ValueError('确认请求过多，请一分钟后再试。')
            self.tickets[token]=(now+60,row,self.identity(Path(row['path'])))
        return dict(token=token,item=row)

    def remove(self,token):
        with self.mutex: entry=self.tickets.pop(token,None)
        if not entry or entry[0]<time.monotonic(): raise ValueError('请重新预览清理内容。')
        row=entry[1]
        args=self.find(row['id'])
        if self.identity(args[-1])!=entry[2] or row!=self.describe(*args): raise ValueError('目录已变化，请重新预览。')
        path=args[-1]
        shutil.rmtree(path)
        return dict(removed=row['id'])

    def command(self,body):
        op=body.get('action')
        if op=='location':
            self.change(body['parent'])
            return dict(root=str(self.root()))
        if op=='confirm': return self.remove(body['token'])
        if op=='preview': return self.preview(body['id'])
        _,_,kind,path=self.find(body['id'])
        if op=='open':
            if kind=='env' and (path/'env').is_dir(): path=validate_folder(path/'env')
            open_local(path)
            return dict(opened=True)
        if op=='packages' and kind=='env': return dict(packages=metadata_rows(path))
        raise ValueError('不支持的操作。')

