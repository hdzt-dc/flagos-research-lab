"""One on-demand checkout per immutable commit. Remote catalog rows are never commands."""
from pathlib import Path
import hashlib, json, os, shutil, stat, tempfile, time, urllib.error, urllib.request, zipfile
import discovery
import http.client, socket, ssl

LIBS={'FlagGems':'flag_gems','FlagBLAS':'flag_blas'}
LIMIT=192*1024**2

def check(repo,rev):
    if repo not in LIBS or not isinstance(rev,str) or not discovery.SHA.fullmatch(rev):
        raise ValueError('不是受支持的库或完整提交号')

def head(repo,fetch=None):
    if repo not in LIBS:raise ValueError('此库还没有实验适配器')
    if os.getenv('FLAGOS_LAB_OFFLINE')=='1':raise RuntimeError('当前处于离线模式，无法确认最新版。未使用旧代码。')
    try:
        # No sha parameter: the first commit is from the upstream default branch.
        page,_=(fetch or discovery.get_json)('repos/'+discovery.ORG+'/'+repo+'/commits?per_page=1',1024*1024)
        rev=page[0]['sha']
        check(repo,rev)
        return rev
    except Exception as ex:
        if isinstance(ex,urllib.error.HTTPError):ex.close()
        raise RuntimeError('未能确认 '+repo+' 默认分支版本：'+discovery.reason(ex)+'。未改用旧版本。') from ex

def archive_url(repo,rev):
    check(repo,rev)
    return 'https://codeload.github.com/'+discovery.ORG+'/'+repo+'/zip/'+rev

def transfer_budget(received):
    # Allow slow but productive links. A socket with no data still times out in 30s.
    # Five minutes of initial headroom, then 1s per 8 KiB, at most 30 minutes.
    return min(1800,300+received/8192)

class ShortRead(ValueError):
    pass


RETRY_DELAYS=(2, 5)


def transient(error):
    if isinstance(error,urllib.error.HTTPError):
        return (error.code in (500,502,503,504) and 'Retry-After' not in error.headers
                and error.headers.get('X-RateLimit-Remaining')!='0')
    if isinstance(error,urllib.error.URLError):
        error=error.reason
    if isinstance(error,socket.gaierror):
        return error.errno==socket.EAI_AGAIN
    return isinstance(error,(ShortRead,TimeoutError,ConnectionError,http.client.IncompleteRead,ssl.SSLEOFError))


def stream_archive(res,output,note,start,clock=time.monotonic):
    total=int(res.headers.get('Content-Length',0))
    if total<0 or total>LIMIT:raise ValueError('源码包长度无效或超过 192 MiB 限额')
    received=0
    last=start
    while True:
        block=res.read1(256*1024)
        now=clock()
        if now-start>transfer_budget(received):
            raise RuntimeError('源码传输过慢或超过 30 分钟，未写入缓存。请检查网络。')
        if not block:break
        received+=len(block)
        if received>LIMIT:raise ValueError('下载超出限额')
        output.write(block)
        if now-last>=1:
            note('从 GitHub 获取所选库 · %.1f MiB · 平均 %.0f KiB/s'%(received/2**20,received/1024/(now-start)))
            last=now
    if total and total!=received:raise ShortRead('源码包传输不完整')

def fetch(url,dest,note):
    class Direct(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    request=urllib.request.Request(url,headers={'User-Agent':'FlagOS-Lab/Selected-Experiment'})
    opener=urllib.request.build_opener(Direct())
    for attempt in range(len(RETRY_DELAYS)+1):
        start=time.monotonic()
        try:
            with opener.open(request,timeout=30) as res:
                if res.status!=200 or res.geturl()!=url:raise ValueError('源码地址不匹配')
                output=dest.open('xb')
                try:
                    with output:
                        stream_archive(res,output,note,start)
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
            return
        except (OSError,http.client.IncompleteRead,ShortRead) as error:
            if isinstance(error,urllib.error.HTTPError):error.close()
            if attempt==len(RETRY_DELAYS) or not transient(error):
                raise RuntimeError('获取源码失败：'+discovery.reason(error)+'。请检查网络和本机磁盘。') from error
            delay=RETRY_DELAYS[attempt]
            note(f'下载中断，{delay} 秒后从头重试 · 第 {attempt+1}/{len(RETRY_DELAYS)} 次重试')
            time.sleep(delay)

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        return h.hexdigest()

def unpack(archive,dst,repo,rev):
    check(repo,rev)
    prefix=repo+'-'+rev+'/'
    if archive.stat().st_size>LIMIT:raise ValueError('源码包超限')
    try:
        with zipfile.ZipFile(archive) as z:
            files=z.infolist()
            if not files or len(files)>50000 or sum(i.file_size for i in files)>1024**3:
                raise ValueError('源码包大小或文件数异常')
            if z.comment and z.comment.strip()!=rev.encode():raise ValueError('压缩包提交号不符')
            seen=set()
            omitted=[]
            directories={m.filename for m in files if m.is_dir()}
            for m in files:
                name=m.filename
                if name==prefix:continue
                if not name.startswith(prefix):raise ValueError('下载的仓库或提交不匹配')
                rel=name[len(prefix):].removesuffix('/')
                if ('\\' in rel or ':' in rel or any(p in ('','.','..') for p in rel.split('/'))
                    or rel in seen or m.file_size>128*1024**2):
                    raise ValueError('源码路径重复、不安全或文件过大：'+rel[:180])
                seen.add(rel)
                kind=stat.S_IFMT(m.external_attr>>16)
                if kind==stat.S_IFLNK:
                    # Never create a link. Only omit internal tool metadata aliases,
                    # never code, tests, package files, external or dangling targets.
                    import posixpath
                    if rel.split('/')[0] not in ('.claude','.agents','.github') or m.file_size>4096:
                        raise ValueError('不支持实验源码链接：'+rel[:180])
                    target=z.read(m).decode('utf8')
                    resolved=posixpath.normpath(posixpath.join(posixpath.dirname(rel),target))
                    if (not target or any(ch in target for ch in ('\\',':','\0'))
                            or resolved.split('/')[0] not in ('.claude','.agents','.github')
                            or prefix+resolved+'/' not in directories):
                        raise ValueError('工具目录链接目标无效：'+rel[:180])
                    omitted.append(dict(path=rel,target=target))
                    continue
                if kind not in (0,stat.S_IFDIR,stat.S_IFREG):
                    raise ValueError('不支持的源码文件类型：'+rel[:180])
                if m.is_dir():continue
                path=dst/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(m) as inp,path.open('xb') as out:shutil.copyfileobj(inp,out)
            if not (dst/'src'/LIBS[repo]/'__init__.py').is_file() or not (dst/'pyproject.toml').is_file():
                raise ValueError('上游项目布局已变，停止测试，未切回原版')
            return omitted
    except zipfile.BadZipFile as e:raise ValueError('GitHub 源码压缩包损坏，请重试') from e

def checkout(home,dst,repo,rev,note,download=None):
    check(repo,rev)
    cache=home/'upstream'/repo
    cache.mkdir(exist_ok=True,parents=True)
    archive=cache/(rev+'.zip')
    signature=cache/(rev+'.sha256')
    hit=archive.is_file() and signature.is_file() and archive.stat().st_size<=LIMIT and signature.read_text().strip()==sha(archive)
    if hit:
        note('复用已校验源码 · '+repo+' @ '+rev[:12])
        omitted=unpack(archive,dst,repo,rev)
    else:
        note('下载 '+repo+' @ '+rev[:12])
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            tmp=Path(folder)/'checkout.zip'
            (download or fetch)(archive_url(repo,rev),tmp,note)
            omitted=unpack(tmp,dst,repo,rev)
            mark=Path(folder)/'hash'
            mark.write_text(sha(tmp))
            tmp.replace(archive)
            mark.replace(signature)
    for alias in omitted:note('未创建工具目录链接：'+alias['path']+' → '+alias['target'])
    return dict(library=repo,commit=rev,omitted_metadata_links=omitted,archive_sha256=signature.read_text().strip(),cache_hit=hit)

def verify(module):
    expected=Path(os.environ['LAB_SELECTED_SRC']).resolve()
    actual=Path(module.__file__).resolve()
    if actual!=(expected/module.__name__/'__init__.py').resolve():
        raise RuntimeError('实际导入的算子库不是这次选择的源码，已终止测试。')
    print('已核对加载路径：',actual,' · ',os.environ['LAB_COMMIT'],flush=True)

def select_source(home,dest,repo,rev,env,progress):
    src=dest/'upstream'
    record=checkout(home,src,repo,rev,progress)
    env.pop('SETUPTOOLS_SCM_PRETEND_VERSION',None)
    env.pop('LAB_AXPY_IMPORT_PATCH',None)
    # A source ZIP contains no .git. The commit is authoritative, not a fabricated release.
    env.update(LAB_COMMIT=rev,LAB_SELECTED_SRC=str(src/'src'),
               PYTHONPATH=os.pathsep.join([str(src/'src'),str(Path(__file__).resolve().parent)]),
               PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    progress('源码就绪 · '+repo+' @ '+rev[:12]+' · '+('命中缓存' if record['cache_hit'] else '本次下载'))
    return src,record

def pytest_sessionfinish(session,exitstatus):
    """If the upstream suite imports the library it must see our checkout too."""
    import sys
    for package in LIBS.values():
        if package in sys.modules:verify(sys.modules[package])
