"""Read-only discovery of public upstream metadata. Never import downloaded code."""
import ast, hashlib, json, os, re, threading, time, urllib.request, urllib.error, zipfile, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ORG='flagos-ai'
CATEGORIES=json.loads(Path(__file__).with_name('classification.json').read_text('utf8'))
DEEP=frozenset('FlagGems FlagBLAS FlagAttention FlagAudio FlagCV FlagFFT FlagGems-sglang FlagGems-vllm FlagOmni FlagPeakOps FlagRAND FlagSparse FlagTensor FlagTrain'.split())
PIN='v5.4.0'
import http.client, socket, ssl, gzip, zlib, io
VALID=re.compile(r'[A-Za-z0-9_.-]{1,95}')
SYMBOL=re.compile('[A-Za-z][A-Za-z0-9_]{0,86}')
SHA=re.compile('[0-9a-f]{40}')
# One adapter for a family of *pure* domain-safe torch.Tensor -> torch.Tensor functions.
# Operator names are derived from the release, not from this list.
UNARY=set('abs neg sin cos atan erf erfc floor ceil round trunc frac exp expm1 square sign tan sinh cosh asinh tanh sigmoid'.split())
SKIP=set('accuracy config common generic helper helpers setup utils accuracy_utils conftest test benchmark version import init registry dispatch backend benchmark_recorder profile common_utils api contract integration backend_registration installation setup_build device correctness performance utils_test correctness_compat correctness_proxy'.split())

def read_json(path,default):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (ValueError,OSError):return default

def save_json(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,delete=False) as f:
        json.dump(data,f,ensure_ascii=False,separators=(',',':'))
    Path(f.name).replace(path)

def valid_name(n):
    return isinstance(n,str) and bool(VALID.fullmatch(n)) and n not in ('.','..')

def manifest(z,sha):
    """Build the offline index only from the exact approved release. No imports."""
    if hashlib.sha256(z.read_bytes()).hexdigest()!=sha:raise ValueError('本地包校验失败')
    with zipfile.ZipFile(z) as ar:
        root='FlagGems-5.4.0/'
        files={f[len(root):]:f for f in ar.namelist() if f.startswith(root) and not f.endswith('/')}
        def parse(p):return ast.parse(ar.read(files[p]).decode('utf8'))
        def pairs():
            for t in ast.walk(parse('src/flag_gems/__init__.py')):
                if isinstance(t,ast.Tuple) and len(t.elts)>1 and isinstance(t.elts[0],ast.Constant) and isinstance(t.elts[1],ast.Name):
                    a,b=t.elts[:2]
                    if b.id==a.value:yield b.id
        names=set(pairs())
        paths={k:'' for k in files if k.startswith(('src/flag_gems/ops/','src/flag_gems/fused/','tests/','benchmark/')) and k.endswith('.py')}
        approved=[]
        for name in sorted(names & UNARY):
            src='src/flag_gems/ops/'+name+'.py'
            test='tests/test_'+name+'.py'
            bench='benchmark/test_'+name+'.py'
            if {src,test,bench}<=files.keys() and any(isinstance(f,ast.FunctionDef) and f.name=='test_'+name for f in parse(test).body):
                if ('GEMS '+name.upper()+'"') in ar.read(files[src]).decode():approved.append(name)
        return {'version':PIN,'digest':sha,'ops':index_paths(paths),'examples':example_files(dict.fromkeys(files,'')),'unary':approved}

def attach(catalog,seed,expected):
    out=dict(catalog)
    if seed.get('version')!=PIN or seed.get('digest')!=expected:return out
    for k in sorted(set(seed.get('unary',[])) & UNARY):
        it=seed['ops'].get(k,{})
        if k in out or not all(it.get(t) for t in ('source','test','benchmark')):continue
        if it['test']!='tests/test_'+k+'.py' or it['source']!='src/flag_gems/ops/'+k+'.py':continue
        out[k]=dict(library='FlagGems',name=k,category='一元运算',description='对每个元素执行 torch.'+k+'(x)，与同一输入的 FlagGems 实现核对。',dtypes=['float32'],shapes=catalog['softmax']['shapes'],official_test=it['test']+'::test_'+k,benchmark=it['benchmark'],source=it['source'],verified=False,adapter='unary')
    return out

def index_paths(paths):
    """Candidate names, not a claim that all matching files are callable operators."""
    ops={}
    for path,sha in sorted(paths.items()):
        if not path.isascii() or len(path)>265 or not all(valid_name(p) for p in path.split('/')):continue
        parts=path.lower().split('/')
        if any(p in parts for p in ('third_party','vendor','external','build','.github','docs','examples','tutorials','benchmarks_old')):continue
        stem,sep,ext=parts[-1].rpartition('.')
        if not sep or ext not in ('py','cc','cpp','cu','c','hip','cppm','cxx'):continue
        section=set(parts[:-1])
        if section & {'tests','test','unittests','unit_tests','gtest'} and (stem.startswith('test_') or stem.endswith('_test')):
            kind='test'
        elif section & {'benchmark','benchmarks','bench','perf','perf_tests'}:
            kind='benchmark'
        elif section & {'ops','operators','fused','kernels','ops_impl','level1','level2','level3'} and not section & {'tests','test','backend','backends','runtime','experimental_tests'}:
            kind='source'
        else:continue
        op=re.sub(r'^(test_|bench_|benchmark_)|(_test|_benchmark|_bench)$','',stem)
        if not SYMBOL.fullmatch(op) or op in SKIP or op.startswith(('test_','utils_','conftest','benchmark_','accuracy_utils','backend_')):continue
        record=ops.setdefault(op,{})
        if kind not in record or len(path)<len(record[kind]):
            record[kind]=path
            record[kind+'_hash']=sha
    return {k:v for k,v in ops.items() if 'test' in v or 'source' in v and 'benchmark' in v}

def example_files(paths):
    # File paths only. Never download notebooks or parse their outputs.
    skip={'third_party','vendor','external','build','node_modules','venv','.venv','__pycache__','.ipynb_checkpoints'}
    examples={}
    for path,sha in sorted(paths.items()):
        if not path.isascii() or len(path)>265 or not all(valid_name(p) for p in path.split('/')):continue
        parts=path.lower().split('/')
        if set(parts)&skip or parts[-1].startswith(('_','test_')):continue
        if parts[-1].endswith('.ipynb') or (set(parts[:-1])&{'demo','demos','example','examples','tutorials','samples'} and parts[-1].endswith(('.py','.cpp','.cu','.sh','.cc','.c','.ipynb'))):
            examples[path]=sha
        if len(examples)>=400:break
    return examples

def extract_tree(data):
    if isinstance(data,dict) and data.get('truncated'):
        raise ValueError('GitHub 截断文件列表，本次未覆盖索引')
    if not isinstance(data,dict) or not SHA.fullmatch(str(data.get('sha',''))) or not isinstance(data.get('tree'),list):
        raise ValueError('GitHub 文件列表缺少版本号或目录项')
    paths={x['path']:x['sha'] for x in data['tree'] if isinstance(x,dict) and x.get('type')=='blob' and isinstance(x.get('path'),str) and SHA.fullmatch(str(x.get('sha','')))}
    if not paths:raise ValueError('空目录，未覆盖本地快照')
    return dict(ref=data['sha'],ops=index_paths(paths),examples=example_files(paths))

def listed(page):
    result={}
    for item in page:
        if not isinstance(item,dict) or not valid_name(item.get('name')) or item.get('full_name')!=ORG+'/'+item['name'] or item.get('private'):continue
        name=item['name']
        branch=item.get('default_branch','')
        if not isinstance(branch,str) or not all(valid_name(p) for p in branch.split('/')):continue
        result[name]=dict(branch=branch,pushed=str(item.get('pushed_at',''))[:25],about=' '.join(str(item.get('description') or '').split())[:180],archived=bool(item.get('archived')),fork=bool(item.get('fork')))
    return result

class PayloadError(ValueError):pass
class LargeTreeBreak(PayloadError):pass
class SizeLimit(ValueError):pass
_TRACE=threading.local()
def trace_fields(**fields):
    row=getattr(_TRACE,'attempt',None)
    if row is not None:row.update(fields)

def trace_attempt(url,n,encoding):
    fn=getattr(_TRACE,'record',None)
    row=dict(endpoint=url[:256],attempt=n,encoding=encoding)
    started=time.monotonic()
    _TRACE.attempt=row
    def finish(err=None):
        _TRACE.attempt=None
        row['ms']=round((time.monotonic()-started)*1000)
        if err is not None:
            if isinstance(err,urllib.error.HTTPError):row['status']=err.code
            row['error']=reason(err)
        if fn:fn(row)
    finish.received=lambda:row.get("received",0)
    return finish

def keep_report(folder,report):
    """Small local history; writing a diagnostic must not invalidate a good index."""
    path=folder/'sync-history.json'
    prior=read_json(path,[])
    if not isinstance(prior,list): prior=[]
    save_json(path,[report]+prior[:7])


def parse_reply(r,limit):
    length=r.headers.get('Content-Length','')
    if length.isdigit() and int(length)>limit:raise SizeLimit('目录超过本机读取上限，请单独检查此库或浏览上游')
    expected=int(length) if length.isdigit() else None
    trace_fields(status=getattr(r,'status',None),expected=expected,received=0,
                 actual_encoding=r.headers.get('Content-Encoding','identity')[:24])
    chunks=[];size=0
    try:
        while size<=limit:
            part=r.read(min(65536,limit+1-size))
            if not part:break
            chunks.append(part)
            size+=len(part)
            trace_fields(received=size)
    except http.client.IncompleteRead as e:
        size+=len(e.partial)
        trace_fields(received=size)
        raise PayloadError('传输中断，已收到 '+str(size)+' 字节，未使用残缺数据') from e
    except OSError as e:
        if not size:raise
        raise PayloadError('读取响应时中断（'+type(e).__name__+'），已收到 '+str(size)+' 字节') from e
    if size>limit:raise SizeLimit('目录超出读取上限，请单独检查此库')
    if expected is not None and expected!=size:
        raise PayloadError('GitHub 响应传输不完整：收到 '+str(size)+' / '+str(expected)+' 字节')
    raw=b''.join(chunks)
    enc=r.headers.get('Content-Encoding','identity').lower().strip()
    if enc in ('gzip','x-gzip'):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:raw=stream.read(limit+1)
        except (EOFError,gzip.BadGzipFile,zlib.error) as e:raise PayloadError('GitHub 压缩响应不完整或已损坏') from e
        if len(raw)>limit:raise SizeLimit('解压后目录超出大小限制')
    elif enc not in ('identity',''):raise PayloadError('GitHub 返回不支持的压缩格式，请检查代理')
    if not raw.strip():raise PayloadError('GitHub 返回空内容，请重试')
    if raw.lstrip().startswith(b'<') or 'text/html' in r.headers.get('Content-Type','').lower():
        raise PayloadError('收到网页而非 GitHub API 数据，请检查 WSL 代理或网络登录页')
    try:parsed=json.loads(raw)
    except (UnicodeError,json.JSONDecodeError) as ex:raise PayloadError('GitHub 返回的 JSON 损坏或不完整，请重试') from ex
    trace_fields(decoded=len(raw))
    budget=r.headers.get('X-RateLimit-Remaining','60')
    return parsed,int(budget) if budget.isdigit() else 60

# Shared by the inventory and its tree workers. Respect the server's reset window.
_resume_at=0
def observe_quota(headers):
    global _resume_at
    if not headers:return
    try:
        left=int(headers.get('X-RateLimit-Remaining',60))
        reset=int(headers.get('X-RateLimit-Reset',0))
        delay=int(headers.get('Retry-After',0))
    except (ValueError,TypeError):return
    now=int(time.time())
    if left<=4 or delay>0:
        _resume_at=max(_resume_at,reset+5 if left<=4 and reset>now else 0,now+max(60,delay))

def request_json(url,limit):
    class Fixed(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kw):return None
    req=urllib.request.Request('https://api.github.com/'+url,headers={'User-Agent':'FlagOS-Lab-Catalog/2','Accept':'application/vnd.github+json','Accept-Encoding':getattr(_TRACE,'encoding','gzip')})
    if _resume_at>time.time():raise ValueError('GitHub 请求限流，等待自动恢复')
    try:
        with urllib.request.build_opener(Fixed()).open(req,timeout=14) as resp:
            observe_quota(resp.headers)
            return parse_reply(resp,limit)
    except urllib.error.HTTPError as exc:
        observe_quota(exc.headers)
        raise


def transient(e):
    if isinstance(e,urllib.error.HTTPError):return e.code in (408,500,502,503,504)
    if isinstance(e,urllib.error.URLError):e=e.reason
    if isinstance(e,ssl.SSLCertVerificationError):return False
    return isinstance(e,(TimeoutError,ConnectionError,PayloadError,http.client.IncompleteRead,socket.gaierror,ssl.SSLEOFError))

def get_json(url,limit):
    # Keep the same bounded retry; change the wire representation after a short read.
    for n,encoding in enumerate(('gzip','identity'),1):
        _TRACE.encoding=encoding
        finish=trace_attempt(url,n,encoding)
        try:
            value,quota=request_json(url,limit)
            trace_fields(quota=quota)
            finish()
            return value,quota
        except Exception as ex:
            finish(ex)
            if '/git/trees/' in url and isinstance(ex,PayloadError) and finish.received()>500000:
                raise LargeTreeBreak(str(ex)) from ex
            if n==2 or not transient(ex):raise
            if isinstance(ex,urllib.error.HTTPError):ex.close()
        finally:_TRACE.encoding='gzip'
        time.sleep(0.75)

def public_page(path):
    # Fixed host, public HTML only. Never evaluate JavaScript.
    class Fixed(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kw):return None
    for attempt in range(2):
        try:
            with urllib.request.build_opener(Fixed).open('https://github.com/'+path,timeout=15) as r:
                raw=r.read(5000001)
                if len(raw)>5000000 or (r.headers.get('Content-Length') and len(raw)!=int(r.headers['Content-Length'])):
                    raise PayloadError('网页长度异常')
                match=re.search(r'react-app.embeddedData">(.+?)</script>',raw.decode(),re.S)
                if not match:raise PayloadError('网页结构变化')
                return json.loads(match[1])['payload']
        except urllib.error.HTTPError:raise
        except (OSError,http.client.HTTPException,ValueError):
            if attempt:raise
            time.sleep(1)

def web_inventory(previous,read=public_page):
    out={}
    for page in range(1,51):
        data=read('orgs/'+ORG+'/repositories?page='+str(page))['orgReposPageRoute']
        if page==1:pages,total=data['pageCount'],data['repositoryCount']
        if data.get('errorMessage') or (pages,total)!=(data['pageCount'],data['repositoryCount']) or not data['repositories']:
            raise PayloadError('GitHub 网页分页变化')
        for row in data['repositories']:
            n=row['name']
            if not valid_name(n) or n in out or row['owner']!=ORG or not row['type'].startswith('Public'):
                raise PayloadError('网页仓库归属或唯一性校验失败')
            old=previous.get(n,{})
            branch=old.get('branch')
            archived='archive' in row['type'].lower()
            if not branch:
                repo=read(ORG+'/'+n)['codeViewLayoutRoute']['repo']
                if repo['ownerLogin']!=ORG or repo['name']!=n or not repo['public']:raise PayloadError('仓库不匹配')
                branch=repo['defaultBranch']
                archived=repo['isArchived']
            pushed=row['lastUpdated']['timestamp'].split('.')[0].rstrip('Z')+'Z'
            out[n]=listed([dict(name=n,full_name=ORG+'/'+n,default_branch=branch,
                pushed_at=pushed,description=row.get('description'),archived=archived,fork=row['isFork'])])[n]
            summary=out[n]['about']
            if summary.endswith('…') and old.get('about','').startswith(summary[:-1]):
                out[n]['about']=old['about']
            out[n]['source']='web'
        if page==pages:break
    if page!=pages or len(out)!=total or 'FlagGems' not in out:raise PayloadError('网页名单未通过完整性检查')
    return out

def inventory(fetch):
    # A full page fits most organisations. Preserve the last complete inventory on failure.
    result={};remaining=60
    size=100
    for page in range(1,51):
        path='orgs/'+ORG+'/repos?per_page='+str(size)+'&page='+str(page)
        try:batch,remaining=fetch(path,3000000)
        except Exception as e:
            if isinstance(e,urllib.error.HTTPError):e.close()
            raise ValueError('第 '+str(page)+' 页：'+reason(e)) from e
        if isinstance(batch,list) and not batch and page>1:break
        if not isinstance(batch,list) or not batch:raise ValueError('仓库列表为空或不完整')
        current=listed(batch)
        if not current or result.keys()&current.keys() or len(current)!=len(batch):
            raise ValueError('第 '+str(page)+' 页仓库数据重复或缺少必要信息，未覆盖旧目录')
        result.update(current)
        if len(batch)<size:break
        if remaining<=1:raise ValueError('GitHub 额度不足以核对其余分页')
    else:raise ValueError('分页数量超出检查范围')
    if not result or 'FlagGems' not in result:raise ValueError('不是预期的 FlagOS 组织目录')
    return result,remaining

def traced(fetch,record):
    def call(path,limit):
        old=getattr(_TRACE,'record',None)
        _TRACE.record=record
        try:return fetch(path,limit)
        finally:_TRACE.record=old
    return call

def split_tree(base,ref,fetch,cache=None):
    # Only after a large transfer broke. Lock every child to the root's object id.
    def checked(obj,expected=None):
        if not isinstance(obj,dict) or obj.get('truncated') is not False or not isinstance(obj.get('tree'),list):
            raise ValueError('分目录读取不完整，未替换旧索引')
        if not SHA.fullmatch(str(obj.get('sha',''))) or (expected and expected!=obj['sha']):
            raise ValueError('目录版本不一致，未替换旧索引')
        seen=set()
        for x in obj['tree']:
            if not isinstance(x,dict) or not SHA.fullmatch(str(x.get('sha',''))) or x.get('type') not in ('tree','blob','commit'):
                raise ValueError('目录项不完整，保留旧索引')
            path=x.get('path')
            if not isinstance(path,str) or len(path)>2048 or path in seen or any(p in ('','.','..') for p in path.split('/')):
                raise ValueError('目录路径无效或重复，保留旧索引')
            seen.add(path)
        return obj['tree']
    root,left=fetch(base+ref,1200000)
    if root.get('truncated'):raise ValueError('根目录被截断，已保留旧索引')
    top=checked(root)
    dirs=[x for x in top if x['type']=='tree']
    if cache is None and len(dirs)>32:raise ValueError('根目录超过分目录请求预算，保留原索引')
    if any('/' in x['path'] for x in top):raise ValueError('根目录层级错误')
    rows=[x for x in top if x['type']=='blob']
    # Bound total API use, including retries on oversized subtrees.
    pending=[(x['path'],x['sha']) for x in dirs]
    budget=32
    while pending:
        if cache is None and left<len(pending)+4:raise ValueError('分目录检查的 GitHub 额度不足，保留旧索引，请稍后重试')
        prefix,sha=pending.pop(0)
        part=cache/(sha+'.json') if cache is not None else None
        cached=read_json(part,None) if part else None
        if cached:
            try:
                children=checked(cached,sha)
                if cached['shallow']:
                    pending.extend((prefix+'/'+c['path'],c['sha']) for c in children if c['type']=='tree')
                rows.extend(dict(type='blob',path=prefix+'/'+c['path'],sha=c['sha']) for c in children if c['type']=='blob')
            except (KeyError,ValueError,TypeError):pass
            else:
                if len(rows)>400000:raise ValueError('文件数量超限')
                continue
        shallow=False
        if left<=4:raise ValueError('分目录扫描暂停，等待 GitHub 额度恢复')
        if budget<=0:raise ValueError('分目录请求超过预算，保留旧索引')
        budget-=1
        try:
            obj,left=fetch(base+sha+'?recursive=1',12*1024*1024)
            if obj.get('truncated') and obj.get('sha')==sha:
                raise LargeTreeBreak('子目录截断')
        except (SizeLimit,LargeTreeBreak):
            if budget<=0 or left<=5:raise ValueError('分目录额度不足')
            budget-=1
            obj,left=fetch(base+sha,1200000)
            shallow=True
            children=checked(obj,sha)
            if any('/' in c['path'] for c in children):raise ValueError('子目录层级错误')
            pending.extend((prefix+'/'+c['path'],c['sha']) for c in children if c['type']=='tree')
        children=checked(obj,sha)
        if part:
            save_json(part,dict(sha=sha,truncated=False,shallow=shallow,
                tree=[{k:c[k] for k in ('type','path','sha')} for c in children]))
        for child in children:
            if child['type']=='blob':
                rows.append(dict(type='blob',path=prefix+'/'+child['path'],sha=child['sha']))
                if len(rows)>400000:raise ValueError('文件数量超出限制，保留旧索引')
    return dict(tree=rows,sha=root['sha'],truncated=False)

def scan_repo(name,meta,fetch,cache=None):
    from urllib.parse import quote
    if not valid_name(name):raise ValueError('库名无效')
    if name not in DEEP:raise ValueError('未开放深度扫描')
    base='repos/'+ORG+'/'+name+'/git/trees/'
    commit=meta.get('pinned')
    ref=quote(commit or meta['branch'],safe='')
    try:
        limit=12*1024*1024
        data,_=fetch(base+ref+'?recursive=1',limit)
        if data.get('truncated'):
            raise LargeTreeBreak('上游截断目录')
    except (LargeTreeBreak, SizeLimit):
        data=split_tree(base,ref,fetch,cache)
    evidence=[x['path'] for x in data['tree'] if x.get('type')=='blob' and re.search(r'test|bench|perf|example|tutorial|requirements|pyproject|setup.py|cmakelists|makefile|package.json|workflows|gitlab-ci|licen[cs]e|ops/|operators/|kernels/|level1/|reference|ref_impl|torch_ref',x['path'],re.I)]
    return dict(**extract_tree(data),evidence=evidence,commit=commit,origin='github-tree',entries=len(data['tree']),when=int(time.time()),pushed=meta['pushed'],branch=meta['branch'])

def difference(before,after):
    prev=before['ops'] if before else {}
    current=after['ops']
    fresh=sorted(current.keys()-prev.keys()) if before else []
    changed=sorted(x for x in current.keys()&prev.keys() if any(prev[x].get(y) and current[x].get(y) and prev[x][y]!=current[x][y] for y in ('source_hash','test_hash','benchmark_hash')))
    return dict(added=fresh,changed=changed,missing=sorted(prev.keys()-current.keys()) if before else [])

def scan_set(data,now,manual=False):
    # Always inventory all repositories. Schedule deeper scans by freshness and budget.
    order=[]
    for name,meta in data['repos'].items():
        old=data['trees'].get(name)
        if name not in DEEP or meta['archived']:continue
        if old and 'evidence' in old and name not in data.get('errors',{}) and now-old.get('when',0)<7*86400 and old['pushed']==meta['pushed'] and old['branch']==meta['branch'] and not (manual and name in ('FlagGems','FlagBLAS')): continue
        order.append((0 if name in ('FlagGems','FlagBLAS','FlagSparse','FlagAttention') else 1,0 if old and old.get('pushed')!=meta['pushed'] else 1,1 if name in data.get('errors',{}) else 0,data.get('attempted',{}).get(name,0),name))
    return [x[-1] for x in sorted(order)]

def init_snapshot(seed):
    data=dict(schema=1,updated=0,repos={},trees={},events=[],attempted={},errors={})
    for name,raw in seed.get('repositories',{}).items():
        if valid_name(name):data['repos'][name]=raw
    if seed.get('ops'):
        data['repos'].setdefault('FlagGems',dict(branch='master',pushed='',about='',archived=False))
        data['trees']['FlagGems']=dict(ref=PIN,when=0,pushed='',branch='',examples=seed.get('examples',{}),ops=seed['ops'])
    for name,raw in seed.get('trees',{}).items():
        if name in data['repos']:data['trees'][name]=raw
    return data

def reason(e):
    if isinstance(e,urllib.error.HTTPError):
        code=e.code;h=e.headers or {}
        if code==429 or code==403 and (h.get('X-RateLimit-Remaining')=='0' or h.get('Retry-After')):
            extra=''
            if str(h.get('Retry-After','')).isdigit():extra='，'+h.get('Retry-After')+' 秒后重试'
            elif str(h.get('X-RateLimit-Reset','')).isdigit():
                extra='，约 '+time.strftime('%H:%M',time.localtime(int(h.get('X-RateLimit-Reset'))))+' 恢复'
            return 'GitHub HTTP '+str(code)+' · 请求额度受限'+extra
        label={403:'访问被拒绝，请检查网络和请求额度',404:'找不到公开仓库、分支或文件',409:'仓库为空或提交冲突',422:'分支或目录请求无效',500:'GitHub 内部错误',502:'网关错误',503:'服务暂不可用',504:'网关超时'}
        return 'GitHub HTTP '+str(code)+' · '+label.get(code,'请求未成功')
    if isinstance(e,urllib.error.URLError):return reason(e.reason) if isinstance(e.reason,Exception) else '无法连接 GitHub，请检查 Ubuntu 网络和代理'
    if isinstance(e,ssl.SSLCertVerificationError):return 'GitHub 证书校验失败，请核对系统时间和代理证书'
    if isinstance(e,ssl.SSLError):return '与 GitHub 的 TLS 连接中断，请检查网络或代理'
    if isinstance(e,socket.gaierror):return '无法解析 GitHub 域名，请检查 DNS 或 WSL 网络'
    if isinstance(e,TimeoutError):return 'GitHub 响应超时，请重试'
    if isinstance(e,PermissionError):return '本地文件权限不足，请检查缓存目录'
    if isinstance(e,OSError) and e.errno==28:return '本地磁盘空间不足，无法保存目录'
    if isinstance(e,(http.client.IncompleteRead,EOFError)):return 'GitHub 响应传输中断，内容不完整'
    if isinstance(e,ConnectionError):return '连接被关闭或重置，请检查 WSL 网络或代理'
    if isinstance(e,(json.JSONDecodeError,UnicodeError)):return '收到的 GitHub 数据不是完整的 JSON'
    if isinstance(e,ValueError):return str(e)[:108] or '目录格式无效（ValueError）'
    if isinstance(e,OSError):return '读取失败（'+type(e).__name__+'），请检查网络或本机存储'
    return '处理目录失败（'+type(e).__name__+'），请单独重试此库'

class Discovery:
    def __init__(self,folder,seed,catalog,fetch=get_json):
        self.folder=folder
        self.path=folder/'index-v1.json'
        self.fetch=fetch
        self.catalog=catalog
        self.guard=threading.RLock()
        self.busy=False
        self.heads={}
        self.msg=''
        self.error=''
        self.visible_repos=None
        self.next_auto=0
        self.revisit={}
        self.periodic=False
        self.launch_checked=False
        self.queue=[]
        self.progress=[]
        self.offline=os.getenv('FLAGOS_LAB_OFFLINE')=='1'
        self.last_attempt=0
        self.report={}
        history=read_json(folder/'sync-history.json',[])
        self.last_full=next((r.get('note','') for r in history if isinstance(r,dict) and r.get('scope')=='all'),'') if isinstance(history,list) else ''
        self.live_log=[]
        self.pins=set(x for x in read_json(folder/'pins.json',[]) if isinstance(x,str))
        old=read_json(self.path,{})
        self.data=old if isinstance(old,dict) and old.get('schema')==1 and all(isinstance(old.get(f),dict) for f in ('repos','trees','errors','attempted')) else init_snapshot(seed)
        self.available={v['library']+'/'+k:k for k,v in catalog.items()}

    def summary(self):
        with self.guard:
            d=dict(self.data,trees={k:v for k,v in self.data['trees'].items() if k in DEEP},
                   errors={k:v for k,v in self.data['errors'].items() if k.split(' · ')[0] in DEEP},
                   events=[e for e in self.data['events'] if e.get('repo') in DEEP or e.get('kind') in ('新仓库','未再列出')])
            if self.busy and self.visible_repos is not None:
                d=dict(d,repos=self.visible_repos,updated=self.visible_time)
            return dict(last_full=self.last_full,next_auto=int(max(_resume_at,self.next_auto)),offline=self.offline,heads=self.heads.copy(),busy=self.busy,message=self.msg,error=self.error,updated=d['updated'],last_attempt=self.last_attempt,
                        queue=self.queue.copy(),progress=self.progress.copy(),check=self.report.copy(),pending=len(scan_set(d,time.time())),events=d['events'][:48],errors=d['errors'],
                        pins=sorted(self.pins),total=len(d['repos']),scanned=len(d['trees']),
                        repos=[dict(name=k,**v,classification=CATEGORIES.get(k),deep=k in DEEP,bundled=d['trees'].get(k,{}).get('bundled',False),count=len(d['trees'].get(k,{}).get('ops',{})),ref=d['trees'].get(k,{}).get('ref'),stale=k in d['trees'] and any(d['trees'][k].get(f)!=v.get(f) for f in ('branch','pushed')),when=d['trees'].get(k,{}).get('when')) for k,v in sorted(d['repos'].items(),key=lambda it:it[0].lower())])

    def records(self):
        saved=read_json(self.folder/'sync-history.json',[])
        with self.guard:
            return dict(running=self.busy,requests=list(self.live_log) if self.busy else [],history=saved[:8] if isinstance(saved,list) else [])

    def items(self,name):
        with self.guard:
            if name not in self.data['repos'] and name not in (self.visible_repos or {}):raise ValueError('库不在官方组织目录中')
            tree=self.data['trees'].get(name,{}) if name in DEEP else {}
            return dict(name=name,entries=tree.get('entries'),origin=tree.get('origin'),when=tree.get('when'),ref=tree.get('ref'),examples=sorted(tree.get('examples',{})),rows=[dict(key=k,local=self.available.get(name+'/'+k),
                **{f:v[f] for f in ('test','benchmark','source') if f in v}) for k,v in tree.get('ops',{}).items()])

    def options(self,action,arg):
        with self.guard:
            if action=='pin' and isinstance(arg,str) and len(arg)<192 and '/' in arg:
                repo,k=arg.split('/',1)
                pins=set(self.pins)
                if arg in pins:pins.remove(arg)
                elif k in self.data['trees'].get(repo,{}).get('ops',{}):pins.add(arg)
                else:raise ValueError('请先同步项目')
                save_json(self.folder/'pins.json',sorted(pins))
                self.pins=pins
            else:raise ValueError('无效设置')

    def automatic(self,name=None):
        # Called by the local status reader. It never waits for GitHub.
        now=time.time()
        with self.guard:
            if self.busy or self.offline or now<_resume_at:return False
            if not self.launch_checked:return False
            if now>=self.next_auto:
                self.periodic=True
                try:return self.start(True)
                finally:self.periodic=False
            if self.error and not self.report.get('saved'):return False
            if name and name in self.data['trees']:
                pending=scan_set(self.data,now)
                if pending and name not in pending:return False
            if name in DEEP and name in self.data['repos'] and now>=self.revisit.get(name,0):
                item=self.data['trees'].get(name,{})
                if now-item.get('when',0)>600 and not self.data['repos'][name].get('archived'):
                    return self.start(True,name)
        return False

    def start(self,manual=False,target=None):
        with self.guard:
            if target is not None and (target not in DEEP or not valid_name(target) or target not in self.data['repos']):raise ValueError('请先同步仓库目录')
            if self.offline or self.busy:return False
            if not manual and self.launch_checked:return False
            self.auto_scope=getattr(self,'periodic',False)
            self.launch_checked=True
            if target:self.revisit[target]=time.time()+600
            else:self.next_auto=time.time()+900
            self.queue=[target] if target else []
            self.progress=[]
            self.busy=True
            self.last_attempt=time.time()
            self.live_log=[]
            self.report={}
            self.msg=('正在读取官方仓库列表' if manual else '启动检查 · 正在读取官方仓库列表') if not target else '正在检查 '+target
            self.error=''
        threading.Thread(target=self.sync,args=(manual,target),daemon=True).start()
        return True

    def remember(self,name,rev,error=''):
        with self.guard:self.heads[name]=dict(commit=rev,error=error,checked=int(time.time()))

    def check_heads(self,target=None,reader=None):
        import latest
        if self.offline:return
        for name in latest.LIBS:
            if target and name!=target:continue
            try:self.remember(name,latest.head(name,reader or self.fetch))
            except Exception as e:self.remember(name,None,str(e)[:180])

    def sync(self,manual=False,target=None):
        with self.guard:
            d={k:(v.copy() if isinstance(v,(dict,list)) else v) for k,v in self.data.items()}
        now=int(time.time())
        started=time.monotonic()
        self.live_log=[]
        def record(row):
            with self.guard:self.live_log.append(row)
        fetch=traced(self.fetch,record)
        checked=[];saved=False
        with self.guard:
            self.error=''
            self.report={}
        stats=dict(started=now,scope=target or 'all',trigger='automatic' if getattr(self,'auto_scope',False) else 'manual' if manual else 'startup')
        events=[]
        ok=0
        phase='读取官方仓库列表'
        def event(repo,kind,ops=None):
            events.append(dict(time=now,repo=repo,kind=kind,ops=ops or []))
        try:
            if target:
                phase='检查 '+target
                self.check_heads(target,fetch)
                if target not in DEEP:raise ValueError('未开放深度扫描')
                todo=[target]
            else:
                web=False
                try:listing,left=inventory(fetch)
                except Exception as err:
                    if self.fetch is not get_json:raise
                    stats['api_error']=reason(err)
                    try:listing,left=web_inventory(d['repos']),0
                    except Exception as fallback:
                        raise ValueError(reason(err)[:65]+' · 网页备用通道：'+reason(fallback)) from fallback
                    web=True
                    stats['source']='github.com'
                    self.msg='GitHub 网页名单已核对，文件索引沿用上次记录'
                for key,meta in listing.items():
                    tag=d['repos'].get(key,{}).get('release')
                    if tag:meta['release']=tag
                if len(listing)<len(d['repos'])*0.65:raise ValueError('上游目录明显不完整，保留原索引')
                if d['repos']:
                    for name in sorted(listing.keys()-d['repos'].keys()):event(name,'新仓库')
                    for name in sorted(d['repos'].keys()-listing.keys()):event(name,'未再列出')
                if left>7:
                    self.check_heads(reader=fetch)
                    left-=2
                for name in ('FlagGems','FlagBLAS'):
                    if name not in listing or left<=5:continue
                    last=d['repos'].get(name,{}).get('release')
                    if last:listing[name]['release']=last
                    try:
                        r,left=fetch('repos/'+ORG+'/'+name+'/releases/latest',640000)
                        tag=r.get('tag_name')
                        if valid_name(tag):
                            listing[name]['release']=tag
                            if last and last!=tag:event(name,'新发布版本',[tag])
                        d['errors'].pop(name+' · release',None)
                    except urllib.error.HTTPError as err:
                        err.close()
                        if err.code!=404:d['errors'][name+' · release']=reason(err)
                    except Exception as err:d['errors'][name+' · release']=reason(err)
                phase='处理 GitHub 仓库目录'
                with self.guard:
                    self.visible_repos={k:v.copy() for k,v in listing.items()}
                    self.visible_time=now
                d['repos']=listing
                d['trees']={k:v for k,v in d['trees'].items() if k in listing}
                d['errors']={k:v for k,v in d['errors'].items() if k in listing or k.endswith(' · release')}
                d['updated']=now
                todo=scan_set(d,now,manual and not getattr(self,'auto_scope',False))[:max(0,min(32,left-4))]
                with self.guard:
                    for project in todo:self.revisit[project]=time.time()+600
                save_json(self.path,d)
            count=0
            with self.guard:self.queue=list(todo)
            with ThreadPoolExecutor(max_workers=2) as executor:
                def scan(name):
                    meta=d['repos'][name].copy()
                    if self.fetch is get_json:
                        history=fetch('repos/'+ORG+'/'+name+'/commits?per_page=1',500000)[0]
                        revision=history[0]['sha']
                        if not SHA.fullmatch(revision):raise ValueError('无效提交')
                        meta['pinned']=revision
                    return scan_repo(name,meta,fetch,self.folder/'parts')
                futures={executor.submit(scan,name):name for name in todo}
                for fut in as_completed(futures):
                    name=futures[fut]
                    d['attempted'][name]=now
                    checked.append(name)
                    with self.guard:self.progress=list(checked)
                    count+=1
                    self.msg='已检查 '+str(count)+' / '+str(len(todo))+' 个仓库 · '+name
                    try:
                        latest=fut.result()
                        prev=d['trees'].get(name)
                        diff=difference(prev,latest)
                        if prev and 'examples' in prev:
                            new_examples=sorted(latest['examples'].keys()-prev['examples'].keys())
                            if new_examples:event(name,'新增示例',new_examples)
                        if prev and prev.get('ref')==PIN:
                            if diff['added']:event(name,'与固定版不同',diff['added'])
                            if diff['missing']:event(name,'上游未匹配',diff['missing'])
                        elif prev:
                            for group,label in [('added','新增候选'),('changed','实现或测试变化'),('missing','未再匹配')]:
                                if diff[group]:event(name,label,diff[group])
                        elif latest['ops']:event(name,'首次建立索引',sorted(latest['ops']))
                        d['trees'][name]=latest
                        d['errors'].pop(name,None)
                        ok+=1
                        
                    except Exception as ex:
                        d['errors'][name]=reason(ex)
                        if isinstance(ex,urllib.error.HTTPError):ex.close()
                    if count%4==0:save_json(self.path,d)
            d['events']=(events+d['events'])[:72]
            phase='保存本机目录'
            save_json(self.path,d)
            with self.guard:
                self.data=d
                saved=True
                self.msg=('检查 '+target if target else '仓库名单已更新')+(' · 文件扫描成功 '+str(ok)+' / '+str(count) if count else ' · 文件索引未复查')
                if ok<count:self.msg+='，失败项保留原索引'
                if not target and web:self.msg='GitHub 网页名单已核对 · 文件索引和已有分支沿用上次记录，等待 API 自动复查'
                elif not target and left<=4:self.error='GitHub 额度不足，已更新仓库名单，源码目录稍后再查。'
        except Exception as e:
            if isinstance(e,urllib.error.HTTPError):e.close()
            with self.guard:
                self.error=phase+'失败：'+reason(e)+'。沿用原目录。'
                if not target and not checked:
                    self.error+=' 本次没有检查各库文件，之前的记录不代表本次失败。'
                self.msg='本次同步未完成，沿用原目录'
        finally:
            try:
                with self.guard:
                    recent=sorted(set(checked)&d['errors'].keys()) if saved else []
                    stats.update(completed=int(time.time()),ms=round((time.monotonic()-started)*1000),
                                 saved=saved,checked=sorted(checked),failed=recent,success=ok,
                                 note=self.msg,problem=self.error,attempts=len(self.live_log),
                                 retries=sum(x['attempt']>1 for x in self.live_log))
                    if not target:self.last_full=self.msg
                    self.report=stats.copy()
                    report=dict(stats,requests=self.live_log[:140])
                try:keep_report(self.folder,report)
                except (OSError,ValueError,TypeError):
                    with self.guard:self.report['log_issue']='无法写入检查日志，请检查本机目录的写入权限。'
            finally:
                with self.guard:
                    if not target and (self.error or stats.get("source")=="github.com"):self.next_auto=max(_resume_at,time.time()+300)
                    self.busy=False
                    self.visible_repos=None
