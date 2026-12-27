"""Public documentation snapshots. GitHub HTML is parsed to inert text blocks."""
import re,time,threading
from html.parser import HTMLParser
from urllib.parse import quote
import discovery as d

class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks=[]
        self.parts=[]
        self.kind='p'
        self.skip=0

    def flush(self):
        text=''.join(self.parts).strip()
        if text:self.blocks.append([self.kind,text])
        self.parts=[]

    def handle_starttag(self,tag,attrs):
        if tag in ('script','style','svg','iframe'):self.skip+=1
        if not self.skip and tag in ('h1','h2','h3','p','li','pre','tr','br'):
            self.flush()
            self.kind=tag
        if tag in ('td','th'):self.parts.append(' | ')

    def handle_endtag(self,tag):
        if tag in ('script','style','svg','iframe'):self.skip=max(0,self.skip-1)
        if tag in ('h1','h2','h3','p','li','pre','tr'):
            self.flush()
            self.kind='p'

    def handle_data(self,data):
        if not self.skip:self.parts.append(data)

def assess(blocks,files,deep,complete,release):
    checks=[]
    def add(group,label,evidence,missing=False,applicable=True):
        state='不适用' if not applicable else '有证据' if evidence else '缺失' if missing else '未确认'
        checks.append(dict(group=group,label=label,state=state,evidence=evidence if applicable else None))
    for label,pattern in [('用途','overview|introduction|简介|介绍|library|framework'),('安装','install|安装'),('快速使用','quick.?start|usage|快速|用法'),('硬件环境','gpu|cuda|nvidia|硬件|accelerator'),('依赖','requirements|dependenc|依赖|prerequisite'),('许可','licen[cs]e|许可')]:
        add('README 自述',label,next((str(i) for i,(_,t) in enumerate(blocks) if re.search(pattern,t,re.I)),None),not blocks)
    for label,pattern in [('测试','(^|/)(tests?|unittests?)(/|$)'),('基准','(^|/)(benchmarks?|bench)(/|$)'),('示例','(^|/)(examples?|tutorials?)(/|$)'),('构建与依赖','requirements.*txt|pyproject.toml|setup.py|CMakeLists.txt|Makefile|package.json'),('持续集成','^(.github/workflows/|.gitlab-ci.yml)'),('许可证','^licen[cs]e')]:
        add('工程文件',label,next((p for p in files if re.search(pattern,p,re.I)),None),complete)
    add('工程文件','发布版本',release and release.get('url'),release=={})
    for label,pattern in [('算子入口','/(ops|operators|kernels|level1)/'),('正确性测试','(^|/)tests?/.*(test_|accuracy|correct)'),('性能基准','(^|/)(benchmark|bench|perf)'),('参考实现','(reference|ref_impl|torch_ref)')]:
        add('算子文件线索',label,next((p for p in files if re.search(pattern,p,re.I)),None),complete,deep)
    return checks

def fetch(name,meta,tree):
    page=d.public_page(d.ORG+'/'+name)
    route=page['codeViewRepoRoute']
    repo=page['codeViewLayoutRoute']['repo']
    if repo['name']!=name or repo['ownerLogin']!=d.ORG or not repo['public']:raise ValueError('仓库身份不匹配')
    ref=route['refInfo']
    sha=ref['currentOid']
    if not d.SHA.fullmatch(sha) or ref['name']!=meta['branch']:raise ValueError('默认分支变化')
    docs=route['overview']['overviewFiles']
    readme=next((x for x in docs if x['tabName']=='README'),None)
    doc=Document()
    top=[i['path'] for i in route['tree']['items']]
    if readme:
        if not readme.get('richText') or readme.get('errorMessage'):raise ValueError('README 正文未加载')
        doc.feed(readme['richText'])
        doc.flush()
    elif any(re.match('^readme(\\.|$)',p,re.I) for p in top):raise ValueError('未取到 README')
    commits=d.public_page(d.ORG+'/'+name+'/commits/'+quote(ref['name'],safe='')+'/')
    commit=commits['commitsRefRoute']['commitGroups'][0]['commits'][0]
    if commit['oid']!=sha:raise ValueError('提交不匹配')
    release={}
    issue=''
    if (page['sidebarAbout']['sections'].get('releases') or {}).get('releaseCount'):
        try:
            import xml.etree.ElementTree as ET
            url='https://github.com/'+d.ORG+'/'+name+'/releases'
            class Fixed(d.urllib.request.HTTPRedirectHandler):
                def redirect_request(self,*args,**kw):return None
            with d.urllib.request.build_opener(Fixed).open(url+'.atom',timeout=12) as response:
                raw=response.read(2000001)
            if len(raw)>2000000 or b'<!ENTITY' in raw:raise ValueError('发布源异常')
            entry=ET.fromstring(raw).find('{*}entry')
            release=dict(tag=entry.findtext('{*}id').split('/')[-1],date=entry.findtext('{*}published') or entry.findtext('{*}updated'),date_kind='发布' if entry.findtext('{*}published') else '更新',url=url)
        except Exception as exc:
            issue='发布版本未核实 · '+d.reason(exc)
            release=None
    deep=name in d.DEEP
    complete=deep and tree.get('commit')==sha and 'evidence' in tree
    files=tree['evidence'] if complete else top
    license_id=next((r['tabName'] for r in docs if r['path'].lower().startswith('license')),None)
    return dict(sha=sha,branch=ref['name'],pushed=meta['pushed'],message=commit['shortMessage'],
        committed=commit['committedDate'],release=release,license=license_id,
        blocks=doc.blocks,readme=readme and readme['path'],fetched_at=int(time.time()),
        release_error=issue,complete=complete,
        checks=assess(doc.blocks,files,deep,complete,release))

class Profiles:
    def __init__(self,folder):
        self.folder=folder
        self.lock=threading.Lock()
        self.priority=None
        self.retry={}

    def path(self,name):
        import hashlib
        return self.folder/(hashlib.sha256(name.encode()).hexdigest()+'.json')

    def get(self,name,meta):
        data=d.read_json(self.path(name),{})
        data['stale']=bool(data.get('error') or data.get('pushed')!=meta.get('pushed') or data.get('branch')!=meta.get('branch') or time.time()-data.get('fetched_at',0)>86400)
        return data

    def update(self,name,meta,tree):
        old=self.get(name,meta)
        try:
            value=fetch(name,meta,tree)
            if value.get('release_error'):
                value['previous_release']=old.get('release') or old.get('previous_release')
                self.retry[name]=time.time()+900
        except Exception as exc:
            self.retry[name]=time.time()+600
            value=dict(old,error=d.reason(exc),failed_at=int(time.time()))
        d.save_json(self.path(name),value)

    def schedule(self,index,priority=None):
        if index.offline:return
        if priority:self.priority=priority
        if not self.lock.acquire(False):return
        def worker():
            try:
                pending=list(index.visible_repos or index.data['repos'])
                while pending:
                    if index.busy and index.visible_repos is None:
                        time.sleep(1)
                        continue
                    name=self.priority if self.priority in pending else pending[0]
                    pending.remove(name)
                    meta=(index.visible_repos or index.data['repos']).get(name)
                    if not meta or not d.valid_name(name) or self.retry.get(name,0)>time.time():continue
                    tree=index.data['trees'].get(name,{})
                    old=self.get(name,meta)
                    if old['stale'] or old.get('release_error') or (not old.get('complete') and tree.get('evidence') and name in d.DEEP and tree.get('commit')==old.get('sha')):
                        self.update(name,meta,tree)
                        time.sleep(1)
            finally:self.lock.release()
        threading.Thread(target=worker,daemon=True).start()
