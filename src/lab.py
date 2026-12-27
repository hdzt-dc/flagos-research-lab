import compat as axpy_compat
import lab_storage
import latest
import discovery, recipes, profiles
import machine
import environments as runtimes
import csv, json, os, platform, subprocess, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
HOME=Path.home()/'.flagos-lab-dev'
SEED=discovery.read_json(ROOT/'seed.json',{})
CATALOG=discovery.attach(json.loads((ROOT/'catalog.json').read_text(encoding='utf8')),SEED,runtimes.GEMS)
BLAS='33195309435dbf73933c4f25553a5c498c2e4629'
INDEX=discovery.Discovery(HOME/'discovery',SEED,CATALOG)
PROFILES=profiles.Profiles(HOME/'profiles')
def restore_catalog(index):
    base=discovery.read_json(ROOT/'bundled-index.json',{})
    if base.get('schema')==1 and all(isinstance(base.get(k),dict) for k in ('repos','trees','errors','attempted')):
        local=index.data
        if not local['updated']:
            index.data=base
            return
        # Only fill gaps. A bundled snapshot is never a successful live check.
        for name,tree in base['trees'].items():
            meta=local['repos'].get(name)
            if not meta or name in local['trees']:continue
            if not tree.get('pushed') or any(meta.get(k)!=tree.get(k) for k in ('branch','pushed')):continue
            if not discovery.SHA.fullmatch(str(tree.get('ref',''))):continue
            local['trees'][name]=dict(tree,bundled=True)
            if '额度' in local['errors'].get(name,''):
                local['errors'].pop(name)

RECIPES=recipes.LocalRecipes(HOME/'recipes',CATALOG,{'FlagGems':discovery.PIN,'FlagBLAS':BLAS})

storage_scan=threading.Lock()
lock=threading.Lock()
status={'message':'等待运行','log':''}

def store():
    # Per-user adapter. Network deployments must supply authenticated, isolated services.
    return lab_storage.LocalStore(HOME)

def data_home():
    return store().root()

def managed_job(fn,*args):
    # All destructive operations and experiment processes share the same user lock.
    try:
        with store().exclusive():
            return fn(*args)
    except Exception as e:
        status.update(stage='error',message=str(e))
        if lock.locked(): finish()

def detect():
    cards=[]
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version,compute_cap,uuid','--format=csv,noheader,nounits'],text=True,timeout=8)
        for i,name,mem,driver,cap,uid in csv.reader(raw.splitlines(),skipinitialspace=True):
            ready=platform.system()=='Linux' and platform.machine()=='x86_64' and 7.5<=float(cap)<=12 and int(driver.split('.')[0])>=570 and int(mem)>=2048
            cards.append(dict(index=i,name=name,memory=int(mem),driver=driver,cap=cap,uid=uid,ready=ready))
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return sorted(cards,key=lambda c:(c['ready'],c['memory']),reverse=True)

def softrows(path,expected=6):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=expected: raise ValueError('Incomplete results')
    for r in rows:
        for k,v in r.items():
            if k!='dtype': r[k]=json.loads(v if v!='True' else 'true')
    return rows

def selection(op,dtype='all',shape='all'):
    spec=CATALOG[op]
    if dtype not in ('all',*spec['dtypes']) or shape not in ('all',*(str(i) for i in range(len(spec['shapes'])))):
        raise ValueError('Invalid test selection')
    return {(f'torch.{d}',*s) for d in spec['dtypes'] if dtype in ('all',d)
            for i,s in enumerate(spec['shapes']) if shape in ('all',str(i))}

def device_key(card):
    import hashlib
    uid=card.get('uid')
    return hashlib.sha256(uid.encode()).hexdigest() if uid else None

def safe_status():
    snap=dict(status)
    if snap.get('message','').endswith('（ABBA）'):snap['stage']='done'
    snap.update(axpy_policy=dict(tasks=axpy_compat.TASKS,cap=axpy_compat.CAP,revision=axpy_compat.REV,patch=axpy_compat.PATCH),busy=lock.locked(),cards=[dict({k:v for k,v in c.items() if k!='uid'},gpu_key=device_key(c)) for c in cards],
                os=platform.system(),wsl=machine.wsl(),now=time.time(),transfer=(sys.platform=='win32' or machine.wsl()),offline_mode=os.getenv('FLAGOS_LAB_OFFLINE')=='1')
    return snap

def finish():
    status['ended']=time.time()
    lock.release()

def stage(which,message):
    if status.get('message')!=message:
        status['last_line']=time.time()
        if which=='prepare':
            status['log']=(status.get('log','')+'[准备] '+message+'\n')[-4500:]
    status.update(stage=which,message=message)

def probe_windows():
    try:
        stage('validate','正在校验显存读写 · 两种模式各四次')
        result=machine.cuda_test()
        (HOME/'checks').mkdir(exist_ok=True,parents=True)
        temp=HOME/'checks'/'probe.tmp'
        temp.write_text(json.dumps(result),encoding='utf8')
        temp.replace(HOME/'checks'/'probe.json')
        status.update(probe=result,stage='done',message='显卡自检完成 · 这不是算子跑分')
    except Exception as ex:
        status.update(message=str(ex),failed_stage=status.get('stage'),stage='error',advice=machine.diagnose(str(ex)))
    finally: finish()

def run(op,card,dtype='all',shape='all',mode='standard',task='run',release=True,revision=None):
    started=time.perf_counter()
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    fetched=None
    dest=HOME/'runs'/(stamp+'-'+op)
    identity=dict(operation=op,task=task,date=stamp,source='尚未加载',commit=None,patch=None,
                  requested_patch=axpy_compat.PATCH if card.get('request_patch') else 'none',applied_patch='unknown',gpu_key=device_key(card),gpu=card.get('name'),dtype=dtype,shape=shape,mode=mode)
    try:
        if task=='inspect':
            report=runtimes.plan(data_home(),CATALOG[op]['library']=='FlagGems',card if card.get("uid") else None,mode,live=True)
            status.update(message='检测完成 · 没有安装组件',report=report,stage='done',log='\n'.join(report['issues']+report['details']+[report['hint']]))
            return
        cases=selection(op,dtype,shape)
        dest.mkdir(parents=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uid'],PYTHONUNBUFFERED='1')
        def call(*args,cwd=dest):
            with (dest/'run.log').open('a',encoding='utf8') as log:
                p=subprocess.Popen(list(map(str,args)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                for line in p.stdout:
                    status['last_line']=time.time()
                    if '--compare' in sys.argv: print(line,end='',flush=True)
                    log.write(line);log.flush()
                    status['log']=(status['log']+line)[-4500:]
                p.stdout.close()
                if p.wait():
                    tail=status['log'].strip().splitlines()
                    raise RuntimeError(tail[-1][-400:] if tail else '进程异常退出，未返回错误详情')
        old=Path.home()/'flaggems-exp'
        py=old/'.venv/bin/python'
        src=old/'source/FlagGems-5.4.0'
        offline=os.environ.get('FLAGOS_LAB_OFFLINE')=='1'
        env.pop('LAB_COMMIT',None)
        env.pop('LAB_SELECTED_SRC',None)
        env.pop('SETUPTOOLS_SCM_PRETEND_VERSION',None)
        gems=CATALOG[op]['library']=='FlagGems'
        if (task=='export' or offline) and gems:env['SETUPTOOLS_SCM_PRETEND_VERSION']='5.4.0'
        compat=False
        if card.get('request_patch') and (offline or op!='axpy' or task not in axpy_compat.TASKS):raise ValueError('仅支持在线 AXPY 准备和单次实验')
        env.pop('LAB_AXPY_IMPORT_PATCH',None)
        if compat and task=='export': env['LAB_AXPY_IMPORT_PATCH']='skip-hopper-gemm-v1'
        identity.update(source='上游提交' if not offline and task!='export' else '离线环境' if offline else '固定版导出',
                        commit=revision,patch=env.get('LAB_AXPY_IMPORT_PATCH'))
        if not offline:
            env.pop('PYTHONPATH',None)
            env.pop('PYTHONHOME',None)
            env.pop('VIRTUAL_ENV',None)
            env.pop('PYTHONOPTIMIZE',None)
        env['PYTHONNOUSERSITE']='1'
        env['PYTHONDONTWRITEBYTECODE']='1'
        repo=CATALOG[op]['library']
        live=not offline and task!='export'
        provenance=None
        if offline:
            if not (gems and py.is_file() and (src/'tests/test_softmax.py').is_file()):
                base=HOME/(('softmax' if gems else op)+'-cu128-v1')
                py=base/'bin/python'
                if not py.exists() or not (base/'installed').is_file():
                    raise RuntimeError('Offline environment incomplete. Installation disabled.')
                src=base/(base/'installed').read_text()
            prep=dict(mode='offline',action='legacy')
        else:
            def progress(message): stage('prepare',message)
            if live:
                progress('正在核对 GitHub · '+repo+' 默认分支最新提交')
                revision=latest.head(repo) if revision is None else revision
                identity['commit']=revision
                latest.check(repo,revision)
                INDEX.remember(repo,revision)
                progress('锁定 '+repo+' @ '+revision[:12])
                import tempfile
                scratch=data_home()/'scratch'
                scratch.mkdir(parents=True,exist_ok=True)
                fetched=tempfile.TemporaryDirectory(prefix='tree-',dir=scratch,ignore_cleanup_errors=True)
                src,provenance=latest.select_source(data_home(),Path(fetched.name),repo,revision,env,progress)
                if not (src/CATALOG[op]['source']).is_file():
                    raise RuntimeError('上游算子实现路径已改变，当前实验方法需重新核对。未回退到旧版本。')
                if gems and not (src/CATALOG[op]['official_test'].split('::')[0]).is_file():
                    raise RuntimeError('上游测试入口已变化，停止运行。没有切回旧版。')
                status['current_commit']=revision
                (dest/'upstream.json').write_text(json.dumps(provenance))
                py,src,prep=runtimes.prepare(data_home(),gems,card,mode,call,env,progress,selected=src)
                identity['runtime_id']=runtimes.runtime_id(py)
                identity['archive_sha256']=provenance['archive_sha256']
                if card.get('request_patch'):
                    identity.update(axpy_compat.apply_online(src,revision,card.get('cap')))
                    env['LAB_AXPY_IMPORT_PATCH']=identity['patch']
                    identity['source']='兼容副本'
                else:
                    identity['applied_patch']='none'
                prep['upstream']=provenance
                progress('验证实际加载版本 · '+repo+' @ '+revision[:12])
            else:
                py,src,prep=runtimes.prepare(data_home(),gems,card,mode,call,env,progress)
        identity.update(commit=revision if live else None,
                        source=('兼容副本' if identity['patch'] else '上游提交') if live else '离线环境 · 来源待核对' if offline else '固定环境')
        if not gems and not live and not offline:
            identity.update(commit=BLAS,patch=env.get('LAB_AXPY_IMPORT_PATCH'))
        before_cuda=time.perf_counter()
        stage('validate','导入算子库并验证 CUDA 计算')
        check="import torch,triton,importlib.metadata as m; print(torch.cuda.get_device_name()); assert torch.__version__=='2.10.0+cu128' and triton.__version__=='3.6.0'; x=torch.ones(16,device='cuda'); assert x.sum().item()==16"
        if live:
            package=latest.LIBS[repo]
            check+="; import latest, "+package+"; latest.verify("+package+")"
            if not gems:check+="; from flag_blas.ops.level1.axpy import saxpy,daxpy"
        elif gems: check+="; import flag_gems; assert m.version('flag-gems')=='5.4.0'"
        else: check+="; from flag_blas.ops.level1.axpy import saxpy,daxpy"
        call(py,'-c',check)
        validated=time.perf_counter()
        prep['seconds']=round(validated-started,3)
        parts={'setup':round(before_cuda-started,3),'cuda':round(validated-before_cuda,3)}
        if not offline:
            base=data_home()/mode/prep['key'] if live else src.parent
            (base/'ready.json').write_text(json.dumps(prep))
            (dest/'preparation.json').write_text(json.dumps(dict(prep,source_record=identity)))
        if task=='export':
            status.update(stage='export')
            status['message']='打包标准环境 · 仅供可信的同平台机器使用'
            name=runtimes.key_for(gems,compat)+'.tar'
            path=data_home()/'packs'/name
            sha=runtimes.export_pack(base,path)
            status.update(stage='done',message='已导出至 '+str(path),log='SHA-256: '+sha)
            return
        if task=='prepare':
            status.update(stage='done',message=identity['source']+' · 环境验证通过 · %.2f 秒 · 未运行正式算子测试'%prep['seconds']+(' · '+repo+' @ '+revision[:12] if live else ''))
            return
        test_start=time.perf_counter()
        if gems:
            stage('verify','运行上游正确性测试 · '+CATALOG[op]['name'])
            if not (src/CATALOG[op]['official_test'].split('::')[0]).is_file():
                raise RuntimeError('上游正确性测试路径已变化，不能沿用现有实验。未使用旧版。')
            call(py,'-m','pytest',*(['-p','latest'] if live else []),'-q',CATALOG[op]['official_test'],'--quick',cwd=src)
        timing_start=time.perf_counter()
        if gems: parts['official']=round(timing_start-test_start,3)
        stage('time','校验所选输入并交替计时')
        call(py,ROOT/('softmax.py' if gems else 'axpy.py'),dest,*([op,dtype,shape] if gems else [dtype,shape]))
        parts['bench']=round(time.perf_counter()-timing_start,3)
        rows=softrows(dest/'softmax_results.csv',len(cases)) if gems else json.loads((dest/'rows.json').read_text())
        if len(rows)!=len(cases) or {(r['dtype'],r['rows'],r['columns']) for r in rows}!=cases or not all(r['correct'] for r in rows):
            raise ValueError('Incomplete or incorrect benchmark results')
        meta=json.loads((dest/'environment.json').read_text())
        if live:
            if meta.get('loaded_commit')!=revision:raise RuntimeError('计时进程未确认本次提交，未写入成绩。')
            meta['flag_gems' if gems else 'flag_blas']=revision
            meta['upstream']=provenance
        meta.update(run_id=dest.name,source_record=identity,phase_seconds=parts,preparation=prep,selection=dict(dtype=dtype,shape=shape),driver=card['driver'],memory_mib=card['memory'],system=platform.system()+' '+platform.release(),date=stamp)
        from report_table import table
        if not offline: print(table(op,rows),flush=True)
        tmp=dest/'result.tmp'
        tmp.write_text(json.dumps(dict(op=op,env=meta,rows=rows),allow_nan=False))
        tmp.replace(dest/'result.json')
        status.update(stage='done',message='已通过数值校验并保存'+(' · '+repo+' @ '+revision[:12] if live else ' · 离线版'),last=stamp,phase_seconds=parts)
        return dict(op=op,env=meta,rows=rows)
    except Exception as e:
        if dest.is_dir():
            try:
                (dest/'failure.json').write_text(json.dumps(dict(identity=identity,phase=status.get('stage'),error=str(e)[-1200:]),ensure_ascii=False),encoding='utf8')
            except OSError:pass
        report_failure(card,identity,e)
    finally:
        try:
            if fetched:fetched.cleanup()
        finally:
            if release: finish()

def report_failure(card,identity,error):
    phase=status.get('stage')
    if card.get('cap')==axpy_compat.CAP and axpy_compat.known_import_failure(identity,phase,error):
        message='FlagBLAS 原版导入失败 · 未生成成绩'
        advice='官方原版加载其他矩阵运算时失败，AXPY 尚未开始。请在「运行版本」选择兼容副本后重试。'
    else:
        message=str(error)
        advice=machine.diagnose(message+'\n'+status['log'])
    status.update(message=message,failed_stage=phase,stage='error',advice=advice)


def compare_modes(op,card,dtype,shape,mode,task):
    """Alternate ABBA, keep failed records out, and never switch to a different input."""
    try:
        other='standard' if mode=='repair' else 'repair'
        for which in (mode,other):
            p=runtimes.plan(data_home(),CATALOG[op]['library']=='FlagGems',card,which,live=True)
            if p['issues']:
                status.update(stage='error',message='未开始对比 · '+which,log='\n'.join(p['issues']))
                return
        stage('prepare','同卡对照 · 为四轮锁定同一个提交')
        revision=None if os.environ.get('FLAGOS_LAB_OFFLINE')=='1' else latest.head(CATALOG[op]['library'])
        sequence=(mode,other,other,mode)
        out=[]
        for i,which in enumerate(sequence):
            if '--compare' in sys.argv: print(f'[{i+1}/4] {which}',flush=True)
            status.update(log=f'[{i+1}/4] {which}\n',stage='prepare',round=i+1,current_mode=which,message='准备同卡对照')
            rec=run(op,card,dtype,shape,which,'run',release=False,revision=revision)
            if not rec:
                status['message']=f'{which} 第 {i+1} 轮失败：'+status['message']
                return
            out.append(rec)
            status['rounds']=[dict(mode=r['env']['preparation']['mode'],seconds=r['env']['preparation']['seconds'],action=r['env']['preparation']['action'],row=r['rows'][0],date=r['env'].get('date','')) for r in out]
        summary=['同卡交替测试完成 · 4 次均通过数值校验，单次准备时间不含正式算子计时']
        for r in out:
            p=r['env']['preparation']
            row=r['rows'][0]
            us=row.get('flaggems_ms',row.get('flagblas_ms'))*1000
            summary.append(f"{p['mode']} / {p['action']}  准备 {p['seconds']:.2f} 秒  算子 {us:.3f} μs  加速比 {row['speedup']:.3f}×")
        status.update(stage='done',message='同卡对照完成 · 4 轮（ABBA）',log='\n'.join(summary))
    except Exception as e:
        status.update(message=str(e),failed_stage=status.get('stage'),stage='error',advice=machine.diagnose(str(e)+'\n'+status['log']))
    finally:
        finish()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def send(self,obj,mime='application/json'):
        data=obj if isinstance(obj,bytes) else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(data)
    def valid(self):
        return self.headers.get('Host')==self.server.address
    def do_GET(self):
        if not self.valid(): return self.send_error(403)
        if self.path=='/': return self.send((ROOT/'index.html').read_bytes(),'text/html')
        if self.path=='/api/v1/storage':
            try:
                if not storage_scan.acquire(False):
                    return self.send(dict(error='正在统计其他页面的存储空间，请稍后刷新。',default=str(HOME)))
                try: snapshot=store().inventory()
                finally: storage_scan.release()
                return self.send(snapshot)
            except (ValueError,OSError,KeyError,TypeError,AttributeError) as ex:
                return self.send(dict(error=str(ex)[:300],default=str(HOME)))
        if self.path=='/state': return self.send(safe_status())
        if self.path=='/storage':
            try:return self.send(machine.storage(data_home()))
            except (OSError,ValueError,TypeError,KeyError):return self.send(machine.storage(HOME))
        if self.path=='/probe':
            p=HOME/'checks/probe.json'
            return self.send(json.loads(p.read_text()) if p.is_file() else None)
        if self.path.startswith('/plan/'):
            parts=self.path.split('/')
            if len(parts)!=5: return self.send_error(400)
            _,_,op,slot,mode=parts
            if op not in CATALOG or mode not in runtimes.MODES: return self.send_error(400)
            card=next((c for c in cards if c['index']==slot),None)
            if not card and slot!='none': return self.send_error(400)
            try:
                return self.send(runtimes.plan(data_home(),CATALOG[op]['library']=='FlagGems',card,mode,live=True))
            except Exception as e: return self.send(dict(issues=[str(e)],details=[],packages=[],disk=machine.storage(HOME)))
        if self.path=='/api/v1/sync-log':return self.send(INDEX.records())
        if self.path=='/registry':
            INDEX.automatic()
            if '--check' not in sys.argv:PROFILES.schedule(INDEX)
            return self.send(INDEX.summary())
        if self.path.startswith('/profile/'):
            name=self.path[len('/profile/'):]
            meta=INDEX.data['repos'].get(name)
            if not meta or not discovery.valid_name(name):return self.send_error(404)
            PROFILES.schedule(INDEX,name)
            return self.send(PROFILES.get(name,meta))
        if self.path.startswith('/registry/'):
            try:
                name=self.path.split('/')[2]
                INDEX.automatic(name)
                return self.send(INDEX.items(name))
            except ValueError:return self.send_error(404)
        if self.path.startswith('/api/v1/recipes/'):
            try:return self.send(RECIPES.get(self.path.split('/')[-1]))
            except (ValueError,OSError):return self.send_error(404)
        if self.path=='/catalog': return self.send(CATALOG)
        if self.path=='/checks':
            return self.send([runtimes.host_issues(c) for c in cards or [None]])
        if self.path=='/failures':
            return self.send([dict(discovery.read_json(p,{}),run_id=p.parent.name) for p in sorted((HOME/'runs').glob('*/failure.json'),reverse=True)[:20]])
        if self.path.startswith('/logs/'):
            key=self.path.split('/')[-1]
            if not discovery.valid_name(key):return self.send_error(400)
            file=HOME/'runs'/key/'run.log'
            return self.send(file.read_text('utf8',errors='replace') if file.is_file() else '没有保存独立日志')
        if self.path=='/history':
            files=sorted((HOME/'runs').glob('*/result.json'),reverse=True)
            results=[]
            for path in files:
                try:
                    r=json.loads(path.read_text(encoding='utf8'))
                    if r['op'] in CATALOG and r['rows'] and r['env']['gpu']: results.append(r)
                except (TypeError,ValueError,KeyError,OSError): continue
            return self.send(results)
        if self.path=='/examples':
            return self.send([json.loads((ROOT/p).read_text(encoding='utf8')) for p in ['previous.json','axpy_sample.json']])
        self.send_error(404)
    def do_POST(self):
        if not self.valid() or self.headers.get('Origin')!='http://'+self.server.address or self.headers.get('X-Lab')!='1': return self.send_error(403)
        if self.path=='/api/v1/storage':
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096: raise ValueError('请求大小不符')
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict): raise ValueError('请求格式不符')
                if not lock.acquire(False): return self.send(dict(error='有实验或管理操作正在进行，请结束后再试。'))
                try:
                    service=getattr(self.server,'storage_service',None)
                    if service is None or service.home!=HOME:
                        service=self.server.storage_service=store()
                    with service.exclusive(): result=service.command(body)
                finally: lock.release()
                return self.send(result)
            except (ValueError,TypeError,KeyError,OSError,RuntimeError) as ex:
                return self.send(dict(error=str(ex)[:300]))
        if self.path=='/ubuntu' and sys.platform=='win32':
            if self.headers.get('Content-Type')!='application/json':return self.send_error(415)
            if self.headers.get('Content-Length')!='2' or self.rfile.read(2)!=b'{}':return self.send_error(400)
            if not INDEX.path.drive.endswith(':') or not ROOT.drive.endswith(':'):return self.send(dict(error='请将开发包解压到本地盘后再运行。'))
            # Only use the installed binary. Never fall back to the Windows installer stub.
            exe=Path(os.environ.get('ProgramFiles','C:/Program Files'))/'WSL/wsl.exe'
            if not exe.is_file():return self.send(dict(error='找不到独立安装的 WSL。请在 Windows 设置中确认版本。'))
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER,r'Software\Microsoft\Windows\CurrentVersion\Lxss') as key:
                    found=False
                    for i in range(winreg.QueryInfoKey(key)[0]):
                        with winreg.OpenKey(key,winreg.EnumKey(key,i)) as distro:
                            try:
                                if winreg.QueryValueEx(distro,'DistributionName')[0]=='Ubuntu' and winreg.QueryValueEx(distro,'Version')[0]==2:
                                    found=True
                                    break
                            except FileNotFoundError:continue
                if not found:return self.send(dict(error='未找到名为 Ubuntu 的 WSL 2 发行版，仍可浏览。'))
                subprocess.Popen([str(exe),'-d','Ubuntu','--cd',str(ROOT.parent),'--','python3','-E','-s','-B',ROOT.name+'/lab.py','--child','/mnt/'+INDEX.path.drive[0].lower()+INDEX.path.as_posix()[1:]],cwd=ROOT.parent)
                return self.send(dict(ok=True))
            except OSError as exc:return self.send(dict(error=str(exc)))
        if self.path in ('/registry','/api/v1/recipes','/api/v1/recipes/validate'):
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:raise ValueError('配置大小不符')
                obj=json.loads(self.rfile.read(size))
                if not isinstance(obj,dict):raise ValueError('格式不符')
                if self.path.startswith('/api/'):
                    config=RECIPES.clean(obj)
                    if self.path.endswith('/validate'):return self.send(config)
                    return self.send(dict(id=RECIPES.put(config),recipe=config))
                if obj.get('action')=='sync':INDEX.start(True,obj.get('repo'))
                else:INDEX.options(obj.get('action'),obj.get('value'))
                return self.send(INDEX.summary())
            except (ValueError,KeyError,OSError,TypeError) as ex:
                return self.send(dict(error=str(ex)[:120]))

        if self.path=='/transfer':
            if not (sys.platform=='win32' or machine.wsl()): return self.send_error(400)
            if not lock.acquire(False): return self.send_error(409)
            status.clear()
            status.update(task='transfer',stage='prepare',message='准备离线显卡自检',log='',started=time.time())
            threading.Thread(target=probe_windows).start()
            return self.send(True)
        parts=self.path.split('/')
        if len(parts) in (4,6,7) and parts[1] in ('run','prepare','inspect','export','ab'):
            task=parts[1]
            mode=parts[6] if len(parts)==7 else 'standard'
            if mode not in runtimes.MODES or (task=='export' and mode!='standard'): return self.send_error(400)
            op,index=parts[2:4]
            dtype,shape=parts[4:6] if len(parts)>=6 else ('all','all')
            if task=='ab' and 'all' in (dtype,shape): return self.send_error(400)
            try: selection(op,dtype,shape)
            except (ValueError,KeyError): return self.send_error(400)
            for c in cards or [dict(index='none',ready=False)]:
                if (task=='inspect' or c['ready']) and index==c['index']:
                    choices=self.headers.get_all('X-AXPY-Compat',['0'])
                    if len(choices)!=1:return self.send_error(400)
                    choice=choices[0]
                    if choice not in ('0','1') or (choice=='1' and (
                            op!='axpy' or task not in axpy_compat.TASKS or
                            c.get('cap')!=axpy_compat.CAP or os.environ.get('FLAGOS_LAB_OFFLINE')=='1')):
                        return self.send_error(400)
                    if not lock.acquire(False): return self.send_error(409)
                    status.clear()
                    status.update(message='正在启动',log='',task=task,op=op,mode=mode,stage='prepare',started=time.time(),rounds=[],selection=dict(dtype=dtype,shape=shape))
                    c=dict(c,request_patch=choice=='1')
                    threading.Thread(target=managed_job,args=(compare_modes if task=='ab' else run,op,c,dtype,shape,mode,task)).start()
                    return self.send(True)
        self.send_error(400)

def main():
    global cards
    os.environ.setdefault('FLAGOS_ASSET_BASE',str(ROOT.parent))
    cards=detect()
    if '--compare' in sys.argv:
        card=next((c for c in cards if c['ready']),None)
        if not card: raise SystemExit('No supported GPU available in Linux/WSL2; no packages changed.')
        print(card['name'],'Softmax / FP32 / 1024 x 1024',flush=True)
        lock.acquire()
        managed_job(compare_modes,'softmax',card,'float32','1','repair','ab')
        ok=status['message'].endswith('（ABBA）')
        print(status['message'],status['log'],sep='\n')
        print('Local records:',HOME/'runs',flush=True)
        if not ok: raise SystemExit(1)
        return
    if '--diagnose' in sys.argv:
        for mode in runtimes.MODES:
            print(json.dumps(runtimes.plan(data_home(),True,cards[0] if cards else None,mode),ensure_ascii=False,indent=2))
        return
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.address='127.0.0.1:'+str(server.server_port)
    url='http://'+server.address
    print(url,flush=True)
    if '--check' in sys.argv:
        restore_catalog(INDEX)
        import http.client
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for path in ('/','/failures','/api/v1/sync-log','/api/v1/storage','/registry','/registry/FlagGems','/state','/history','/catalog','/checks','/storage','/examples','/probe'):
                conn=http.client.HTTPConnection(server.address,timeout=5)
                conn.request('GET',path)
                res=conn.getresponse()
                assert res.status==200 and res.read()
                conn.close()
                print(path,'OK')
        finally:
            server.shutdown()
            server.server_close()
        return
    restore_catalog(INDEX)
    if '--child' in sys.argv:
        # Reuse the parent snapshot without starting a duplicate network sweep.
        if len(sys.argv)>2:
            shared=Path(sys.argv[2])
            if shared.name=='index-v1.json' and shared.is_file():
                parent=discovery.Discovery(shared.parent,SEED,CATALOG)
                if parent.data['updated']>INDEX.data['updated']:INDEX.data=parent.data
        INDEX.launch_checked=True
        INDEX.next_auto=time.time()+900
    else:INDEX.start()
    try:
        if 'microsoft' in platform.release().lower(): subprocess.Popen(['explorer.exe',url])
        else: webbrowser.open(url)
    except OSError: pass
    server.serve_forever()

if __name__=='__main__':main()
