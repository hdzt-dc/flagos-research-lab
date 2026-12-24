import environments as runtimes
import csv, json, os, platform, subprocess, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
HOME=Path.home()/'.flagos-lab'
CATALOG=json.loads((ROOT/'catalog.json').read_text(encoding='utf8'))
BLAS='33195309435dbf73933c4f25553a5c498c2e4629'
lock=threading.Lock()
status={'message':'等待运行','log':''}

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

def run(op,card,dtype='all',shape='all',mode='standard',task='run',release=True):
    started=time.perf_counter()
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    dest=HOME/'runs'/(stamp+'-'+op)
    try:
        if task=='inspect':
            report=runtimes.plan(HOME,CATALOG[op]['library']=='FlagGems',card if card.get("uid") else None,mode)
            status.update(message='检测完成 · 剩余 %.1f GiB · 未安装任何组件'%report['free_gib'],log='\n'.join(report['issues']+report['details']+[report['hint']]))
            return
        cases=selection(op,dtype,shape)
        dest.mkdir(parents=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uid'],PYTHONUNBUFFERED='1',SETUPTOOLS_SCM_PRETEND_VERSION='5.4.0')
        if op=='axpy': env.pop('SETUPTOOLS_SCM_PRETEND_VERSION')
        def call(*args,cwd=dest):
            with (dest/'run.log').open('a',encoding='utf8') as log:
                p=subprocess.Popen(list(map(str,args)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                for line in p.stdout:
                    if '--compare' in sys.argv: print(line,end='',flush=True)
                    log.write(line)
                    status['log']=(status['log']+line)[-4500:]
                p.stdout.close()
                if p.wait(): raise RuntimeError('执行失败，见下方日志')
        old=Path.home()/'flaggems-exp'
        py=old/'.venv/bin/python'
        src=old/'source/FlagGems-5.4.0'
        offline=os.environ.get('FLAGOS_LAB_OFFLINE')=='1'
        gems=CATALOG[op]['library']=='FlagGems'
        compat=op=='axpy' and card.get('cap')=='12.0' and not offline
        if compat: env['LAB_AXPY_IMPORT_PATCH']='skip-hopper-gemm-v1'
        if not offline:
            env.pop('PYTHONPATH',None)
            env.pop('PYTHONHOME',None)
            env.pop('VIRTUAL_ENV',None)
            env.pop('PYTHONOPTIMIZE',None)
        env['PYTHONNOUSERSITE']='1'
        env['PYTHONDONTWRITEBYTECODE']='1'
        if offline:
            if not (gems and py.is_file() and (src/'tests/test_softmax.py').is_file()):
                base=HOME/(('softmax' if gems else op)+'-cu128-v1')
                py=base/'bin/python'
                if not py.exists() or not (base/'installed').is_file():
                    raise RuntimeError('Offline environment incomplete. Installation disabled.')
                src=base/(base/'installed').read_text()
            prep=dict(mode='offline',action='legacy')
        else:
            def progress(message): status.update(message=message)
            py,src,prep=runtimes.prepare(HOME,gems,card,mode,call,env,progress)
        status['message']='验证 CUDA、PyTorch 和算子库'
        check="import torch,triton,importlib.metadata as m; print(torch.cuda.get_device_name()); assert torch.__version__=='2.10.0+cu128' and triton.__version__=='3.6.0'; x=torch.ones(16,device='cuda'); assert x.sum().item()==16"
        if gems: check+="; import flag_gems; assert m.version('flag-gems')=='5.4.0'"
        else: check+="; from flag_blas.ops.level1.axpy import saxpy,daxpy"
        call(py,'-c',check)
        prep['seconds']=round(time.perf_counter()-started,3)
        if not offline:
            base=src.parent
            (base/'ready.json').write_text(json.dumps(prep))
            (dest/'preparation.json').write_text(json.dumps(prep))
        if task=='export':
            status['message']='打包标准环境 · 仅供可信的同平台机器使用'
            name=runtimes.key_for(gems,compat)+'.tar'
            path=HOME/'packs'/name
            sha=runtimes.export_pack(base,path)
            status.update(message='已导出至 ~/.flagos-lab/packs/'+name,log='SHA-256: '+sha)
            return
        if task=='prepare':
            status.update(message='环境验证通过 · %.2f 秒 · 未运行正式算子测试'%prep['seconds'])
            return
        if gems:
            status['message']='运行官方正确性测试 · '+CATALOG[op]['name']
            call(py,'-m','pytest','-q',CATALOG[op]['official_test'],'--quick',cwd=src)
        status['message']='校验所选输入并交替计时'
        call(py,ROOT/('softmax.py' if gems else 'axpy.py'),dest,*([op,dtype,shape] if gems else [dtype,shape]))
        rows=softrows(dest/'softmax_results.csv',len(cases)) if gems else json.loads((dest/'rows.json').read_text())
        if len(rows)!=len(cases) or {(r['dtype'],r['rows'],r['columns']) for r in rows}!=cases or not all(r['correct'] for r in rows):
            raise ValueError('Incomplete or incorrect benchmark results')
        meta=json.loads((dest/'environment.json').read_text())
        meta.update(preparation=prep,selection=dict(dtype=dtype,shape=shape),driver=card['driver'],memory_mib=card['memory'],system=platform.system()+' '+platform.release(),date=stamp)
        from report_table import table
        if not offline: print(table(op,rows),flush=True)
        tmp=dest/'result.tmp'
        tmp.write_text(json.dumps(dict(op=op,env=meta,rows=rows),allow_nan=False))
        tmp.replace(dest/'result.json')
        status['message']='实验完成 · 已保存'
        return dict(op=op,env=meta,rows=rows)
    except Exception as e:
        status['message']=str(e)
    finally:
        if release: lock.release()

def compare_modes(op,card,dtype,shape,mode,task):
    """Alternate ABBA, keep failed records out, and never switch to a different input."""
    try:
        other='standard' if mode=='repair' else 'repair'
        for which in (mode,other):
            p=runtimes.plan(HOME,CATALOG[op]['library']=='FlagGems',card,which)
            if p['issues']:
                status.update(message='未开始对比 · '+which,log='\n'.join(p['issues']))
                return
        sequence=(mode,other,other,mode)
        out=[]
        for i,which in enumerate(sequence):
            if '--compare' in sys.argv: print(f'[{i+1}/4] {which}',flush=True)
            status.update(log=f'[{i+1}/4] {which}\n',message='准备同卡对照')
            rec=run(op,card,dtype,shape,which,'run',release=False)
            if not rec:
                status['message']=f'{which} 第 {i+1} 轮失败：'+status['message']
                return
            out.append(rec)
        summary=['同卡交替测试完成 · 4 次均通过数值校验，单次准备时间不含正式算子计时']
        for r in out:
            p=r['env']['preparation']
            row=r['rows'][0]
            us=row.get('flaggems_ms',row.get('flagblas_ms'))*1000
            summary.append(f"{p['mode']} / {p['action']}  准备 {p['seconds']:.2f} 秒  算子 {us:.3f} μs  加速比 {row['speedup']:.3f}×")
        status.update(message='同卡对照完成 · 4 轮（ABBA）',log='\n'.join(summary))
    except Exception as e:
        status['message']=str(e)
    finally:
        lock.release()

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
        if self.path=='/state': return self.send(dict(status,busy=lock.locked(),cards=[{k:v for k,v in c.items() if k!='uid'} for c in cards],os=platform.system()))
        if self.path=='/catalog': return self.send(CATALOG)
        if self.path=='/checks':
            return self.send([runtimes.host_issues(c) for c in cards or [None]])
        if self.path=='/history':
            files=sorted((HOME/'runs').glob('*/result.json'),reverse=True)+[ROOT/'previous.json',ROOT/'axpy_sample.json']
            return self.send([json.loads(f.read_text()) for f in files])
        self.send_error(404)
    def do_POST(self):
        if not self.valid() or self.headers.get('Origin')!='http://'+self.server.address or self.headers.get('X-Lab')!='1': return self.send_error(403)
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
                    if not lock.acquire(False): return self.send_error(409)
                    status.update(message='正在启动',log='')
                    threading.Thread(target=compare_modes if task=='ab' else run,args=(op,c,dtype,shape,mode,task)).start()
                    return self.send(True)
        self.send_error(400)

def main():
    global cards
    cards=detect()
    if '--compare' in sys.argv:
        card=next((c for c in cards if c['ready']),None)
        if not card: raise SystemExit('No supported GPU available in Linux/WSL2; no packages changed.')
        print(card['name'],'Softmax / FP32 / 1024 x 1024',flush=True)
        lock.acquire()
        compare_modes('softmax',card,'float32','1','repair','ab')
        ok=status['message'].endswith('（ABBA）')
        print(status['message'],status['log'],sep='\n')
        print('Local records:',HOME/'runs',flush=True)
        if not ok: raise SystemExit(1)
        return
    if '--diagnose' in sys.argv:
        for mode in runtimes.MODES:
            print(json.dumps(runtimes.plan(HOME,True,cards[0] if cards else None,mode),ensure_ascii=False,indent=2))
        return
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.address='127.0.0.1:'+str(server.server_port)
    url='http://'+server.address
    print(url,flush=True)
    if '--check' in sys.argv:
        import http.client
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for path in ('/','/state','/history','/catalog','/checks'):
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
    try:
        if 'microsoft' in platform.release().lower(): subprocess.Popen(['explorer.exe',url])
        else: webbrowser.open(url)
    except OSError: pass
    server.serve_forever()

if __name__=='__main__':main()
