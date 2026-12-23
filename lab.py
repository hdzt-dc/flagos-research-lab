import csv, json, os, platform, subprocess, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
HOME=Path.home()/'.flagos-lab'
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

def softrows(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=6: raise ValueError('Incomplete results')
    for r in rows:
        for k,v in r.items():
            if k!='dtype': r[k]=json.loads(v if v!='True' else 'true')
    return rows

def run(op,card):
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
    dest=HOME/'runs'/(stamp+'-'+op)
    try:
        dest.mkdir(parents=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uid'],PYTHONUNBUFFERED='1',SETUPTOOLS_SCM_PRETEND_VERSION='5.4.0')
        if op=='axpy': env.pop('SETUPTOOLS_SCM_PRETEND_VERSION')
        def call(*args,cwd=dest):
            with (dest/'run.log').open('a',encoding='utf8') as log:
                p=subprocess.Popen(list(map(str,args)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                for line in p.stdout:
                    log.write(line)
                    status['log']=(status['log']+line)[-4500:]
                if p.wait(): raise RuntimeError('执行失败，见下方日志')
        old=Path.home()/'flaggems-exp'
        py=old/'.venv/bin/python'
        src=old/'source/FlagGems-5.4.0'
        offline=os.environ.get('FLAGOS_LAB_OFFLINE')=='1'
        gems=op in ('softmax','mlp')
        compat=op=='axpy' and card.get('cap')=='12.0' and not offline
        if compat: env['LAB_AXPY_IMPORT_PATCH']='skip-hopper-gemm-v1'
        if not offline:
            env.pop('PYTHONPATH',None)
            env.pop('PYTHONHOME',None)
            env.pop('VIRTUAL_ENV',None)
            env.pop('PYTHONOPTIMIZE',None)
        env['PYTHONNOUSERSITE']='1'
        if not (offline and gems and py.is_file() and (src/'tests/test_softmax.py').is_file()):
            status['message']='检查独立环境'
            import shutil
            base=HOME/(('softmax' if gems else op)+('-cu128-v1' if offline else '-cu128-v2'+('-sm120' if compat else '')))
            py=base/'bin/python'
            src=base/'src-lab'
            if not py.exists() or not (base/'installed').is_file():
                if os.environ.get('FLAGOS_LAB_OFFLINE')=='1':
                    raise RuntimeError('Offline environment incomplete. Installation disabled.')
                status['message']='准备独立环境 · 首次安装需要下载数 GB'
                uv=shutil.which('uv') or (str(old/'bin/uv') if (old/'bin/uv').is_file() else str(HOME/'bootstrap/bin/uv'))
                if not Path(uv).exists():
                    boot=HOME/'bootstrap'
                    call(sys.executable,'-m','venv',boot)
                    call(boot/'bin/python','-m','pip','install','uv')
                    uv=boot/'bin/uv'
            if not py.exists(): call(uv,'venv','--python','3.12',base)
            if not (base/'installed').exists():
                import urllib.request,hashlib,zipfile
                repo,ref=('FlagGems','refs/tags/v5.4.0') if gems else ('FlagBLAS',BLAS)
                archive=base/'source.zip'
                status['message']='下载 '+repo+' · '+ref
                url='https://codeload.github.com/flagos-ai/'+repo+'/zip/'+ref
                with urllib.request.urlopen(url,timeout=90) as response, archive.open('wb') as output:
                    shutil.copyfileobj(response,output)
                if gems and hashlib.sha256(archive.read_bytes()).hexdigest()!='1e0c4401105fdc108f72fd0e7649819f2d94ca3706e61013af0da19df1ae23e1':
                    raise ValueError('FlagGems 压缩包校验失败')
                with zipfile.ZipFile(archive) as z:
                    z.extractall(base)
                    src=base/z.namelist()[0].split('/')[0]
                if compat:
                    from compat import isolate_axpy
                    isolate_axpy(src)
                status['message']='安装 PyTorch 与项目依赖 · 首次运行可能需要几 GB'
                pip=[uv,'pip','install','--python',py]
                call(*pip,'--index-url','https://download.pytorch.org/whl/cu128','torch==2.10.0+cu128')
                extras=['pytest','scipy','numpy','cupy-cuda12x','distro','gitpython'] if op=='axpy' else []
                call(*pip,'torch==2.10.0+cu128','triton==3.6.0',*extras,str(src)+('[test]' if gems else ''))
                (base/'installed').write_text(src.name)
            src=base/(base/'installed').read_text()
        status['message']='验证运行环境'
        call(py,'-c',"import torch,triton,importlib.metadata as m; print(torch.cuda.get_device_name()); assert torch.__version__=='2.10.0+cu128' and triton.__version__=='3.6.0'"+("; assert m.version('flag-gems')=='5.4.0'" if gems else ''))
        if op=='softmax':
            status['message']='运行官方 Softmax 正确性测试'
            call(py,'-m','pytest','-q','tests/test_softmax.py::test_softmax','--quick',cwd=src)
        status['message']='校验数值并交替计时'
        call(py,ROOT/('softmax.py' if gems else 'axpy.py'),dest,*(['mlp'] if op=='mlp' else []))
        if op=='mlp':
            (dest/'softmax_results.csv').rename(dest/'mlp_results.csv')
        rows=softrows(dest/(op+'_results.csv')) if gems else json.loads((dest/'rows.json').read_text())
        meta=json.loads((dest/'environment.json').read_text())
        meta.update(driver=card['driver'],memory_mib=card['memory'],system=platform.system()+' '+platform.release(),date=stamp)
        from report_table import table
        if not offline: print(table(op,rows),flush=True)
        tmp=dest/'result.tmp'
        tmp.write_text(json.dumps(dict(op=op,env=meta,rows=rows),allow_nan=False))
        tmp.replace(dest/'result.json')
        status['message']='实验完成 · 已保存'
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
        if self.path=='/history':
            files=sorted((HOME/'runs').glob('*/result.json'),reverse=True)+[ROOT/'previous.json']
            return self.send([json.loads(f.read_text()) for f in files])
        self.send_error(404)
    def do_POST(self):
        if not self.valid() or self.headers.get('Origin')!='http://'+self.server.address or self.headers.get('X-Lab')!='1': return self.send_error(403)
        for c in cards:
            for op in ('softmax','axpy','mlp'):
                if c['ready'] and self.path=='/run/'+op+'/'+c['index']:
                    if not lock.acquire(False): return self.send_error(409)
                    status.update(message='正在启动',log='')
                    threading.Thread(target=run,args=(op,c)).start()
                    return self.send(True)
        self.send_error(400)

def main():
    global cards
    cards=detect()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.address='127.0.0.1:'+str(server.server_port)
    url='http://'+server.address
    print(url,flush=True)
    if '--check' in sys.argv:
        import http.client
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for path in ('/','/state','/history'):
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
