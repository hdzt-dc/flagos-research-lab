"""Offline integration tests. Tiny Python fixtures; no GitHub, CUDA, or local installs."""
import os,sys,re,subprocess,unittest,zipfile,tempfile,json,types
from pathlib import Path
from unittest.mock import patch,Mock
import lab,latest,discovery
A='a'*40
B='b'*40

def makezip(url,archive,note):
    repo=url.split('/')[-3]
    rev=url.split('/')[-1]
    with zipfile.ZipFile(archive,'w') as z:
        z.comment=rev.encode()
        prefix=repo+'-'+rev+'/'
        z.writestr(prefix+'src/'+latest.LIBS[repo]+'/__init__.py','label='+repr(rev))
        z.writestr(prefix+'tests/test_softmax.py','def test_softmax(): pass')
        for op in ('softmax','axpy'):
            z.writestr(prefix+lab.CATALOG[op]['source'],'# Fixture')
        z.writestr(prefix+'pyproject.toml','[project]\nname="fixture"')

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.home=self.root/'state'
        env=patch.dict(os.environ,FLAGOS_LAB_OFFLINE='0')
        env.start();self.addCleanup(env.stop)
        self.note=lambda msg:None

    def test_passive_check_reads_only_metadata(self):
        req=Mock(return_value=([dict(sha=A)],57))
        idx=discovery.Discovery(self.root,{},lab.CATALOG,req)
        with patch('latest.fetch') as archive:
            idx.check_heads()
            self.assertEqual(req.call_count,2)
            self.assertEqual(idx.summary()['heads']['FlagGems']['commit'],A)
            req.return_value=([dict(sha=B)],53)
            idx.check_heads('FlagBLAS')
            self.assertEqual(idx.summary()['heads']['FlagBLAS']['commit'],B)
            self.assertEqual(idx.summary()['heads']['FlagGems']['commit'],A)
            idx.offline=True
            idx.check_heads()
            self.assertEqual(req.call_count,3)
            archive.assert_not_called()

    def test_head_single_repo(self):
        req=Mock(return_value=([dict(sha=A)],56))
        self.assertEqual(latest.head('FlagGems',req),A)
        self.assertEqual(req.call_args.args[0],'repos/'+discovery.ORG+'/FlagGems/commits?per_page=1')
        for name in ('Other','../FlagGems','FlagGems/abc','https://example.org'):
            with self.assertRaises(ValueError):latest.head(name,req)
        req.assert_called_once()
        for rev in ('main','../bad','a'*39,'a'*41,None,'A'*40):
            with self.assertRaises(RuntimeError):latest.head('FlagBLAS',lambda *a:([{'sha':rev}],60))
        with self.assertRaises(RuntimeError):latest.head('FlagGems',Mock(side_effect=TimeoutError()))

    def test_version_changes_in_separate_interpreters(self):
        grab=Mock(side_effect=makezip)
        for n,(repo,rev,hit) in enumerate([('FlagGems',A,False),('FlagGems',A,True),('FlagGems',B,False),('FlagBLAS',A,False)]):
            key=latest.LIBS[repo]
            dest=self.root/('run '+str(n));dest.mkdir()
            env=dict(os.environ)
            with patch('latest.fetch',grab):
                src,info=latest.select_source(self.home,dest,repo,rev,env,self.note)
            self.assertEqual(info['cache_hit'],hit)
            self.assertEqual(info['commit'],rev)
            code='import latest,'+key+';latest.verify('+key+');print('+key+'.label)'
            loaded=subprocess.check_output([sys.executable,'-B','-c',code],cwd=dest,env=env,text=True,encoding='utf8',errors='replace')
            self.assertEqual(loaded.strip().splitlines()[-1],rev)
            self.assertEqual(len(info['archive_sha256']),64)
        self.assertEqual(grab.call_count,3)
        self.assertEqual([x.args[0] for x in grab.call_args_list],[latest.archive_url('FlagGems',A),latest.archive_url('FlagGems',B),latest.archive_url('FlagBLAS',A)])
        (self.home/'upstream/FlagGems'/(A+'.zip')).write_bytes(b'corrupted')
        latest.checkout(self.home,self.root/'clean','FlagGems',A,self.note,grab)
        self.assertEqual(grab.call_count,4)

    def test_metadata_link_policy_and_cached_provenance(self):
        prefix='FlagGems-'+A+'/'
        def archive(path,target):
            f=self.root/'links.zip'
            makezip(latest.archive_url('FlagGems',A),f,self.note)
            with zipfile.ZipFile(f,'a') as z:
                z.writestr(prefix+'.agents/skills/',b'')
                m=zipfile.ZipInfo(prefix+path)
                m.create_system=3
                m.external_attr=0o120777<<16
                z.writestr(m,target)
            return f
        for i,(name,target) in enumerate([('src/alias','../.agents/skills'),
                ('.claude/skills','../../escape'),('.claude/skills','/etc'),
                ('.claude/skills','../.agents/missing')]):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    latest.unpack(archive(name,target),self.root/str(i),'FlagGems',A)
        name,target='.claude/skills','../.agents/skills'
        f=archive(name,target)
        for i in range(2):
            dst=self.root/('valid'+str(i))
            meta=latest.checkout(self.home,dst,'FlagGems',A,self.note,
                lambda url,tmp,note:tmp.write_bytes(f.read_bytes()))
            self.assertEqual(meta['cache_hit'],bool(i))
            self.assertEqual(meta['omitted_metadata_links'],[dict(path=name,target=target)])
            self.assertFalse(os.path.lexists(dst/name))
            self.assertTrue((dst/'src/flag_gems/__init__.py').is_file())

    @patch.dict(os.environ,no_proxy='127.0.0.1')
    def test_interrupted_archive_and_retry_boundaries(self):
        import http.server, threading
        fixture=self.root/'fixture.zip'
        makezip(latest.archive_url('FlagBLAS',A),fixture,self.note)
        data=fixture.read_bytes()
        replies=[]
        requests=[]
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                requests.append(self.headers.get('Range'))
                reply=replies.pop(0)
                self.send_response(503 if reply=='limited' else reply if isinstance(reply,int) else 200)
                if reply=='limited':self.send_header('Retry-After','60')
                if reply=='chunk':
                    self.send_header('Transfer-Encoding','chunked')
                    self.end_headers()
                    self.wfile.write(b'1000\r\npartial')
                    return
                body=b'invalid' if reply=='invalid' else data
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body[:15] if reply=='short' else body)
        with http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            url=f'http://127.0.0.1:{server.server_port}/archive'
            try:
                for index,sequence in enumerate([['short','chunk',200],[503,502,504],
                                                [403],[404],[429],['invalid'],['limited']]):
                    with self.subTest(sequence=sequence):
                        home=self.root/str(index)
                        replies[:]=sequence
                        requests.clear()
                        notes=[]
                        def download(_,dest,note):
                            latest.fetch(url,dest,note)
                        with patch.object(latest,'RETRY_DELAYS',(0.001,0.002)):
                            if index==0:
                                latest.checkout(home,home/'tree','FlagBLAS',A,notes.append,download)
                                self.assertEqual(next(home.rglob('*.zip')).read_bytes(),data)
                                self.assertTrue((home/'tree/pyproject.toml').exists())
                            else:
                                with self.assertRaises((ValueError,RuntimeError)):
                                    latest.checkout(home,home/'tree','FlagBLAS',A,notes.append,download)
                                self.assertEqual(list((home/'upstream/FlagBLAS').iterdir()),[])
                        self.assertEqual(requests,[None]*len(sequence))
                        self.assertEqual(sum('重试' in msg for msg in notes),len(sequence)-1)
            finally:
                server.shutdown()

    def test_wrong_checkout_rejected(self):
        with patch.dict(os.environ,LAB_SELECTED_SRC=str(self.root),LAB_COMMIT=A):
            module=types.SimpleNamespace(__name__='flag_gems',__file__=str(self.root/'old/flag_gems/__init__.py'))
            with self.assertRaises(RuntimeError):latest.verify(module)
        for path in ['../bad','src/pkg/../../bad','C:/unsafe','x\\y']:
            with zipfile.ZipFile(self.root/'bad.zip','w') as z:z.writestr('FlagGems-'+A+'/'+path,'x')
            with self.assertRaises(ValueError):latest.unpack(self.root/'bad.zip',self.root/'new','FlagGems',A)
        with self.assertRaises(ValueError):latest.checkout(self.home,self.root/'mismatch','FlagBLAS',A,self.note,lambda u,p,n:makezip(latest.archive_url('FlagGems',B),p,n))
        self.assertFalse((self.home/'upstream/FlagBLAS'/(A+'.zip')).exists())

    def test_offline_does_not_fall_back_in_online_run(self):
        with patch.object(lab,'HOME',self.home),patch.object(latest,'head',side_effect=RuntimeError('服务不可用')),patch('environments.prepare') as prepare:
            lab.lock.acquire()
            self.assertIsNone(lab.run('softmax',{'uid':'fake'}))
            self.assertIn('服务不可用',lab.status['message'])
            prepare.assert_not_called()
            self.assertFalse(list(self.home.rglob('result.json')))

    def test_both_libraries_runner_reads_real_source_and_saves_provenance(self):
        # Stub GPU calls. Exercise checkout and result serialisation; separate test checks process imports.
        for operator in ('softmax','axpy'):
            repo=lab.CATALOG[operator]['library']
            mode='repair'
            base=self.home/mode/'fixture';base.mkdir(exist_ok=True,parents=True)
            def prepare(home,gems,card,chosen,call,env,note,selected):
                self.assertIsNotNone(selected)
                self.assertEqual(Path(env['LAB_SELECTED_SRC']),selected/'src')
                return sys.executable,selected,dict(mode=chosen,action='reuse',key='fixture')
            goal=next(iter(lab.selection(operator,'float32','0')))
            row=dict(dtype=goal[0],rows=goal[1],columns=goal[2],correct=True,speedup=1.0,pytorch_ms=.01,flaggems_ms=.01,flagblas_ms=.01)
            class Child:
                def __init__(self,args,**kw):
                    from io import StringIO
                    self.stdout=StringIO()
                    if len(args)>1 and args[1].endswith(('softmax.py','axpy.py')):
                        folder=Path(args[2])
                        (folder/'rows.json').write_text(json.dumps([row]))
                        (folder/'environment.json').write_text(json.dumps(dict(loaded_commit=kw['env']['LAB_COMMIT'])))
                def wait(self):return 0
            with patch.object(lab,'HOME',self.home),patch.object(latest,'head',return_value=A) as resolve,patch.object(latest,'fetch',side_effect=makezip),patch('environments.runtime_id',return_value='test-runtime'),patch('environments.prepare',prepare),patch('lab.platform.system',return_value='Linux'),patch('lab.platform.release',return_value='WSL2'),patch('lab.subprocess.Popen',Child),patch('lab.softrows',return_value=[row]),patch('report_table.table',return_value=''):
                lab.lock.acquire()
                result=lab.run(operator,dict(uid='sample',driver='fake',memory=8192),'float32','0',mode)
                self.assertTrue(result,lab.status.get('message'))
                resolve.assert_called_once_with(repo)
                self.assertFalse(list(self.home.rglob('tree-*')))
                self.assertEqual(result['env']['upstream']['commit'],A)
                self.assertEqual(result['env']['upstream']['library'],repo)



class TransferTests(unittest.TestCase):
    def test_progress_and_deadlines(self):
        from io import BytesIO
        payload=b'x'*(256*1024*20)
        def transfer(interval,size=len(payload)):
            source=BytesIO(payload)
            source.headers={'Content-Length':str(size)}
            output=BytesIO()
            latest.stream_archive(source,output,lambda msg:None,0,iter(range(interval,3000,interval)).__next__)
            return output.getvalue()
        self.assertEqual(transfer(20),payload)
        with self.assertRaisesRegex(ValueError,'不完整'):transfer(20,len(payload)+1)
        with self.assertRaises(RuntimeError):transfer(90)
        self.assertEqual(latest.transfer_budget(latest.LIMIT),1800)

class ImportDiagnosis(unittest.TestCase):
    def test_only_matching_original_failure(self):
        import compat
        identity=dict(operation='axpy',task='run',source='上游提交',commit=compat.REV,
                      requested_patch='none',applied_patch='none')
        error="RuntimeError: Import vendor extra lib failed: 'dgemm_hopper'"
        def advice(record,phase='validate',cap='12.0',detail=error):
            with patch.object(lab,'status',dict(stage=phase,log='')):
                lab.report_failure(dict(cap=cap),record,RuntimeError(detail))
                self.assertEqual(lab.status['failed_stage'],phase)
                return '运行版本' in lab.status['advice']
        for task in ('prepare','run'):
            record=dict(identity,task=task)
            self.assertTrue(advice(record))
            for key in record:
                self.assertFalse(advice(dict(record,**{key:'other'})),key)
            self.assertFalse(advice(record,phase='prepare'))
            self.assertFalse(advice(record,cap='8.0'))
            self.assertFalse(advice(record,detail="'key'"))
        check=compat.known_import_failure
        self.assertTrue(check(identity,'validate',error))
        for k in identity:
            self.assertFalse(check(dict(identity,**{k:'other'}),'validate',error))
        self.assertFalse(check(identity,'time',error))
        self.assertFalse(check(identity,'validate',"'key'"))

if __name__=='__main__':unittest.main()
