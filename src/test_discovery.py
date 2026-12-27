from pathlib import Path
import unittest, tempfile, json, zipfile
from unittest.mock import patch
import discovery as ds, lab, recipes
from urllib.error import HTTPError

def meta(name,stamp=1):
    return dict(name=name,full_name=ds.ORG+'/'+name,pushed_at=str(stamp),default_branch='main')
def tree(*keys,sha='e'):
    return dict(sha=sha*40,truncated=False,tree=[dict(type='blob',path=f,sha=sha*40) for k in keys for f in ('tests/test_'+k+'.py','src/x/ops/'+k+'.py','benchmark/test_'+k+'.py')])

class Detection(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.p=Path(root.name)
        self.requests=[]
        self.current=tree('abs')
        self.page=[meta('FlagGems')]
        self.limit=58
        self.revision='v1.0'
        self.idx=ds.Discovery(self.p,{},lab.CATALOG,self.fetch)

    def fetch(self,path,limit):
        self.requests.append(path)
        if path.startswith('orgs/'):return self.page,self.limit
        if path.endswith('releases/latest'):return {'tag_name':self.revision},self.limit
        if 'commits?' in path:return [{'sha':'a'*40}],self.limit
        if 'git/trees/' in path:return self.current,self.limit
        raise AssertionError(path)

    def test_non_flag_library_is_discovered_without_an_adapter(self):
        self.page=[meta('FlagGems'),meta('TensorLab')]
        self.idx.sync()
        self.assertIn('TensorLab',self.idx.data['repos'])
        self.assertNotIn('TensorLab',self.idx.data['trees'])
        self.assertFalse(any('TensorLab/git/trees' in url for url in self.requests))
        self.assertEqual(self.idx.items('TensorLab')['rows'],[])

    def test_new_repo_op_update_pin_and_no_remote_execution(self):
        self.idx.sync()
        self.assertEqual(self.idx.items('FlagGems')['rows'][0]['local'],'abs')
        self.assertNotIn('auto',self.idx.summary())
        self.page=[meta('FlagGems',2),meta('FlagAttention',2)]
        self.current=tree('abs','new_activation',sha='a')
        self.revision='v1.2'
        self.idx.sync()
        s=self.idx.summary()
        self.assertEqual(s['total'],2)
        self.assertEqual(s['scanned'],2)
        self.assertIn('new_activation',[x for e in s['events'] for x in e['ops']])
        self.assertIn('v1.2',[x for e in s['events'] for x in e['ops']])
        self.assertNotIn('new_activation',lab.CATALOG)
        self.assertFalse(self.idx.items('FlagAttention')['rows'][0]['local'])
        self.idx.options('pin','FlagAttention/new_activation')
        (self.p/'auto.json').write_text('false') # obsolete preferences do not suppress the next launch
        restored=ds.Discovery(self.p,{},lab.CATALOG,self.fetch)
        self.assertEqual(restored.summary()['pins'],['FlagAttention/new_activation'])
        self.assertNotIn('auto',restored.summary())
        before=len(self.requests)
        restored.sync()
        self.assertEqual(len(self.requests)-before,4)
        self.assertFalse(any('git/trees' in x for x in self.requests[before:]))
        self.assertTrue(all(p.startswith('repos/'+ds.ORG+'/') or p.startswith('orgs/'+ds.ORG+'/') for p in self.requests))

    def test_failure_keeps_index(self):
        self.idx.sync()
        old=self.idx.items('FlagGems')
        self.current['truncated']=True
        self.idx.sync(True,'FlagGems')
        self.assertIn('FlagGems',self.idx.summary()['errors'])
        self.assertEqual(old,self.idx.items('FlagGems'))
        self.idx.fetch=lambda p,n:(_ for _ in ()).throw(HTTPError('url',403,'rate',{},__import__('io').BytesIO()))
        self.idx.sync()
        self.assertTrue(self.idx.summary()['error'])
        self.assertEqual(old,self.idx.items('FlagGems'))
        self.assertFalse(self.idx.summary()['busy'])

    def test_exact_page_boundary(self):
        records=[meta('FlagGems')]+[meta('FlagExtra'+str(i)) for i in range(99)]
        listing,_=ds.inventory(lambda path,limit:(records if path.endswith('page=1') else [],50))
        self.assertEqual(len(listing),100)
        self.assertIn('FlagExtra98',listing)

    def test_startup_once_manual_repeat_and_no_scheduler(self):
        self.idx.offline=False
        self.idx.sync()
        self.assertFalse(hasattr(self.idx,'loop'))
        self.assertFalse(hasattr(ds,'TTL'))
        with patch.object(ds.threading,'Thread') as worker:
            self.assertTrue(self.idx.start())  # recent cache still checked on process start
            worker.return_value.start.assert_called_once()
            self.assertFalse(self.idx.start(True)) # a busy run is never duplicated
            self.idx.busy=False
            with patch.object(ds.time,'time',return_value=10**11):
                self.assertFalse(self.idx.start())
            self.assertTrue(self.idx.start(True))
            self.idx.busy=False
            self.assertTrue(self.idx.start(True,'FlagGems'))
            self.idx.busy=False
            self.assertTrue(self.idx.start(True))
            self.idx.busy=False
            self.assertEqual(worker.call_count,4)
            (self.p/'auto.json').write_text('false')
            restarted=ds.Discovery(self.p,{},lab.CATALOG,self.fetch)
            restarted.offline=False
            self.assertTrue(restarted.start())
            self.assertEqual(worker.call_count,5)
            restarted.busy=False
            restarted.offline=True
            self.assertFalse(restarted.start(True))

    def test_invalid_reply_and_compression(self):
        from io import BytesIO
        import gzip
        def reply(payload,**headers):
            f=BytesIO(payload)
            f.headers=headers
            return ds.parse_reply(f,1024)
        self.assertEqual(reply(gzip.compress(b'{"ok":1}'),**{'Content-Encoding':'gzip'})[0],{'ok':1})
        for body,token in [(b'','空内容'),(b'<!doctype html>','网页'),(b'{"x":','JSON'),(b'not-json','JSON')]:
            with self.assertRaisesRegex(ds.PayloadError,token):reply(body)
        with self.assertRaisesRegex(ds.PayloadError,'不完整'):reply(b'[]',**{'Content-Length':'180'})
        with self.assertRaisesRegex(ValueError,'上限'):reply(b' '*1030)

    def test_one_bounded_retry_and_no_retry_for_blocked(self):
        with patch.object(ds.time,'sleep') as wait,patch.object(ds,'request_json',side_effect=[TimeoutError(),(['x'],10)]) as request:
            self.assertEqual(ds.get_json('a',300),(['x'],10))
            self.assertEqual(request.call_count,2)
            wait.assert_called_once()
        with patch.object(ds.time,'sleep') as wait,patch.object(ds,'request_json',side_effect=ds.PayloadError('invalid JSON')) as request:
            with self.assertRaises(ds.PayloadError):ds.get_json('a',300)
            self.assertEqual(request.call_count,2)
        with patch.object(ds,'request_json',side_effect=HTTPError('u',429,'blocked',{'Retry-After':'31'},None)) as request:
            with self.assertRaises(HTTPError) as ctx:ds.get_json('a',300)
            self.assertIn('31 秒',ds.reason(ctx.exception))
            self.assertEqual(request.call_count,1)
            ctx.exception.close()
        self.assertIn('DNS',ds.reason(ds.urllib.error.URLError(ds.socket.gaierror())))
        self.assertIn('证书',ds.reason(ds.ssl.SSLCertVerificationError()))
        self.assertIn('JSON',ds.reason(json.JSONDecodeError('bad','',0)))
        self.assertIn('KeyError',ds.reason(KeyError('private-path')))
        self.assertNotIn('private-path',ds.reason(KeyError('private-path')))

    def test_failed_lib_is_eligible_and_repaired_without_losing_history(self):
        self.idx.sync()
        saved=self.idx.items('FlagGems')
        self.current['truncated']=True
        self.idx.sync(True,'FlagGems')
        self.assertIn('截断',self.idx.summary()['errors']['FlagGems'])
        self.assertEqual(saved,self.idx.items('FlagGems'))
        self.assertIn('FlagGems',ds.scan_set(self.idx.data,ds.time.time()))
        self.current=tree('abs','gamma')
        self.idx.sync(True,'FlagGems')
        self.assertNotIn('FlagGems',self.idx.summary()['errors'])
        self.assertNotEqual(saved,self.idx.items('FlagGems'))

    def test_examples_never_become_tasks(self):
        self.current['tree'].append(dict(type='blob',path='examples/solver.py',sha='a'*40))
        self.idx.sync()
        view=self.idx.items('FlagGems')
        self.assertEqual(view['examples'],['examples/solver.py'])
        self.assertNotIn('solver',[x['key'] for x in view['rows']])
        self.current['tree'].append(dict(type='blob',path='doc/demo.ipynb',sha='a'*40))
        self.idx.sync(True,'FlagGems')
        self.assertEqual(self.idx.summary()['events'][0]['kind'],'新增示例')
        self.assertNotIn('demo',lab.CATALOG)
        self.assertFalse(ds.example_files({'../examples/a.py':'','vendor/demo/x.py':'','examples/b.exe':''}))

    def test_invalid_inputs(self):
        self.assertFalse(ds.listed([meta('../conf'),meta('foo?x'),dict(meta('FlagOther'),full_name='bad/repo')]))
        with self.assertRaises(ValueError):self.idx.start(True,'../../test')
        self.assertFalse(ds.index_paths({'tests/test_a;echo.py':'x','third_party/tests/test_x.py':'s'}))
        self.assertFalse(ds.index_paths({'tests/test_utils.py':'x','src/pkg/ops/only.py':'x'}))
        with self.assertRaises(ValueError):self.idx.options('pin','FlagGems/not_found')
        self.page=[];self.idx.sync()
        self.assertTrue(self.idx.summary()['error'])

    def test_scoped_recheck_and_new_op(self):
        self.idx.sync()
        self.current=tree('abc')
        self.idx.sync(True,'FlagGems')
        self.assertEqual(self.idx.items('FlagGems')['rows'][0]['key'],'abc')
        self.assertIn('abs',[x for e in self.idx.summary()['events'] for x in e['ops']])
        self.assertIn('abs',lab.CATALOG)

    def test_release_pinned(self):
        s=lab.SEED
        self.assertGreater(len(s['unary']),8)
        self.assertEqual(lab.CATALOG['abs']['official_test'],'tests/test_abs.py::test_abs')
        self.assertNotIn('abs',ds.attach({},s,'0'*64))
        cfg=lab.CATALOG['abs']
        self.assertEqual(cfg['dtypes'],['float32'])
        self.assertIn('mm',s['ops'])
        self.assertFalse(cfg['verified'])

    def test_config_no_remote_or_hardware(self):
        v=recipes.LocalRecipes(self.p,lab.CATALOG,{'FlagGems':ds.PIN})
        user=dict(schema='flagos.recipe/1',op='abs',library='FlagGems',revision=ds.PIN,dtype='float32',shape=[1024,1024])
        key=v.put(dict(user,gpu_uid='private',command='fake',paths='omit'))
        self.assertEqual(v.get(key),user)
        for extra in (dict(shape=[True,1]),dict(op='unknown'),dict(revision='master'),dict(dtype='float16')):
            with self.assertRaises(ValueError):v.put(dict(user,**extra))
        with self.assertRaises(ValueError):v.get('../secret')
    def test_public_endpoint_stays_local(self):
        import http.client, threading
        from http.server import ThreadingHTTPServer
        original=lab.INDEX,lab.RECIPES
        lab.INDEX=self.idx
        lab.RECIPES=recipes.LocalRecipes(self.p/'recipes',lab.CATALOG,{'FlagGems':ds.PIN})
        srv=ThreadingHTTPServer(('127.0.0.1',0),lab.Handler)
        srv.address='127.0.0.1:'+str(srv.server_port)
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        def cleanup():
            srv.shutdown();srv.server_close()
            lab.INDEX,lab.RECIPES=original
        self.addCleanup(cleanup)
        def request(path,obj=None,origin=None):
            con=http.client.HTTPConnection(srv.address,timeout=3)
            con.request('GET' if obj is None else 'POST',path,None if obj is None else json.dumps(obj),{'Origin':origin or 'http://'+srv.address,'X-Lab':'1'})
            r=con.getresponse()
            code=r.status;raw=r.read();con.close()
            return code,json.loads(raw) if code==200 else {}
        self.idx.sync()
        self.assertEqual(request('/registry')[1]['total'],1)
        self.assertEqual(request('/registry/FlagGems')[1]['rows'][0]['key'],'abs')
        self.assertEqual(request('/registry',{'action':'auto','value':False},'https://external.example')[0],403)
        self.assertTrue(request('/registry',{'action':'auto','value':False})[1]['error'])
        self.assertNotIn('auto',request('/registry')[1])
        self.assertTrue(request('/registry',{'action':'sync','repo':'unknown'})[1]['error'])
        config=dict(schema='flagos.recipe/1',op='abs',library='FlagGems',revision=ds.PIN,dtype='float32',shape='all')
        response=request('/api/v1/recipes',config)[1]
        self.assertEqual(request('/api/v1/recipes/'+response['id'])[1],config)
        self.assertEqual(request('/api/v1/recipes/validate',config)[1],config)
        self.assertEqual(request('/api/v1/recipes/'+'d'*64)[0],404)
        self.assertEqual(request('/plan/new_activation/none/repair')[0],400)

    def test_seven_failures_are_separate_and_a_focused_retry_does_not_clear_others(self):
        names=['FlagCV','FlagGems-sglang','FlagGems-vllm','FlagAudio','FlagFFT','FlagOmni','FlagSparse']
        self.page += [meta(n) for n in names]
        self.idx.sync()
        original=self.idx.items('FlagCV')
        def interrupted(path,cap):
            if 'git/trees/' in path and any('/'+n+'/' in path for n in names):
                raise json.JSONDecodeError('Expecting value','',0)
            return self.fetch(path,cap)
        self.idx.fetch=interrupted
        self.page=[meta(m['name'],2) for m in self.page]
        self.idx.sync(True)
        details=self.idx.summary()
        self.assertEqual(len(details['errors']),7)
        self.assertIn('JSON',details['errors']['FlagCV'])
        self.assertEqual(original,self.idx.items('FlagCV'))
        self.assertEqual(details['total'],8)
        self.assertIn('1 / 8',details['message'])
        self.idx.fetch=self.fetch
        self.idx.sync(True,'FlagCV')
        self.assertEqual(len(self.idx.summary()['errors']),6)
        self.idx.sync(True)
        self.assertFalse(self.idx.summary()['errors'])

    def test_partial_budget(self):
        self.limit=3
        self.idx.sync()
        self.assertTrue(self.idx.summary()['pending'])
        self.assertEqual(self.idx.summary()['scanned'],0)
        self.assertTrue(self.idx.summary()['error'])

    def test_source_only_is_not_a_test(self):
        out=ds.index_paths({'src/lib/kernels/op_z.cu':'a','benchmark/bench_op_z.cpp':'b','tests/README.md':'c'})
        self.assertIn('op_z',out)
        self.assertNotIn('test',out['op_z'])

if __name__=='__main__':unittest.main()
