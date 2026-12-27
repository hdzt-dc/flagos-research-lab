import json, tempfile, tarfile, unittest
from pathlib import Path
from unittest.mock import patch
import lab, environments as rt

class Modes(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.card=dict(index='0',name='Offline test',cap='12.0',driver='620.0',uid='dummy',ready=True,memory=8192)

    def test_selection(self):
        for op in lab.CATALOG:
            self.assertEqual(len(lab.selection(op)),3 if lab.CATALOG[op].get('adapter')=='unary' else 6)
            self.assertEqual(len(lab.selection(op,'all','2')),1 if lab.CATALOG[op].get('adapter')=='unary' else 2)
        self.assertEqual(lab.selection('softmax','float32','1'),{('torch.float32',1024,1024)})
        for arg in [('float64','1'),('all','4'),('float16','-1')]:
            with self.assertRaises(ValueError): lab.selection('softmax',*arg)

    def test_invalid_digest_and_mismatched_profile(self):
        b=self.root/'origin'
        for name in ['runtime','source','env']: (b/name).mkdir(parents=True)
        (b/'runtime/hello').write_text('test')
        (b/'ready.json').write_text('{}')
        (b/'bundle.json').write_text(json.dumps(rt.profile_for(True,False)))
        tar=self.root/'lab.tar'
        sha=rt.export_pack(b,tar)
        dest=self.root/'local'
        with self.assertRaises(ValueError): rt.restore(tar,'0'*64,dest,rt.profile_for(True,False))
        with self.assertRaises(ValueError): rt.restore(tar,sha,dest,rt.profile_for(False,True))
        self.assertFalse(dest.exists())
        rt.restore(tar,sha,dest,rt.profile_for(True,False))
        self.assertEqual((dest/'runtime/hello').read_text(),'test')
        self.assertFalse((dest/'ready.json').exists())

    def test_inspect_not_install(self):
        with patch.object(lab,'HOME',self.root),patch('environments.inspect_python',return_value={'python':'3.12.6','packages':{'torch':rt.TORCH}}),patch('subprocess.Popen') as proc:
            lab.lock.acquire()
            lab.run('softmax',self.card,'all','all','repair','inspect')
            self.assertFalse(lab.lock.locked())
            self.assertIn('triton',lab.status['log'])
            self.assertIn(rt.TORCH,lab.status['log'])
            proc.assert_not_called()
            self.assertFalse(list(self.root.iterdir()))

    def test_driver_block_precedes_network(self):
        card=dict(self.card,driver='535.2')
        for m in rt.MODES:
            with patch('environments.inspect_python',return_value={'python':'3.12.6','packages':{}}),patch('urllib.request.urlopen') as network:
                with self.assertRaisesRegex(RuntimeError,'570'):
                    rt.prepare(self.root,True,card,m,self.fail,{},self.fail)
                network.assert_not_called()

    def test_repair_plan(self):
        self.assertEqual(rt.gaps({'torch':rt.TORCH,'triton':'2.1.1'},dict(torch=rt.TORCH,triton=rt.TRITON,numpy='')),dict(triton=rt.TRITON,numpy=''))

    @patch('lab.latest.head',return_value='a'*40)
    def test_modes_dispatch(self,head):
        rows=[dict(flaggems_ms=0.007,speedup=1.)]
        result=dict(env=dict(preparation=dict(mode='repair',action='reuse',seconds=2.8)),rows=rows)
        with patch('environments.plan',return_value={'issues':[]}),patch('lab.run',return_value=result) as fake:
            lab.lock.acquire()
            lab.compare_modes('softmax',self.card,'float32','1','standard','ab')
            head.assert_called_once_with('FlagGems')
            self.assertTrue(all(c.kwargs['revision']=='a'*40 for c in fake.call_args_list))
            self.assertEqual([c.args[4] for c in fake.call_args_list],['standard','repair','repair','standard'])
            self.assertTrue(all(c.args[2:4]==('float32','1') for c in fake.call_args_list))
            self.assertFalse(lab.lock.locked())
            self.assertIn('ABBA',lab.status['message'])

    @patch('lab.latest.head',return_value='a'*40)
    def test_stop_on_failure(self,head):
        with patch('environments.plan',return_value={'issues':[]}),patch('lab.run',return_value=None) as fake:
            lab.lock.acquire()
            lab.compare_modes('softmax',self.card,'float32','1','repair','ab')
            self.assertEqual(fake.call_count,1)
            self.assertFalse(lab.lock.locked())
            self.assertNotIn('ABBA',lab.status['message'])

    def test_two_modes_one_source(self):
        import zipfile
        path=self.root/'assets'/'FlagGems-5.4.0.zip'
        path.parent.mkdir()
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('FlagGems-5.4.0/tests/test_softmax.py','ok')
        with patch.dict(rt.os.environ,FLAGOS_ASSET_BASE=str(self.root)), patch.object(rt,'GEMS',rt.digest(path)), patch.object(rt,'download_source',side_effect=AssertionError('unexpected network')):
            for mode in rt.MODES:
                base=self.root/mode/'key'
                base.mkdir(parents=True)
                out=rt.fetch_source(base,True,False)
                self.assertEqual((out/'tests/test_softmax.py').read_text(),'ok')
                self.assertEqual(rt.fetch_source(base,True,False),out)
            path.write_bytes(b'not the source')
            base=self.root/'repair'/'bad'
            base.mkdir()
            with patch.object(rt,'source_archives',return_value=[path]),self.assertRaises(RuntimeError):
                rt.fetch_source(base,True,False)
            self.assertFalse((base/'source').exists())

    def test_live_prepare_returns_runtime_key(self):
        selected=self.root/'selected'; selected.mkdir()
        report=dict(issues=[],key=rt.online_key(False),cached=False)
        info=dict(python='3.12.6',packages={'pip':'1'},paths=[])
        fake_py=self.root/'env/bin/python'
        with patch.object(rt,'plan',return_value=report), patch.object(rt,'source_python',return_value=fake_py), patch.object(rt,'inspect_python',return_value=info), patch.object(rt,'overlay',return_value=fake_py), patch.object(rt,'gaps',return_value={}):
            py,src,prep=rt.prepare(self.root,False,self.card,'repair',lambda *a,**k:None,{},lambda m:None,selected=selected)
        self.assertEqual(prep,dict(mode='repair',action='reuse',key=rt.online_key(False)))
        self.assertEqual(src,selected)
        self.assertEqual(py,fake_py)

    def _prepare_cached_standard(self, gems, live):
        key = rt.online_key(gems) if live else rt.key_for(gems, False)
        base = self.root / 'standard' / key
        py = rt.python_path(base / 'env')
        py.parent.mkdir(parents=True)
        py.write_text('stub', encoding='utf8')
        (base / 'bundle.json').write_text(json.dumps(rt.profile_for(gems, False)), encoding='utf8')
        cfg = base / 'env' / 'pyvenv.cfg'
        cfg.write_text('stale', encoding='utf8')
        cached_source = base / 'source'
        cached_source.mkdir(parents=True)
        report = dict(issues=[], key=key, cached=True)
        return key, base, py, cfg, cached_source, report

    def test_standard_cached_live_prepare_returns_selected_source_and_key(self):
        for gems in (False, True):
            with self.subTest(gems=gems):
                selected = self.root / ('selected-%s' % gems)
                selected.mkdir()
                key, base, py, cfg, cached_source, report = self._prepare_cached_standard(gems, True)
                with patch.object(rt, 'plan', return_value=report), patch.object(rt, 'fetch_source', side_effect=AssertionError('live cache must not load fixed source')):
                    got_py, got_src, prep = rt.prepare(self.root, gems, self.card, 'standard', lambda *a, **k: None, {}, lambda m: None, selected=selected)
                self.assertEqual(got_py, py)
                self.assertEqual(got_src, selected)
                self.assertEqual(prep, dict(mode='standard', action='cache', key=key))
                self.assertNotEqual(cfg.read_text(encoding='utf8'), 'stale')

    def test_standard_cached_offline_prepare_keeps_cached_source_and_key(self):
        for gems in (False, True):
            with self.subTest(gems=gems):
                key, base, py, cfg, cached_source, report = self._prepare_cached_standard(gems, False)
                with patch.object(rt, 'plan', return_value=report), patch.object(rt, 'fetch_source', side_effect=AssertionError('cached offline must not download')):
                    got_py, got_src, prep = rt.prepare(self.root, gems, self.card, 'standard', lambda *a, **k: None, {}, lambda m: None)
                self.assertEqual(got_py, py)
                self.assertEqual(got_src, cached_source)
                self.assertEqual(prep, dict(mode='standard', action='cache', key=key))

if __name__=='__main__': unittest.main()
