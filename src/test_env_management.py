"""Offline regression tests, never referencing an actual experiment directory."""
import http.client, json, os, tempfile, unittest, threading
from pathlib import Path
from unittest.mock import patch
import lab, lab_storage as st, environments as rt

class EnvironmentManagement(unittest.TestCase):
    def setUp(self):
        area=tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.tmp=Path(area.name).resolve()
        self.home=self.tmp/'.flagos-lab'
        self.store=st.LocalStore(self.home)
        self.home.mkdir()
        self.code='repair:'+rt.online_key(True)
        self.base=self.home/'repair'/rt.online_key(True)
        self.origin=self.tmp/'original'
        self.origin.mkdir()
        self.local=self.base/'env/lib/python3.12/site-packages'
        self.local.mkdir(parents=True)
        (self.local/'lab-base.pth').write_text(str(self.origin)+'\n')
        (self.base/'origin').write_text(str(self.tmp/'bin/python')+'|3.12.0')
        (self.base/st.MARK).write_text('repair/'+self.base.name)
        self.cache=self.home/'cache/pip'
        self.cache.mkdir(parents=True)
        (self.cache/'archive').write_bytes(b'x'*88)
        self.history=self.home/'runs/sample'
        self.history.mkdir(parents=True)
        (self.history/'result.json').write_text('{}')
        self.patch=patch.object(lab,'HOME',self.home)
        self.patch.start()
        self.addCleanup(self.patch.stop)
    def package(self,where,name,v):
        folder=where/(name+'-'+v+'.dist-info')
        folder.mkdir()
        (folder/'METADATA').write_text('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+v+'\n')
    def test_locations_and_origin(self):
        self.package(self.origin,'pandas','2.2')
        self.package(self.origin,'torch','2.10')
        self.package(self.local,'pandas','2.3')
        p=self.store.command(dict(action='packages',id=self.code))['packages']
        self.assertEqual([(x['name'],x['version'],x['path']) for x in p],[('pandas','2.3',str(self.local)),('torch','2.10',str(self.origin))])
        self.assertNotEqual(p[0]['source'],p[1]['source'])
        self.assertFalse((self.origin/'__pycache__').exists())
    def test_inventory_matches_planner(self):
        report=rt.plan(self.home,True,None,'repair',live=True)
        row={x['id']:x for x in self.store.inventory()['items']}
        self.assertEqual(report['install_path'],row[self.code]['venv'])
        self.assertEqual(row['pip']['size'],88)
        self.assertEqual(row['history']['size'],2)
        self.assertTrue(row[self.code]['live'])
        self.assertTrue(row['history']['blocked'])
        with patch.object(st,'open_local') as op:
            self.store.command(dict(action='open',id=self.code,path='../'))
            op.assert_called_once_with(self.base/'env')
    def test_forbid_arbitrary_paths_and_unmanaged(self):
        for code in ['..','/tmp','root','history','packs',self.code+'../../','standard:other']:
            with self.assertRaises(ValueError):self.store.preview(code)
        with self.assertRaises(ValueError):self.store.remove('fake')
        (self.base/st.MARK).unlink()
        with self.assertRaises(ValueError):self.store.preview(self.code)
        self.assertTrue(self.base.is_dir())
    def test_unavailable_location(self):
        self.store.config.write_text('not json')
        with self.assertRaises(ValueError): self.store.root()
        self.store.change('')
        self.assertEqual(self.store.root(),self.home)
        self.assertTrue(self.cache.is_dir())
    def test_changed_files_and_cleanup_scope(self):
        # File operations stay in throwaway folders. Simulate Linux capability on Windows.
        with patch.object(st.LocalStore,'reason',return_value=''):
            token=self.store.preview('pip')['token']
            (self.cache/'other').write_text('larger')
            with self.assertRaises(ValueError):self.store.remove(token)
            self.assertTrue(self.cache.exists())
            token=self.store.preview('pip')['token']
            self.store.command(dict(action='confirm',token=token))
            self.assertFalse(self.cache.exists())
            with self.assertRaises(ValueError):self.store.remove(token)
            token=self.store.preview(self.code)['token']
            self.store.remove(token)
            self.assertFalse(self.base.exists())
            self.assertTrue(self.history.is_dir())
            self.assertTrue(self.origin.is_dir())
    def test_location_roundtrip(self):
        dest=self.tmp/'storage with space'
        with patch.object(st,'probe_folder',return_value=None):
            self.store.activate(dest)
            active=lab.data_home()
            self.assertEqual(active.parent,dest)
            self.assertTrue(self.cache.exists())
            self.assertTrue(rt.plan(active,True,None,'repair',live=True)['install_path'].startswith(str(active)))
            self.store.change('')
            self.assertEqual(lab.data_home(),self.home)
            self.assertTrue(active.exists())
            self.store.activate(dest)
            self.assertEqual(lab.data_home(),active)
            (active/st.MARK).unlink()
            with self.assertRaises(ValueError):self.store.root()
            self.store.change('')
            with self.assertRaises(ValueError):self.store.activate(dest)
            with self.assertRaises(ValueError):self.store.activate(self.home/'cache')
            self.assertEqual(lab.data_home(),self.home)
    def test_approval_scope(self):
        with patch.object(st,'can_remove',return_value=True):
            with patch.object(rt,'source_python',return_value=self.base/'env/bin/python'):
                with self.assertRaises(ValueError): self.store.preview(self.code)
            token=self.store.preview(self.code)['token']
            with patch.object(st.time,'monotonic',return_value=10**15):
                with self.assertRaises(ValueError):self.store.remove(token)
            self.assertTrue(self.base.exists())
            (self.base/st.MARK).unlink()
            with self.assertRaises(ValueError):self.store.preview(self.code)
            (self.base/'ready.json').write_text(json.dumps(dict(mode='repair',key=self.base.name)))
            (self.base/'env/pyvenv.cfg').write_text('home = test')
            self.assertEqual(self.store.preview(self.code)['item']['id'],self.code)
    def test_probe_failure_does_not_switch(self):
        with patch.object(st,'probe_folder',side_effect=ValueError('unsupported')):
            with self.assertRaises(ValueError):self.store.activate(self.tmp/'blocked')
        self.assertEqual(self.home,self.store.root())
    def test_windows_path_conversion(self):
        with patch.object(st.machine,'wsl',return_value=True),patch.dict(os.environ,WSL_DISTRO_NAME='Ubuntu'):
            from pathlib import PurePosixPath
            self.assertEqual(st.windows_path(PurePosixPath('/mnt/d/Test')),'D:'+chr(92)+'Test')
            self.assertEqual(st.windows_path(PurePosixPath('/home/user')),chr(92)*2+'wsl.localhost'+chr(92)+'Ubuntu'+chr(92)+'home'+chr(92)+'user')
    def test_paths(self):
        for bad in ('../danger','~/.flagos-lab/../x','relative/path','//host/share\0','x\n',123):
            with self.assertRaises(ValueError):self.store.change(bad)
        self.assertFalse(self.store.config.exists())
    def test_symlink(self):
        try: (self.cache/'foreign').symlink_to(self.origin,target_is_directory=True)
        except OSError:self.skipTest('symbolic links unavailable')
        self.assertEqual(st.usage(self.cache),88)
        with self.assertRaises(ValueError):st.validate_folder(self.cache/'foreign')
    @unittest.skipUnless(os.name=='posix','Real Linux filesystem required')
    def test_posix_ownership(self):
        with self.store.exclusive():
            with self.assertRaises(ValueError):
                with st.LocalStore(self.home).exclusive(): pass
        with patch.object(rt,'source_python',return_value=self.base/'env/bin/python'):
            with self.assertRaises(ValueError):self.store.preview(self.code)
        self.store.remove(self.store.preview(self.code)['token'])
        self.assertTrue(self.origin.exists())
        self.assertTrue(self.history.exists())
    @unittest.skipUnless(os.name=='posix','Linux venv path policy')
    def test_custom_root(self):
        other=self.tmp/'location'
        self.store.change(str(other))
        new=lab.data_home()
        self.assertEqual(new.parent,other)
        self.assertNotEqual(new,self.home)
        self.assertTrue(self.cache.exists())
        self.assertTrue(rt.plan(new,False,None,'standard',live=True)['install_path'].startswith(str(new)))
        self.store.change('')
        self.assertEqual(lab.data_home(),self.home)
        self.assertTrue(new.exists())
        self.store.change(str(other))
        self.assertEqual(lab.data_home(),new)
        (new/st.MARK).unlink()
        with self.assertRaises(ValueError):lab.data_home()
        self.store.change('')
    def test_local_api(self):
        s=lab.ThreadingHTTPServer(('127.0.0.1',0),lab.Handler)
        s.address='127.0.0.1:'+str(s.server_port)
        threading.Thread(target=s.serve_forever,daemon=True).start()
        def request(body=None,origin=True):
            c=http.client.HTTPConnection(s.address,timeout=10)
            c.request('GET' if body is None else 'POST','/api/v1/storage',None if body is None else json.dumps(body),
                      {'Origin':'http://'+s.address,'X-Lab':'1','Content-Type':'application/json'} if origin else {})
            r=c.getresponse()
            raw=r.read()
            c.close()
            return json.loads(raw) if r.status==200 else r.status
        try:
            self.assertEqual(request()['root'],str(self.home))
            self.assertEqual(request(dict(action='packages',id=self.code)),dict(packages=[]))
            self.assertEqual(request(dict(action='location',parent=''),False),403)
            self.assertTrue(request(dict(action='preview',id='history'))['error'])
            self.assertTrue(request(dict(action='confirm',token='oops'))['error'])
            with lab.lock:self.assertTrue(request(dict(action='location',parent=''))['error'])
            self.assertFalse(self.store.config.exists())
            self.assertEqual(request(dict(action='location',parent=''))['root'],str(self.home))
        finally:
            s.shutdown()
            s.server_close()

