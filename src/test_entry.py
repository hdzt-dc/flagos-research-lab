import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import lab
import discovery


class EntryTests(unittest.TestCase):
    def test_release_checks_nested_sources(self):
        import build_portable as pack
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as folder, patch.object(pack,'ROOT',Path(folder)/'app'):
            for name in (*pack.RELEASE,'src/README.md','src/new.py','local-only.txt'):
                path=pack.ROOT/name
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(name.encode())
            dest=Path(folder)/'release.zip'
            pack.update_source()
            first=(pack.ROOT/pack.DEVELOPER).read_bytes()
            pack.update_source()
            self.assertEqual(first,(pack.ROOT/pack.DEVELOPER).read_bytes())
            (pack.ROOT/'src/new.py').write_bytes(b'changed')
            with self.assertRaises(ValueError):pack.build(dest)
            self.assertFalse(dest.exists())
            pack.update_source()
            pack.build(dest)
            with ZipFile(dest) as release:
                self.assertNotIn('local-only.txt',release.namelist())
                pack.verify(release.read(pack.DEVELOPER),pack.sources())
                self.assertEqual(release.read('src/new.py'),b'changed')
            with self.assertRaises(FileExistsError):pack.build(dest)

    def test_browser_launcher(self):
        launcher=(lab.ROOT.parent/'FlagOS-Lab.cmd').read_text(encoding='ascii').lower()
        self.assertNotIn('wsl',launcher)
        self.assertNotIn('ubuntu',launcher)
        self.assertIn('preview.html',launcher)
        self.assertIn('windowsapps',launcher)
        self.assertNotIn('wsl', (lab.ROOT.parent/'preview.html').read_text(encoding='utf8').lower())

    def test_startup_never_spawns_subsystem(self):
        with tempfile.TemporaryDirectory() as t, patch.object(lab,'HOME',Path(t)), patch.object(lab.sys,'argv',['lab.py','--check']), patch.object(lab.subprocess,'Popen') as popen, patch('shutil.which',return_value=None):
            with patch.object(lab,'detect',return_value=[]):
                lab.main()
            for invocation in popen.call_args_list:
                self.assertNotIn('wsl',str(invocation).lower())
                self.assertNotIn('ubuntu',str(invocation).lower())

    def test_no_install_commands_in_entry(self):
        code=(lab.ROOT/'lab.py').read_text('utf8')
        self.assertNotIn('--install',code)
        self.assertNotIn('--update',code)
        self.assertIn('/ubuntu',code)

    def test_catalogue_without_network(self):
        with tempfile.TemporaryDirectory() as t:
            idx=discovery.Discovery(Path(t),lab.SEED,lab.CATALOG)
            lab.restore_catalog(idx)
            state=idx.summary()
            self.assertGreater(state['updated'],0)
            self.assertTrue(state['repos'])
            self.assertTrue(any(x['when'] for x in state['repos']))
            idx.data=dict(idx.data,updated=state['updated']+10)
            lab.restore_catalog(idx)
            self.assertEqual(idx.summary()['updated'],state['updated']+10)
