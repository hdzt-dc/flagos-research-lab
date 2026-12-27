from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import machine

class TestStorage(TestCase):
    def measure(self, windows, linux=937):
        host=None if windows is None else dict(volume='C:', available=windows*machine.GiB, size=400*machine.GiB)
        quota=SimpleNamespace(free=linux*machine.GiB, total=1024*machine.GiB)
        with patch.object(machine,'wsl',return_value=True), patch.object(machine,'host_drive',return_value=host), patch.object(machine.shutil,'disk_usage',return_value=quota):
            return machine.storage(Path('/').resolve())

    def test_unmapped(self):
        self.assertIsNone(self.measure(None)['usable'])

    def test_physical_limit(self):
        self.assertEqual(self.measure(122)['usable'],122*machine.GiB)

    def test_virtual_limit(self):
        self.assertEqual(self.measure(122,20)['usable'],20*machine.GiB)

    def test_host_output(self):
        raw=b'\xef\xbb\xbf{"volume":"C:","available":123,"size":400}'
        with patch.object(machine.Path,'is_file',return_value=True), patch.dict(machine.os.environ,WSL_DISTRO_NAME='Ubuntu'), patch.object(machine.subprocess,'check_output',return_value=raw):
            self.assertEqual(machine.host_drive()['available'],123)
