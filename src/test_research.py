import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import discovery as d
import profiles
import compat


class ResearchChecks(unittest.TestCase):
    def test_policy(self):
        eligible={name for name, info in d.CATEGORIES.items()
                  if info['category'] in ('实验库（已接入）','算子/内核库（未接入）')}
        self.assertEqual(eligible,d.DEEP)
        data=d.read_json(Path(__file__).with_name('bundled-index.json'),{})
        data['repos']['new-project']={'archived':False}
        self.assertTrue(set(d.scan_set(data,0)).issubset(eligible))
        with self.assertRaises(ValueError):
            d.scan_repo('FlagQuantum',{},lambda *a:self.fail('unexpected network'))

    def test_preserve_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            p=profiles.Profiles(Path(td))
            meta=dict(pushed='one',branch='main')
            snapshot=dict(meta,sha='a'*40,blocks=[['p','original']],fetched_at=int(d.time.time()))
            with patch.object(profiles,'fetch',return_value=snapshot):
                p.update('docs',meta,{})
            self.assertFalse(p.get('docs',meta)['stale'])
            meta['pushed']='two'
            self.assertTrue(p.get('docs',meta)['stale'])
            with patch.object(profiles,'fetch',side_effect=TimeoutError()):
                p.update('docs',meta,{})
            old=p.get('docs',meta)
            self.assertTrue(old['stale'])
            self.assertEqual(old['blocks'],snapshot['blocks'])
            self.assertIn('error',old)
            with patch.object(profiles,'fetch',return_value=dict(snapshot,sha='b'*40,pushed='two')):
                p.update('docs',meta,{})
            self.assertFalse(p.get('docs',meta)['stale'])

    def test_no_active_html(self):
        doc=profiles.Document()
        doc.feed('<p onclick="bad()">原文<script>attack()</script><img onerror="evil()"></p>')
        doc.flush()
        self.assertEqual(doc.blocks,[['p','原文']])

    def test_docs_not_proof(self):
        facts=profiles.assess([['p','CUDA installation']],[],False,False,{})
        states={x['label']:x['state'] for x in facts}
        self.assertEqual(states['硬件环境'],'有证据')
        self.assertEqual(states['算子入口'],'不适用')
        self.assertEqual(states['测试'],'未确认')
        self.assertEqual(states['发布版本'],'缺失')

    def test_compat_refuses_unknown_content(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/compat.INIT
            path.parent.mkdir(parents=True)
            path.write_text('unreviewed')
            with self.assertRaises(ValueError):
                compat.apply_online(Path(td),compat.REV,'12.0')
            self.assertEqual(path.read_text(),'unreviewed')

    def test_compat_only_changes_checked_imports(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            path=base/compat.INIT
            path.parent.mkdir(parents=True)
            text=''.join('from flag_blas.runtime.backend._nvidia.hopper.ops.'+n+' import '+n+'\n' for n in ('bfgemm','hgemm','sgemm'))
            path.write_bytes((text+'from .tpmv import ctpmv\n__all__ = ["sgemm", "hgemm", "bfgemm", "ctpmv"]\n').encode())
            axpy=base/'axpy.py'
            axpy.write_bytes(b'unchanged')
            with patch.object(compat,'INIT_HASH',hashlib.sha256(path.read_bytes()).hexdigest()):
                for rev,cap in [(compat.REV,'9.0'),('0'*40,'12.0')]:
                    with self.assertRaises(ValueError):compat.apply_online(base,rev,cap)
                result=compat.apply_online(base,compat.REV,'12.0')
            self.assertNotIn('hopper',path.read_text())
            self.assertEqual(axpy.read_bytes(),b'unchanged')
            self.assertEqual(result['patch_sha256'],hashlib.sha256(result['diff'].encode()).hexdigest())
