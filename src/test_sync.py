"""Offline regression tests for catalogue transport, status and local diagnostics."""
import http.client, io, json, tempfile, unittest, gzip
from pathlib import Path
from unittest.mock import patch
from test_discovery import meta,tree
import discovery as d

class Reply(io.BytesIO):
    def __init__(self,body,expected=None,enc='identity'):
        super().__init__(body)
        self.status=200
        self.headers={'Content-Encoding':enc,'Content-Length':str(len(body) if expected is None else expected)}

class Checks(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)
        self.idx=d.Discovery(self.root,{},{})

    def test_auto_due_and_quota(self):
        self.idx.offline=False
        self.idx.launch_checked=True
        self.idx.data['repos']['FlagSparse']={'archived':False}
        self.idx.next_auto=1100
        with patch.object(d.time,'time',return_value=1000),patch.object(self.idx,'start',return_value=True) as start,patch.object(d,'_resume_at',0):
            self.assertFalse(self.idx.automatic())
            self.assertTrue(self.idx.automatic('FlagSparse'))
            start.assert_called_once_with(True,'FlagSparse')
            start.reset_mock()
            self.idx.next_auto=950
            d.observe_quota({'X-RateLimit-Remaining':'0','X-RateLimit-Reset':'1200'})
            self.assertFalse(self.idx.automatic())
            start.assert_not_called()
            with patch.object(d.time,'time',return_value=1206):
                self.assertTrue(self.idx.automatic())
                start.assert_called_once_with(True)

    def test_short_read_then_retry_and_history(self):
        data=b'['+b' '*321154
        replies=iter([Reply(data,368028),Reply(b'[]')])
        rows=[]
        def read(url,cap):return d.parse_reply(next(replies),cap)
        with patch.object(d,'request_json',read), patch.object(d.time,'sleep'):
            self.assertEqual(d.traced(d.get_json,rows.append)('orgs/flagos-ai/repos',400000)[0],[])
        self.assertEqual([i['attempt'] for i in rows],[1,2])
        self.assertEqual((rows[0]['status'],rows[0]['expected'],rows[0]['received']),(200,368028,321155))
        self.assertIn('不完整',rows[0]['error'])
        self.assertNotIn('error',rows[1])
        self.assertEqual(d.parse_reply(Reply(gzip.compress(b'[1]'),enc='gzip'),90)[0],[1])
        with self.assertRaises(d.PayloadError): d.parse_reply(Reply(gzip.compress(b'[]')[:-3],enc='gzip'),75)

    def test_history_on_failed_inventory_and_manual_recovery(self):
        names=['FlagCV','FlagGems-sglang','FlagGems-vllm','FlagAudio','FlagFFT','FlagRAND','FlagOmni']
        self.idx.data['errors']={name:'上游响应异常，未覆盖旧记录' for name in names}
        self.idx.data['repos']=d.listed([meta('FlagGems')]+[meta(n) for n in names])
        old=json.dumps(self.idx.data,sort_keys=True)
        def bad(url,limit):
            return d.parse_reply(Reply(b'NOT-SAVED-private',368028),limit)
        with patch.object(d,'request_json',bad),patch.object(d,'web_inventory',side_effect=TimeoutError()),patch.object(d.time,'sleep'):
            self.idx.sync()
        self.assertEqual(json.dumps(self.idx.data,sort_keys=True),old)
        report=self.idx.records()['history'][0]
        self.assertNotIn('NOT-SAVED',json.dumps(report))
        self.assertFalse(report['saved'])
        self.assertEqual(report['checked'],[])
        self.assertEqual(report['failed'],[])
        self.assertEqual(report['retries'],1)
        self.assertIn('第 1 页',report['problem'])
        def recovered(url,limit):
            if url.startswith('orgs/'):obj=[meta('FlagGems')]+[meta(n) for n in names]
            elif 'releases/latest' in url:obj=dict(tag_name='v1')
            elif 'commits?' in url:obj=[dict(sha='a'*40)]
            else:obj=tree('abs')
            return d.parse_reply(Reply(json.dumps(obj).encode()),limit)
        with patch.object(d,'request_json',recovered):
            self.idx.sync(True)
            self.assertFalse(self.idx.summary()['errors'])
            self.assertEqual(self.idx.records()['history'][0]['success'],8)
            for _ in range(9):self.idx.sync(True,'FlagCV')
        logs=d.Discovery(self.root,{},{}).records()['history']
        self.assertEqual(len(logs),8)
        self.assertEqual(logs[0]['scope'],'FlagCV')

    def test_broken_second_page(self):
        def part(path,limit):
            if 'page=2' in path.split('&')[-1]:raise d.PayloadError('传输中断')
            return [meta('FlagGems')]+[meta('Flag'+str(i)) for i in range(99)],33
        self.idx.fetch=part
        self.idx.data['updated']=100
        self.idx.sync()
        self.assertIn('第 2 页',self.idx.error)
        self.assertEqual(self.idx.data['updated'],100)
        self.assertFalse(self.idx.data['repos'])
        self.assertFalse(self.idx.path.exists())

    def test_gzip_over_limit(self):
        with self.assertRaises(d.SizeLimit):
            d.parse_reply(Reply(gzip.compress(b"x"*2048),enc="gzip"),512)

    def test_nested_limit_and_snapshot(self):
        def folder(key,name,kind,child):
            return dict(sha=key*40,truncated=False,tree=[dict(path=name,type=kind,sha=child*40)])
        def fetch(url,cap):
            if url.endswith("main"):return folder("a","tests","tree","b"),32
            if url.endswith("b"*40):return folder("b","nested","tree","c"),29
            if url.endswith("c"*40+"?recursive=1"):return folder("c","test_abs.py","blob","d"),28
            raise d.SizeLimit("limit")
        out=d.scan_repo('FlagAttention',d.listed([meta('FlagAttention')])['FlagAttention'],fetch)
        self.assertEqual(out['ops']['abs']['test'],'tests/nested/test_abs.py')

    def test_large_tree_by_directory(self):
        top=dict(sha='a'*40,truncated=False,tree=[dict(type='tree',sha='b'*40,path='tests'),dict(type='tree',sha='c'*40,path='src')])
        def read(path,limit):
            if path.endswith('main?recursive=1'):return d.parse_reply(Reply(b' '*505000,900000),limit)
            if path.endswith('main'):return top,32
            sha=path.split('/')[-1][:40]
            leaf='test_abs.py' if sha=='b'*40 else 'ops/abs.py'
            return dict(sha=sha,tree=[dict(path=leaf,sha='d'*40,type='blob')],truncated=False),30
        logs=[]
        with patch.object(d,'request_json',read):
            result=d.scan_repo('FlagAttention',d.listed([meta('FlagAttention')])['FlagAttention'],d.traced(d.get_json,logs.append))
        self.assertEqual(result['ops']['abs']['source'],'src/ops/abs.py')
        self.assertEqual(result['ops']['abs']['test'],'tests/test_abs.py')
        self.assertEqual(len(logs),4)
        base='repos/flagos-ai/FlagAttention/git/trees/'
        for invalid in [dict(truncated=True,sha='b'*40),dict(truncated=False,sha='f'*40)]:
            with self.assertRaises(ValueError):d.split_tree(base,'main',lambda p,l:(top if p.endswith('main') else dict(invalid,tree=[]),30))
        with self.assertRaisesRegex(ValueError,'额度不足'):
            d.split_tree(base,'main',lambda p,l:(top,4))

    def test_drop_in_middle_of_body(self):
        class Broken(Reply):
            def read(self,n):
                if self.tell():raise ConnectionResetError()
                return super().read(n)
        with self.assertRaisesRegex(d.PayloadError,'65536'):d.parse_reply(Broken(b' '*100000),200000)

