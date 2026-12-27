import unittest,tempfile
from pathlib import Path
import discovery as d

class Recovery(unittest.TestCase):
    def test_resume(self):
        a,b='a'*40,'b'*40
        calls=[]
        def fetch(path,limit):
            calls.append(path)
            if path=='main':
                return dict(tree=[dict(type='tree',path=k[0],sha=k) for k in (a,b)],sha='d'*40,truncated=False),20
            return dict(tree=[dict(type='blob',path='file',sha='c'*40)],sha=path[:40],truncated=False),4
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):d.split_tree('','main',fetch,Path(tmp))
            obj=d.split_tree('','main',fetch,Path(tmp))
            self.assertEqual([r['path'] for r in obj['tree']],['a/file','b/file'])
            self.assertEqual(calls.count(a+'?recursive=1'),1)

    def test_pages(self):
        names=['FlagGems','docs']
        def read(url):
            row=dict(type='Public archive',owner=d.ORG,name=names[int(url[-1])-1],isFork=False,lastUpdated=dict(timestamp='2026-01-01T00:00:00Z'))
            return dict(orgReposPageRoute=dict(pageCount=2,repositoryCount=2,repositories=[row]))
        old={k:dict(branch='main') for k in names}
        self.assertTrue(d.web_inventory(old,read)['docs']['archived'])
        names[1]=names[0]
        with self.assertRaises(d.PayloadError):d.web_inventory(old,read)

    def test_upgrade(self):
        import lab
        with tempfile.TemporaryDirectory() as tmp:
            idx=d.Discovery(Path(tmp),{}, {})
            lab.restore_catalog(idx)
            key='FlagGems-Experimental'
            expected=idx.data['trees'].pop(key)
            idx.data['errors'][key]='分目录额度不足'
            idx.data['updated']+=1
            idx.data['repos'][key]['pushed']='changed'
            lab.restore_catalog(idx)
            self.assertNotIn(key,idx.data['trees'])
            idx.data['repos'][key]['pushed']=expected['pushed']
            lab.restore_catalog(idx)
            self.assertTrue(idx.data['trees'][key]['bundled'])
            self.assertNotIn(key,idx.data['errors'])
            self.assertEqual(expected['ref'],idx.data['trees'][key]['ref'])
