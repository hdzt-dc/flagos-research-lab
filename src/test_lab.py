import lab, unittest, threading, http.client, json, tempfile
from unittest.mock import patch
from pathlib import Path

class Tests(unittest.TestCase):
    def test_offline_axpy(self):
        with tempfile.TemporaryDirectory() as temp, patch('lab.HOME',Path(temp)), patch.dict(lab.os.environ,FLAGOS_LAB_OFFLINE='1'), patch('lab.subprocess.Popen') as proc, patch('shutil.which',return_value=None):
            base=Path(temp)/'axpy-cu128-v1'
            py=base/'bin/python'
            py.parent.mkdir(parents=True)
            py.touch()
            (base/'installed').write_text('src')
            proc.return_value.wait.return_value=1
            lab.lock.acquire()
            lab.run('axpy',{'uid':'test'})
            proc.assert_called_once()
            self.assertEqual(proc.call_args.args[0][:2],[str(py),'-c'])

    def test_profiles(self):
        with patch('lab.platform.system',return_value='Linux'),patch('lab.platform.machine',return_value='x86_64'),patch('lab.subprocess.check_output',return_value='0, GPU One, 8192, 621.47, 12.0, gpu1\n1, GPU Two, 4096, 520.00, 8.0, gpu2'):
            self.assertEqual([c['ready'] for c in lab.detect()],[True,False])
    def test_service(self):
        lab.cards=[]
        with tempfile.TemporaryDirectory() as temp, patch('lab.HOME',Path(temp)):
            s=lab.ThreadingHTTPServer(('127.0.0.1',0),lab.Handler)
            s.address='127.0.0.1:'+str(s.server_port)
            threading.Thread(target=s.serve_forever,daemon=True).start()
            try:
                def request(path,method='GET',headers={}):
                    c=http.client.HTTPConnection(s.address,timeout=5)
                    c.request(method,path,headers=headers)
                    r=c.getresponse()
                    data=r.read()
                    c.close()
                    return r.status,data
                self.assertIn(b'FlagOS',request('/')[1])
                self.assertEqual(json.loads(request('/state')[1])['cards'],[])
                self.assertEqual(json.loads(request('/history')[1]),[])
                self.assertEqual(len(json.loads(request('/examples')[1])[0]['rows']),6)
                self.assertEqual(request('/plan/softmax/none/standard')[0],200)
                self.assertEqual(request('/plan/invalid/none/standard')[0],400)
                self.assertEqual(request('/run/softmax/0','POST')[0],403)
                headers={'Origin':'http://'+s.address,'X-Lab':'1'}
                self.assertEqual(request('/run/softmax/0','POST',headers)[0],400)
                lab.cards=[dict(index='0',ready=True,uid='private')]
                self.assertNotIn(b'private',request('/state')[1])
                for path in ['/run/softmax/0/float32/1/invalid','/run/softmax/0/float32/98/repair','/ab/softmax/0/all/0/standard','/export/softmax/0/all/all/repair']:
                    self.assertEqual(request(path,'POST',headers)[0],400)
                with lab.lock:
                    self.assertEqual(request('/run/axpy/0','POST',headers)[0],409)
                # Only replace the GPU job. Exercise HTTP parsing, dispatch and locking.
                received=[]
                def capture(op,card,dtype,shape,mode,task):
                    received.append((task,card['request_patch']))
                    lab.finish()
                with patch('lab.run',capture), patch.dict(lab.os.environ,FLAGOS_LAB_OFFLINE='0'):
                    for task,op,cap,flag,offline in [
                        ('run','axpy','8.0','1',False), ('run','softmax','12.0','1',False),
                        ('run','axpy','12.0','yes',False), ('run','axpy','12.0','1',True),
                        ('prepare','axpy','12.0','1',True), ('prepare','axpy','8.0','1',False),
                        ('export','axpy','12.0','1',False), ('inspect','axpy','12.0','1',False),
                        ('ab','axpy','12.0','1',False), ('delay','axpy','12.0','1',False),
                    ]:
                        with self.subTest(task=task,op=op,cap=cap,flag=flag,offline=offline):
                            lab.cards[0]['cap']=cap
                            lab.os.environ['FLAGOS_LAB_OFFLINE']=str(int(offline))
                            path=f'/{task}/{op}/0/float32/1/standard'
                            self.assertEqual(request(path,'POST',{**headers,'X-AXPY-Compat':flag})[0],400)
                    self.assertEqual(received,[])
                    for task in ('prepare','run'):
                        for flag in ('1','0',None):
                            h=dict(headers)
                            if flag is not None:h['X-AXPY-Compat']=flag
                            self.assertEqual(request(f'/{task}/axpy/0/float32/1/repair','POST',h)[0],200)
                            self.assertTrue(lab.lock.acquire(timeout=5))
                            lab.lock.release()
                            self.assertEqual(received.pop(),(task,flag=='1'))
                self.assertEqual(request('/../lab.py')[0],404)
            finally:
                s.shutdown()
                s.server_close()

if __name__=='__main__': unittest.main()
