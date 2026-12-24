"""Build a single movable Windows launcher with UTF-8 sources in a JSON trailer."""
from pathlib import Path
import json,sys

FILES=('lab.py','environments.py','catalog.json','compat.py','report_table.py','index.html','axpy.py','softmax.py','previous.json','axpy_sample.json','LICENSE')
LOADER="""import json,sys,tempfile,subprocess;from pathlib import Path;tmp=tempfile.TemporaryDirectory(prefix='flagos-ui-');p=Path(tmp.name);files=json.loads(Path(sys.argv[1]).read_text(encoding='utf8').split('\\n__LAB_FILES__\\n',1)[1]);[(p/k).write_text(v,encoding='utf8') for k,v in files.items() if Path(k).name==k];sys.exit(subprocess.call([sys.executable,'-B','-X','utf8',str(p/'lab.py'),*sys.argv[2:]],cwd=p))"""
def build(dest):
    src=Path(__file__).resolve().parent
    data={f:(src/f).read_text(encoding='utf8') for f in FILES}
    head=['@echo off','setlocal DisableDelayedExpansion','cd /d "%~dp0"',
          'echo FlagOS Research Lab - opening local dashboard in Ubuntu WSL...',
          'wsl.exe -d Ubuntu -- python3 -I -c "'+LOADER+'" "./%~nx0"',
          'if not errorlevel 1 goto end',
          'echo Ubuntu unavailable. Opening Windows diagnostics if Python is available.',
          'python -I -c "'+LOADER+'" "./%~nx0"',
          'if errorlevel 1 echo Check WSL2 Ubuntu and Python 3.10+ or unzip the source package.',
          ':end',
          'pause','exit /b','__LAB_FILES__']
    dest.write_bytes(('\r\n'.join(head)+'\r\n'+json.dumps(data,ensure_ascii=True,indent=1)).encode())
if __name__=='__main__':build(Path(sys.argv[1]))
