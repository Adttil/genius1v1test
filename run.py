"""Local launcher. Starts the dashboard, reviewer and resumable main experiment."""
from pathlib import Path
import os,sys,subprocess,socket,time,json
root=Path(__file__).resolve().parent
os.chdir(root)
run=root/('runs/extended' if (root/'runs/extended/latest.pt').is_file() else 'runs/main')
python=root/'.venv/Scripts/python.exe'
env=dict(os.environ,TEMP=str(root/'.tmp'),TMP=str(root/'.tmp'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
def spawn(script,args,filename):
    run.mkdir(exist_ok=True,parents=True)
    (root/'.tmp').mkdir(exist_ok=True)
    with (run/filename).open('ab') as log:
        return subprocess.Popen([str(python),'-u',script,*args],cwd=root,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
def console():
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8765))!=0:
            p=spawn('control.py',[],'control.log')
            print('Console PID',p.pid)
            time.sleep(.6)
            if p.poll() is not None:raise RuntimeError('see control.log')
    print('http://127.0.0.1:8765/')
if __name__=='__main__':
    console()
    if '--console' not in sys.argv:
        if (run/'pause.request').exists():sys.exit('Paused. Click Continue in the dashboard.')
        if (run/'status.json').exists() and json.loads((run/'status.json').read_text(encoding='utf8'))['state']=='finished':
            sys.exit('Completed.')
        p=spawn('train.py',['--resume'],'train.log')
        print('Training PID',p.pid)
