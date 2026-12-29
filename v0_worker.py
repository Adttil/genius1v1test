"""Independent Windows continuation of the original 15k Mirror run."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'handoff'/'v0-15000.pt'
BASE_SHA = '7b5e7fd4f352aea48cd01dcd17b40439efd96430fcb14d6f446e98b85d53e0f2'
START = 15000


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def serve(path, port):
    import control
    if not (path/'latest.pt').is_file() or not (path/'status.json').is_file():
        raise SystemExit('Run prepare first.')
    control.RUN = path
    control.PAUSE = path/'pause.request'
    control.WORKER = ['v0_worker.py', 'train', '--station', path.name]
    # Avoid mislabelling a non-default device as NVML device 0.
    if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '0':
        control.gpu_model = lambda: 'CUDA · ' + os.environ['CUDA_VISIBLE_DEVICES']
        control.gpu_utilization = lambda: None
    with control.ThreadingHTTPServer(('127.0.0.1', port), control.Handler) as server:
        print(f'http://127.0.0.1:{port}/  {path}',flush=True)
        server.serve_forever()


def original():
    import torch
    if digest(BASE)!=BASE_SHA:
        raise ValueError('Unexpected base weights. Check the handoff archive.')
    x=torch.load(BASE, map_location='cpu', weights_only=True)
    if (x['stats']['step']!=START or x['cfg']['schedule_steps']!=3000
        or not x['opt']['state'] or not x['bopt']['state'] or len(x['ema'])!=100):
        raise ValueError('Expected the original full training checkpoint')
    return x


def prepare(path, stop, extend=False):
    from train import Experiment,write
    exists=(path/'latest.pt').is_file()
    if exists and not extend:
        if not (path/'status.json').exists():
            raise ValueError('Missing status.json, recover the existing run before preparing')
        print('Kept existing run',path,'Use extend to increase its limit.')
        return
    if not exists and path.parent==ROOT/'runs'/'v0' and (ROOT/'exchange'/'v0'/path.name).exists():
        raise ValueError('Use a new station name to preserve earlier exports')
    if not exists and stop<=START:raise ValueError('Choose an absolute limit above 15000')
    if not exists and (extend or (path.exists() and any(path.iterdir()))):
        raise ValueError('Refusing to replace an incomplete or missing run.')
    lock=Experiment(path,dict(steps=stop,device='cuda'),exists)
    try:
        if extend:
            state=lock.saved
            if state['cfg'].get('station')!=path.name or state['cfg'].get('parent_sha')!=BASE_SHA:
                raise ValueError('Foreign run')
            if read(path/'status.json')['state'] not in ('finished','paused'):
                raise ValueError('Pause before extending')
        else:
            state=original()
            state['cfg'].pop('monitor_interval')
            state['cfg'].update(station=path.name,parent_sha=BASE_SHA,validate=100,
                                final=False)
            s=state['stats']
            state['stats']=dict(step=START,env_steps=s['env_steps'],games=s['games'],
                base_env_steps=s['env_steps'],best=-1.,best_step=0,elapsed_s=0.,
                v0_worker=True,experiment_start=START,station=path.name)
            state['dev']=[]
        if stop<=state['cfg']['steps']:
            raise ValueError('The new total must be larger than the previous limit')
        state['cfg']['steps']=stop
        state['stats'].update(state='paused',phase='已暂停',message='续训准备完毕，点击继续',
            total_steps=stop,pid=0,updated_at=time.time(),eta_s=None)
        write(path/'latest.pt',state)
        write(path/'status.json',json.dumps(state['stats'],ensure_ascii=False))
        (path/'pause.request').touch()
        print('Ready',path,state['stats']['step'],'to',stop)
    finally:
        lock.lock.close()


def training(path,smoke=False):
    from train import Experiment,Pause,torch,write
    from learn import Runner
    class Worker(Experiment):
        def start(self):
            if self.saved is None or self.cfg.get('station')!=path.name or self.cfg.get('parent_sha')!=BASE_SHA:
                raise ValueError('Missing or incorrect worker checkpoint')
            base=original()
            super().start()
            frozen=copy.deepcopy(self.evalnet).requires_grad_(False)
            frozen.load_state_dict(base['actor'])
            with torch.no_grad():
                for p,w in zip(frozen.parameters(),base['ema'],strict=True):
                    p.copy_(w)
            self.against=copy.copy(self.evaluator)
            self.against.opponent=Runner(lambda x:frozen(*x),self.device,half=False)
            self.publish_scores()
            # The original runner may save the checkpoint before the history line
            # if the user pauses during a scheduled evaluation.
            if not smoke and self.startstep>START:
                hist=self.path/'history.jsonl'
                if hist.is_file():
                    with hist.open('rb') as f:
                        f.seek(max(0, hist.stat().st_size-16384))
                        lines=f.read().splitlines()
                else:lines=[]
                if not lines or json.loads(lines[-1])['step']<self.startstep:
                    self.status(history=True,phase='恢复最近完整批次')
            if self.dev_scores and self.dev_scores[-1]['step']==self.startstep:
                self.export()
        def publish_scores(self):
            write(path/'v9.json',json.dumps(self.dev_scores))
        def export(self):
            step=self.s['step']
            if step%1000 and step!=self.cfg['steps']:return
            self.tr.copy_ema(self.evalnet)
            folder=ROOT/'exchange'/'v0'/path.name if not smoke else path/'exchange'
            folder.mkdir(exist_ok=True,parents=True)
            name=folder/f'ema-{step:07d}.pt'
            # A registry record marks a completed export. A retry after a crash
            # may need to publish the manifest for an already written file.
            manifest=name.with_suffix('.json')
            if manifest.exists():
                if not name.exists() or read(manifest)['sha256']!=digest(name):
                    raise ValueError(f'Changed published snapshot: {name}')
                return
            write(name,dict(step=step,actor=self.evalnet.state_dict(),belief=self.belief.state_dict()))
            record=dict(station=path.name,step=step,policy='Mirror-v0 EMA',parent_sha=BASE_SHA,
                deck_sha=digest(ROOT/'assets/linnea.toml'),sha256=digest(name),benchmark=self.dev_scores[-1])
            write(name.with_suffix('.json'),json.dumps(record,ensure_ascii=False,indent=2))
        def validate(self):
            step=self.s['step']
            if self.dev_scores and self.dev_scores[-1]['step']==step:return
            n=self.cfg['dev']
            start=time.monotonic()
            results=[]
            for label,ev in [('v9',self.evaluator),('原版莉镜 v0',self.against)]:
                self.status('evaluating',phase='开发集 · '+label,message=f'第 {step} 批 · 固定换座直接决策')
                self.tr.copy_ema(self.evalnet)
                score,_=ev.run('dev',n,'raw',min(n,64),self.check)
                results.append(score)
            a,b=results
            self.dev_scores.append(dict(step=step,**a,v0=b))
            self.s.update(eval_wr=a['score'],eval_step=step,eval_v0=b['score'],eval_seconds=time.monotonic()-start)
            self.save()
            self.publish_scores()
            self.export()
            print('evaluation',step,a['score'],b['score'],flush=True)
        def estimate(self):
            n=self.cfg['steps']-self.s['step']
            if n<=0:return 0
            stages=(self.cfg['steps']+99)//100-self.s['step']//100
            return round(super().estimate()+stages*self.s.get('eval_seconds',12),1)
        def status(self,state='running',history=False,**kw):
            if state=='running':
                kw['message']='原版配方 · 预计剩余含两组换座评测 · 每 1,000 批和末批导出 EMA'
            if state=='finished':
                kw['message']='已完成双对手换座评测并导出权重，可使用 extend 延长训练。'
            super().status(state,history,**kw)

    if not (path/'latest.pt').is_file():raise FileNotFoundError('Run prepare first')
    job=Worker(path,dict(steps=START,device='cuda'),True)
    try:
        if smoke:
            job.cfg.update(batch=8,mini=256,steps=START+2,dev=4)
            job.s['total_steps']=START+2
        job.run()
    except Pause:
        if hasattr(job,'tr'):job.save()
        job.status('paused',phase='已暂停',message='已保留完整批次，可从控制台继续')
    except BaseException as exc:
        traceback.print_exc()
        job.status('failed',phase='训练中断',message=str(exc)[:350])
        raise
    finally:
        job.lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','serve','train','extend','smoke'))
    p.add_argument('--station',default='gpu-b')
    p.add_argument('--until',type=int,help='Absolute batch limit, default 30000 for a new run')
    p.add_argument('--port',type=int,default=8770)
    p.add_argument('--resume',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    name=a.station
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,39}',name) or os.path.isreserved(name):
        p.error('Choose a station name using lower-case letters, digits and hyphens')
    path=ROOT/'runs'/'v0'/name
    if a.action=='serve':
        serve(path,a.port)
    elif a.action in ('prepare','extend'):
        if a.action=='extend' and not a.until:p.error('extend requires --until')
        prepare(path,a.until if a.until is not None else 30000,a.action=='extend')
    elif a.action=='smoke':
        from tempfile import TemporaryDirectory
        import torch
        (ROOT/'.tmp').mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT/'.tmp',prefix='v0-test-') as d:
            test=Path(d)/'smoke'
            prepare(test,START+2)
            (test/'pause.request').unlink()
            training(test,True)
            x=torch.load(test/'latest.pt',map_location='cpu',weights_only=True)
            orig=original()
            assert x['stats']['step']==15002 and x['dev'][-1]['v0']['games']==8
            for k in ['opt','bopt']:
                assert x[k]['state'][0]['step']>orig[k]['state'][0]['step']
            assert (test/'exchange'/'ema-0015002.json').exists()
            print('OK: isolated duel + self-play, both optimizers, paired evaluation, EMA export')
    else:
        if not a.resume:p.error('Resume with the dashboard or specify --resume')
        if (path/'pause.request').exists():p.error('Paused. Use the dashboard to continue.')
        training(path)


if __name__=='__main__':
    main()
