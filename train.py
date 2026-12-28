"""Run locally. Ctrl-C or pause.request saves an update boundary for --resume."""
from policy import ROOT,torch,load_teacher
from network import Mirror
from belief import Belief
from learn import Trainer,rollout
from evaluate import Evaluator,report,contrast
import argparse,os,time,msvcrt,sys,json,traceback,copy,contextlib
from pathlib import Path
import numpy as np

def write(path,content):
    temp=path.with_suffix('.new')
    if isinstance(content,str):temp.write_text(content,encoding='utf-8')
    else:torch.save(content,temp)
    for attempt in range(15):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            if attempt==14:raise
            time.sleep(.05)

def stage(step,warm):
    if step<warm:return 'distill'
    return 'duel' if (step-warm)%4 in (0,3) else 'self'

class Pause(Exception):pass
class Experiment:
    def __init__(self,path,cfg,resume):
        self.path,self.cfg,self.resume=path,cfg,resume
        path.mkdir(exist_ok=True,parents=True)
        self.lock=(path/'train.lock').open('a+b')
        self.lock.seek(0)
        msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
        self.latest=path/'latest.pt'
        if not resume and self.latest.exists():raise RuntimeError('use --resume to preserve prior training')
        self.t0=time.monotonic()
        self.elapsed=0
        self.startstep=0
        self.s=dict(step=0,total_steps=cfg['steps'],env_steps=0,games=0,best=-1.,best_step=0)
        self.speeds={}
        self.dev_scores=[]
        self.device=cfg['device']
        if resume and self.latest.exists():
            self.saved=torch.load(self.latest,weights_only=True,map_location='cpu')
            self.s=self.saved['stats']
            self.cfg=self.saved['cfg']
            self.device=self.cfg['device']
            self.elapsed=self.s['elapsed_s']
            self.speeds=self.saved['speeds']
            self.startstep=self.s['step']
            self.dev_scores=self.saved['dev']
        else:self.saved=None
    def status(self,state='running',history=False,**kw):
        self.s.update(kw,state=state,pid=os.getpid(),updated_at=time.time(),
                      elapsed_s=self.elapsed+time.monotonic()-self.t0)
        if self.device=='cuda' and torch.cuda.is_initialized():
            self.s['gpu_mb']=round(torch.cuda.max_memory_reserved()/1048576,1)
        line=json.dumps(self.s,ensure_ascii=False,allow_nan=False)
        write(self.path/'status.json',line)
        if history:
            with (self.path/'history.jsonl').open('a',encoding='utf8') as f:f.write(line+'\n')
            print(line,flush=True)
    def check(self):
        if (self.path/'pause.request').exists():raise Pause()
    def start(self):
        self.status('starting',phase='初始化',message='检查 GPU、权重与局面编码')
        cfg=self.cfg
        if self.device=='cuda' and self.path.name in ('main','extended') and (ROOT/'.enable-review').is_file():
            from run import spawn
            spawn('watch.py',[],'watch.log')
        torch.manual_seed(129773)
        if self.device=='cuda':
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('CUDA with bfloat16 required')
            print('GPU',torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
        self.ref=load_teacher(9,self.device)
        self.model=Mirror().to(self.device)
        self.belief=Belief().to(self.device)
        self.tr=Trainer(self.model,self.belief,self.ref,self.device,cfg['batch'],cfg['mini'])
        self.evalnet=copy.deepcopy(self.model).eval()
        self.evaluator=Evaluator(self.evalnet,self.belief,self.ref,self.device)
        print('parameter counts',*[sum(p.numel() for p in m.parameters()) for m in (self.model,self.belief)],flush=True)
        if self.saved:
            state=self.saved
            for obj,key in [(self.model,'actor'),(self.belief,'belief'),(self.tr.opt,'opt'),(self.tr.bopt,'bopt')]:
                obj.load_state_dict(state[key])
            self.tr.ema=[x.to(self.device) for x in state['ema']]
            self.saved=None
            del state
            print('resume',self.s['step'],flush=True)
            # A crash may leave metrics ahead of the last complete optimizer snapshot.
            hist=self.path/'history.jsonl'
            if hist.exists():
                rows=[]
                for line in hist.read_text(encoding='utf8').splitlines():
                    try:row=json.loads(line)
                    except ValueError:continue
                    if row.get('step',0)<=self.startstep:rows.append(line+'\n')
                write(hist,''.join(rows))
        else:self.save()
    def save(self):
        write(self.latest,dict(cfg=self.cfg,actor=self.model.state_dict(),belief=self.belief.state_dict(),
             opt=self.tr.opt.state_dict(),bopt=self.tr.bopt.state_dict(),ema=self.tr.ema,
             stats=self.s,dev=self.dev_scores,speeds=self.speeds))
    def estimate(self):
        s=self.s
        times=self.speeds
        fallback=sum(times.values())/max(1,len(times))
        remain=sum(times.get(stage(i,self.cfg['warm']),fallback) for i in range(s['step'],s['total_steps']))
        return round(remain,1)
    def validate(self):
        step=self.s['step']
        self.status('evaluating',phase='开发集 · 对 v9',message='换座配对，开发集只用于选权重')
        self.tr.copy_ema(self.evalnet)
        n=self.cfg['dev']
        score,_=self.evaluator.run('dev',n,'raw',min(64,n),self.check)
        self.dev_scores.append(dict(step=step,**score))
        write(self.path/'development.json',json.dumps(self.dev_scores,indent=2))
        self.s['eval_wr']=score['score']
        if score['score']>=self.s['best']:
            self.s.update(best=score['score'],best_step=step)
            write(self.path/'best.pt',dict(step=step,actor=self.evalnet.state_dict(),belief=self.belief.state_dict()))
        print('development',step,score,flush=True)
    def run(self):
        self.start()
        cfg=self.cfg
        warm,total,batch=cfg['warm'],cfg['steps'],cfg['batch']
        # A pause during validation leaves weights intact. Re-run that validation.
        if (0 < self.startstep < total and (self.startstep%cfg['validate']==0 or self.startstep==warm)
            and (not self.dev_scores or self.dev_scores[-1]['step']!=self.startstep)):
            self.validate()
            self.save()
        if 'monitor_interval' in cfg:
            from extension import monitor
            monitor(self,write)
        for step in range(self.startstep,total):
            if self.s.get('plateau_step'):break
            self.check()
            mode=stage(step,warm)
            label=dict(distill='独立网络 · v9 蒸馏',self='自主策略 · 自博弈',duel='自主策略 · 对 v9')[mode]
            self.status(phase=label,message=f'每批 {batch} 局，预计剩余仅含训练，另计开发集和正式评测')
            tick=time.perf_counter()
            # The whole stochastic stream is keyed by update, so a restarted update
            # does not need a serialized game batch or device-specific RNG snapshots.
            torch.manual_seed(6202109+step)
            idx=np.arange(batch,dtype=np.int64)+step*batch
            seeds=1+(idx*104729+8304191)%1300000000
            data,actions,wr=rollout(self.tr,step,batch,seeds,mode,self.check)
            self.check()
            # Updates are atomic at the episode-batch boundary. Never save partially
            # applied PPO passes. Pause while optimizing completes this update first.
            metrics=self.tr.update(data,mode,step,warm,cfg.get('schedule_steps',total),lambda:None)
            del data
            dur=time.perf_counter()-tick
            t=self.speeds.get(mode,dict(distill=4.25,self=4.13,duel=3.1)[mode])
            self.speeds[mode]=t+.18*(min(dur,1.8*t)-t)
            self.s.update(step=step+1,games=(step+1)*batch,env_steps=self.s['env_steps']+actions,
                          win_rate=wr,sps=round(actions/dur,1),iteration_s=round(dur,3),**metrics)
            self.s['eta_s']=self.estimate()
            if (step+1)%cfg['validate']==0 or step+1 in (warm,total):
                self.save()
                self.validate()
                self.save()
            elif (step+1)%10==0 or step<3:self.save()
            self.status(history=True,phase=label,message=f'每批 {batch} 局，预计剩余仅含训练，另计开发集和正式评测')
            if 'monitor_interval' in cfg:monitor(self,write)
        if not self.dev_scores or self.dev_scores[-1]['step']!=self.s['step']:
            self.validate()
            self.save()
        if cfg['final']:
            self.in_final=True
            self.final()
        self.status('finished',phase='完成',eta_s=0,message='连续复核未见明显增长，已提前结束并完成评测' if self.s.get('plateau_step') else '训练与评测已完成，详细结果见下方报告')
    def final(self):
        extended='monitor_interval' in self.cfg
        best=torch.load(self.path/('monitor-best.pt' if extended else 'best.pt'),weights_only=True,map_location=self.device)
        self.evalnet.load_state_dict(best['actor'])
        self.belief.load_state_dict(best['belief'])
        results=[]
        def match(e,tag,n,mode,baseline=None,short=None):
            def progress(i,t,sec):
                self.status('evaluating',phase=f'评测 · v{e.version} · {mode} · {tag}',
                    eta_s=round((t-i)*sec/i),message=f'本组完成 {i}/{t} 批，预计剩余仅含本组。权重来自第 {best["step"]} 批。')
            self.status('evaluating',phase=f'对战 v{e.version} · {tag} · {mode}',message='每个种子交换双方座位',eta_s=None)
            folder=self.path/'matches'/f'{best["step"]}-{tag}-v{e.version}-{mode}'
            seed_tag='ext_'+tag if extended and tag in ('test','confirm') else tag
            stats,rows=e.run(seed_tag,n,mode,min(n,64),self.check,folder,progress)
            entry=dict(tag=tag,v=e.version,mode=mode,**stats)
            if baseline:entry['contrast']=contrast(rows,baseline)
            if short:entry['vs_short']=contrast(rows,short)
            results.append(entry)
            write(self.path/'evaluation.json',json.dumps(results,indent=2))
            report(self.path/'report.md',results)
            print('match',entry,flush=True)
            return entry,rows
        raw,initial_rows=match(self.evaluator,'test',512,'raw')
        base,dev=match(self.evaluator,'dev',128,'raw')
        configs=[base]+[match(self.evaluator,'dev',128,m,dev)[0] for m in ('prior','strict','short','long')]
        bestmode=max(configs[1:],key=lambda x:(x['score'],-x['seconds']))['mode']
        # Evaluate the locked search and the direct policy on the same fresh seeds.
        direct,baseline=match(self.evaluator,'confirm',512,'raw')
        short,short_rows=match(self.evaluator,'confirm',512,'short',baseline)
        long,_=match(self.evaluator,'confirm',512,'long',baseline,short_rows)
        if bestmode in ('short','long'):
            tuned=short if bestmode=='short' else long
        else:
            tuned,_=match(self.evaluator,'confirm',512,bestmode,baseline)
        if max(direct['lo'],tuned['lo'])<=.50:
            choice=bestmode if max(c['score'] for c in configs[1:])>base['score'] else 'raw'
            for v in (7,6):
                ref=load_teacher(v,self.device)
                e=Evaluator(self.evalnet,self.belief,ref,self.device,v)
                entry,_=match(e,'confirm',256,choice)
                del e,ref
                if entry['lo']>.5:break
        if extended:
            from extension import compare
            compare(self,best,initial_rows+baseline,write)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    args=ap.parse_args()
    cfg=dict(device='cpu' if args.cpu else 'cuda',steps=3000,warm=960,batch=128,mini=512,validate=200,dev=128,final=True)
    if args.pilot:cfg.update(steps=7,warm=3,dev=4,validate=7,final=False)
    if args.cpu:
        if not args.pilot:raise ValueError('CPU is only intended for the pilot')
        cfg.update(batch=4,mini=128)
    folder='cpu' if args.cpu else ('pilot' if args.pilot else 'main')
    from run import run
    job=Experiment(run if folder=='main' else ROOT/'runs'/folder,cfg,args.resume)
    try:
        job.run()
    except (Pause,KeyboardInterrupt):
        job.status('pausing',message='正在保留最近完整一批')
        # If in the middle of collecting the next batch, save the unchanged optimizer.
        # During final evaluation the saved trainable weights must not be overwritten.
        if isinstance(sys.exc_info()[1],Pause) and hasattr(job,'tr') and not getattr(job,'in_final',False):
            job.save()
        job.status('paused',phase='已暂停',message='已保留完整批次，可从控制台继续')
    except BaseException as ex:
        traceback.print_exc()
        job.status('failed',phase='异常退出',message=str(ex)[:500])
        raise
    finally:job.lock.close()
if __name__=='__main__':main()
