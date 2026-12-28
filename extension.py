"""Continue the completed mirror run without modifying the original experiment."""
import json,os,shutil
from pathlib import Path
from statistics import mean
import torch
from stats import contrast,summarize

BASE=Path(__file__).resolve().parent/'runs/main'

def prepare():
    target=BASE.parent/'extended'
    target.mkdir(exist_ok=False)
    state=torch.load(BASE/'latest.pt',map_location='cpu',weights_only=True)
    s,cfg=state['stats'],state['cfg']
    assert s['step']==cfg['steps']==3000 and s['games']==384000
    assert state['dev'][-1]['step']==3000 and state['ema'] and state['opt']['state'] and state['bopt']['state']
    cfg.update(steps=15000,schedule_steps=cfg['steps'],monitor_interval=1000)
    s.update(total_steps=cfg['steps'],monitor=[],eta_s=None)
    for name in ('best.pt','history.jsonl','development.json'):
        shutil.copyfile(BASE/name,target/name)
    torch.save(state,target/'latest.tmp')
    os.replace(target/'latest.tmp',target/'latest.pt')
    print('Ready',target,cfg,s['step'],state['speeds'])

def plateau(records):
    # Four full intervals, each with 64k fresh duel games and 1024 greedy
    # validation games. Ignore a single bad result or a rising exploration score.
    windows=[r for r in records if r['train_score'] is not None][-4:]
    if len(windows)<4:return False
    early,late=windows[:2],windows[2:]
    def growth(k):return mean(x[k] for x in late)-mean(x[k] for x in early)
    return (growth('train_score')<=.003 and growth('score')<=.006
            and max(x['score'] for x in late)<=max(x['score'] for x in early)+.005)

def monitor(job,write):
    cfg,s,path=job.cfg,job.s,job.path
    step=s['step']
    period=cfg['monitor_interval']
    if step%period or (s['monitor'] and s['monitor'][-1]['step']==step):return
    def measure(candidate,training,original=None):
        job.check()
        job.status('evaluating',phase=f'扩大复核 · 第 {candidate} 批',message='对 v9 直接决策，512 组换座开局，仅用于选权重和判断趋势')
        score,_=job.evaluator.run('monitor',512,'raw',64,job.check,path/'matches'/f'{candidate}-monitor')
        record=dict(step=candidate,score=score['score'],train_score=training)
        if not s['monitor'] or record['score']>max(r['score'] for r in s['monitor']):
            write(path/'monitor-best.pt',original or dict(step=candidate,actor=job.evalnet.state_dict(),belief=job.belief.state_dict()))
            s['monitor_best_step']=candidate
        s['monitor'].append(record)
        write(path/'monitor.json',json.dumps(s['monitor'],indent=2))
        print('monitor',record,flush=True)
    if not s['monitor']:
        # Raw matches use no belief model. Copy the original, matching belief
        # weights too if the baseline remains the champion.
        ref=torch.load(BASE/'best.pt',map_location='cpu',weights_only=True)
        job.evalnet.load_state_dict(ref['actor'])
        measure(ref['step'],None,ref)
    training=None
    if step>cfg['schedule_steps']:
        lines=(path/'history.jsonl').read_text(encoding='utf8').splitlines()
        values={r['step']:r['win_rate'] for r in map(json.loads,lines[-period-2:]) if step-period<r['step']<=step}
        values[step]=s['win_rate']
        scores=[v for v in values.values() if v is not None]
        if scores:training=mean(scores)
    job.tr.copy_ema(job.evalnet)
    measure(step,training)
    if plateau(s['monitor']):
        s['plateau_step']=step
        print('Plateau detected',step,flush=True)
    job.save()

def compare(job,chosen,rows,write):
    """Both policies vs the same v9 on the same untouched seeds."""
    ref=torch.load(BASE/'best.pt',map_location='cpu',weights_only=True)
    job.evalnet.load_state_dict(ref['actor'])
    old=[]
    for tag in ('test','confirm'):
        job.status('evaluating',phase=f'续训前权重对照 · {tag}',eta_s=None,message='在相同开局上测量续训收益')
        _,batch=job.evaluator.run('ext_'+tag,512,'raw',64,job.check,job.path/'matches'/f"reference-{ref['step']}-{tag}")
        old.extend(batch)
    job.evalnet.load_state_dict(chosen['actor'])
    c=contrast(rows,old)
    a,b=summarize(old),summarize(rows)
    result=dict(previous=ref['step'],selected=chosen['step'],before=a,after=b,change=c,stop=job.s.get('plateau_step'))
    write(job.path/'progress.json',json.dumps(result,indent=2))
    report=job.path/'report.md'
    note=f"""
## 续训对照

在另外两组未用于选择的开局上，两个模型各打 {a['games']} 局，均对阵 v9，直接决策。
原第 {ref['step']} 批得分 {a['score']:.2%}，复核入选的第 {chosen['step']} 批得分 {b['score']:.2%}。
配对变化为 {100*c['delta']:+.2f} 个百分点，95% 区间 [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}] 个百分点。
"""
    write(report,report.read_text(encoding='utf8')+note)
    print('paired continuation result',result,flush=True)

if __name__=='__main__':prepare()
