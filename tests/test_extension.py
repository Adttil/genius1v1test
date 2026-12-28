"""Offline tests for continuation, model selection and paired reporting."""
from pathlib import Path
import tempfile
import sys
import json
from types import SimpleNamespace
import shutil
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import torch
from train import write,stage
from evaluate import seeds_for
import extension
from extension import compare,plateau,monitor
from stats import summarize

def record(train=.53,score=.56):
    return dict(train_score=train,score=score)

assert not plateau([record(None)] + [record()]*3)
assert plateau([record()]*4)
assert not plateau([record()]*3+[record(.55)])
assert not plateau([record()]*3+[record(.53,.58)])
assert plateau([record()]*3+[record(.5,.51)])
assert [stage(i,960) for i in range(3000,3004)]==['duel','self','self','duel']
seeds=set()
for name in ('monitor','test','confirm','dev','ext_test','ext_confirm'):
    group=set(seeds_for(name,512))
    assert len(group)==512 and min(group)>1300000000 and max(group)<2147483647 and seeds.isdisjoint(group)
    seeds.update(group)

class FakeEval:
    def run(self,tag,n,mode,batch,pause,folder):
        assert n==512 and mode=='raw' and batch==64
        shift=1 if tag=='monitor' and folder.name.startswith('4000-') else 0
        rows=[dict(seed=int(seed),seat=seat,winner=(seat if i%4==0 or shift else 1-seat),actions=10)
              for i,seed in enumerate(seeds_for(tag,n)) for seat in (0,1)]
        return summarize(rows),rows
with tempfile.TemporaryDirectory(dir=root/'.tmp') as d:
    path=Path(d)
    extension.BASE=path
    shutil.copyfile(root/'weights/linnea-2600.pt',path/'best.pt')
    (path/'report.md').write_text('test',encoding='utf8')
    (path/'history.jsonl').write_text('{"step":3999,"win_rate":0.5}\n')
    s=dict(step=3000,monitor=[],win_rate=.6)
    model=SimpleNamespace(state_dict=lambda:{'x':1},load_state_dict=lambda d:None)
    noop=lambda *a,**kw:None
    job=SimpleNamespace(s=s,cfg=dict(monitor_interval=1000,schedule_steps=3000),
        path=path,evaluator=FakeEval(),check=noop,evalnet=model,belief=model,tr=SimpleNamespace(copy_ema=noop),save=noop,status=noop)
    monitor(job,write)
    assert len(s['monitor'])==2 and s['monitor_best_step']==2600
    s['step']=4000
    monitor(job,write)
    monitor(job,write)
    assert s['monitor_best_step']==4000 and len(s['monitor'])==3 and s['monitor'][-1]['train_score']==.55
    chosen=torch.load(path/'monitor-best.pt',weights_only=True,map_location='cpu')
    assert chosen['step']==4000
    rows=[row for tag in ('ext_test','ext_confirm') for row in job.evaluator.run(tag,512,'raw',64,noop,path)[1]]
    compare(job,chosen,rows,write)
    comparison=json.loads((path/'progress.json').read_text())
    assert comparison['change']['delta']==0 and comparison['change']['pairs']==1024
    assert comparison['previous']==2600 and comparison['selected']==4000
print('PASS continuation selection, plateau, disjoint seeds and final paired report')
