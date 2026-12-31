"""Evaluation seeds are independent of environment training seeds and of search RNG."""
from pathlib import Path
import os,json,time
from policy import torch,load_teacher
from learn import Runner,teach
from search import improve
from stats import summarize,contrast
import numpy as np
def seeds_for(tag,n):
    # Disjoint seed intervals, no replacement, inside the MINSTD modulus.
    if tag=='monitor':
        return 2100000000+np.random.default_rng(2100000000).choice(40000000,size=n,replace=False)
    start={'ext_test':1300000001,'ext_confirm':2010000000,'dev':1400000000,'test':1500000000,'confirm':1600000000,'check':1700000000}[tag]
    return start+np.random.default_rng(start).choice(90000000,size=n,replace=False)

class Evaluator:
    def __init__(self,model,belief,ref,device,version=9):
        self.model,self.belief,self.device=model,belief,device
        self.version=version
        self.actor=Runner(lambda x:model(*x),device,half=False)
        if version==9:self.opponent=Runner(lambda x:teach(ref,x),device,half=False)
        else:self.opponent=Runner(lambda x:ref.forward_policy(*x),device,half=False)
    @torch.no_grad()
    def play(self,seeds,mode,pause,batch_id):
        seat=np.tile([0,1],len(seeds))
        seeds=np.repeat(seeds,2)
        extra=hits=changes=0
        used=np.zeros(len(seeds),int)
        keys=np.random.default_rng(821672+batch_id).integers(1,2**60,(len(seeds),3),dtype=np.int64)
        from arena import Arena
        with Arena(seeds,legacy=self.version!=9,device=self.device) as a:
            while a.observe():
                if a.meta[:,2].max()%8==0:pause()
                data=[t.to(self.device,non_blocking=True) for t in a.data]
                me=a.meta[:,0]==seat
                lp,_=self.actor(data)
                if self.version==9:
                    enemy,_=self.opponent(data)
                else:
                    enemy,_=self.opponent([x.to(self.device,non_blocking=True) for x in a.old]+[data[3]])
                both=torch.where(torch.from_numpy(me).to(self.device)[:,None],lp,enemy)
                actions=both.argmax(1).int().cpu().numpy()
                if mode!='raw':
                    values=lp.topk(2,1).values
                    close=(values[:,0]-values[:,1]<.68).cpu().numpy()
                    use=me & close & (a.meta[:,3]>0) & (used<3)
                    if use.any():
                        t=time.perf_counter()
                        used[use]+=1
                        alt,accepted,changed=improve(a,np.where(use)[0],lp,self.model,self.belief,mode,
                            keys[use,used[use]-1],self.device,pause)
                        actions[use]=alt
                        extra+=time.perf_counter()-t
                        hits+=accepted
                        changes+=changed
                a.advance(actions)
            return [dict(seed=int(s),seat=int(side),winner=int(m[1]),actions=int(m[2])) for s,side,m in zip(seeds,seat,a.meta)],dict(search_seconds=extra,searched=hits,changed=changes,attempted=int(used.sum()))
    def run(self,tag,n,mode,batch,pause,folder=None,progress=None):
        assert n%batch==0
        totals=dict(search_seconds=0.,searched=0,changed=0,attempted=0,seconds=0.)
        rows=[]
        for i,seeds in enumerate(seeds_for(tag,n).reshape(-1,batch)):
            pause()
            file=folder/f'{i:04d}.json' if folder else None
            if file and file.exists():
                row=json.loads(file.read_text())
            else:
                tic=time.perf_counter()
                items,meta=self.play(seeds,mode,pause,i)
                row=dict(rows=items,seconds=time.perf_counter()-tic,**meta)
                if file:
                    folder.mkdir(parents=True,exist_ok=True)
                    tmp=file.with_suffix('.tmp')
                    tmp.write_text(json.dumps(row))
                    os.replace(tmp,file)
            for key in totals:totals[key]+=row[key]
            rows.extend(row['rows'])
            if progress:progress(i+1,n//batch,totals['seconds'])
        return dict(summarize(rows),**totals),rows

def report(path,results):
    lines=['# 莉邪镜像评测','',
    '双方使用同一 GI 7.3 牌表。基准采用发布权重的最高概率合法动作，不含线上战术覆盖或搜索。每个独立种子交换一次座位，平局计半分。区间按种子聚类，p 值为种子内翻转符号检验，未做多重比较校正。','',
    '| 样本 | 对手 | 推理 | 胜 / 平 / 负 | 得分率及 95% 区间 | 座位 0 / 1 | 搜索 / 改招 | 用时 |',
    '|---|---|---|---|---|---|---|---|']
    for r in results:
        lines.append(f"| {r['tag']} | v{r['v']} | {r['mode']} | {r['wins']} / {r['draws']} / {r['losses']} | {r['score']:.2%} [{r['lo']:.2%}, {r['hi']:.2%}] | {r['seat0']:.1%} / {r['seat1']:.1%} | {r['searched']} / {r['changed']} | {r['seconds']:.0f}s |")
    lines+=['','raw 直接决策，prior 为规则采样，strict 给规则候选按联合似然加权。short 和 long 由独立网络逐张生成对手手牌和骰子，近似重建牌库及隐藏附着。根观察有差异时回退。dev 用于选择，test 为首次固定评测，confirm 为独立复核。']
    for r in results:
        if 'contrast' in r:
            c=r['contrast']
            lines.append(f"\n{r['tag']} {r['mode']} 相对直接决策的配对变化为 {c['delta']:+.2%}，95% 区间 [{c['lo']:+.2%}, {c['hi']:+.2%}]。")
        if 'vs_short' in r:
            c=r['vs_short']
            verdict='长考改善了得分' if c['lo']>0 else ('长考降低了得分' if c['hi']<0 else '目前无法确认长考有益')
            lines.append(f"\n**长考对短考** 在同一组 {c['pairs']} 对种子上变化 {c['delta']:+.2%}，95% 区间 [{c['lo']:+.2%}, {c['hi']:+.2%}]。{verdict}。")
    lines+=['','## 独立复核','']
    for r in results:
        if r['tag']!='confirm':continue
        outcome='得分高于 50%' if r['lo']>.5 else ('得分低于 50%' if r['hi']<.5 else '得分区间含 50%，尚未分出强弱')
        lines.append(f"- {r['mode']} 对 v{r['v']} 的{outcome}。双侧 p = {r['p']:.4g}。")
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')
