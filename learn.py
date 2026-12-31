"""Batched distillation and on-policy self-play. Each update owns complete, fresh games."""
from policy import torch,nn,F
import time, math, numpy as np

def amp(device):
    return torch.autocast(device_type=device,enabled=device=='cuda',dtype=torch.bfloat16,cache_enabled=False)

def teach(net,data):
    obs,ids,eq,mask,deck,_=data
    lp,h=net.forward_policy(obs,ids,eq,mask,my_deck_ids=deck)
    return lp.float(),net._pwin_logit(net._apply_actor_h3(h)).float()

class Runner:
    """Optional static CUDA graph. Only policy inference sees observation buffers."""
    def __init__(self,fn,device,half=True):
        self.fn=fn
        self.device=device
        self.half=half
        self.graph=None
        self.enabled=device=='cuda'
    @torch.no_grad()
    def __call__(self,inputs):
        if not self.enabled:return self.fn(inputs)
        def pred():
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.half,cache_enabled=False):
                return self.fn(self.static)
        if self.graph is None:
            self.static=[a.clone() for a in inputs]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):pred()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.out=pred()
        else:
            for a,b in zip(self.static,inputs):a.copy_(b)
        self.graph.replay()
        return self.out

def results(meta,seat):
    w=meta[:,1]
    return np.where(w==255,.5,(w==seat).astype('f'))

def sample(lp):
    return (lp-torch.empty_like(lp).exponential_().log()).argmax(1)

@torch.no_grad()
def rollout(trainer,step,batch,seeds,mode,pause):
    from arena import Arena
    d=trainer.device
    rows=[]
    side=(np.arange(batch)+step)%2
    with Arena(seeds,train=True,device=d) as a:
        while a.observe():
            if len(rows)%12==0:pause()
            data=[x.to(d,non_blocking=True,copy=True) for x in a.data]
            truth=a.truth.to(d,non_blocking=True,copy=True)
            who=torch.from_numpy(a.meta[:,0].copy()).to(d,non_blocking=True)
            if mode!='self':
                t_lp,t_v=trainer.teacher(data)
                t_lp,t_v=t_lp.clone(),t_v.clone()
            if mode=='distill':
                # Teacher samples both seats; some games are deterministic.
                action=torch.where(trainer.greedy,t_lp.argmax(1),sample(t_lp))
                role=who>=0
                v=t_v
                old=t_lp
            else:
                old,v=trainer.actor(data)
                action=sample(old)
                role=who>=0
                if mode=='duel':
                    role=who==trainer.seat[step%2]
                    action=torch.where(role,action,t_lp.argmax(1))
            label=[t_lp,t_v] if mode!='self' else []
            rows.append([*data,truth,who,role,action,old.gather(1,action[:,None])[:,0],v.sigmoid(),*label])
            a.advance(action.int().cpu().numpy())
        meta=a.meta.copy()
    # GAE in the acting player's frame, allowing arbitrarily many consecutive quick actions.
    # Use every ply's public value for self play; vs the teacher skip opponent decisions.
    win=torch.tensor(meta[:,1],device=d)
    win0=torch.where(win==255,.5,(win==0).float())
    arrays=[torch.stack(x) for x in zip(*rows)]
    who,role,actions,oldlp,v=arrays[7:12]
    z=torch.where(who==0,win0,1-win0)
    if mode=='distill':
        adv=torch.zeros_like(z)
    else:
        adv=torch.empty_like(z)
        next_target=win0
        for i in reversed(range(len(rows))):
            target=torch.where(who[i]==0,next_target,1-next_target)
            adv[i]=target-v[i]
            smoothed=v[i]+0.94*adv[i]
            next_target=torch.where(role[i],torch.where(who[i]==0,smoothed,1-smoothed),next_target)
    keep=role & (arrays[3].sum(2)>1)
    payload=[*arrays[:7],actions,oldlp,adv,z,*arrays[12:]]
    flat=keep.flatten().nonzero().flatten()
    data=[x.flatten(0,1).index_select(0,flat) for x in payload]
    return data,meta[:,2].sum().item(),float(results(meta,side).mean()) if mode=='duel' else None

class Trainer:
    def __init__(self,net,belief,teacher,device,batch,mini):
        self.device,self.net,self.belief,self.mini=device,net,belief,mini
        self.actor=Runner(lambda data:net(*data),device)
        self.teacher=Runner(lambda data:teach(teacher,data),device)
        self.greedy=torch.arange(batch,device=device)%4==0
        self.seat=[(torch.arange(batch,device=device)+i)%2 for i in (0,1)]
        self.opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01,fused=device=='cuda')
        self.bopt=torch.optim.AdamW(belief.parameters(),lr=4e-4,weight_decay=.01,fused=device=='cuda')
        self.ema=[p.detach().clone() for p in net.parameters()]
    def copy_ema(self,other):
        with torch.no_grad():
            for p,x in zip(other.parameters(),self.ema):p.copy_(x)
    def update(self,data,mode,step,warm,total,pause):
        d=self.device
        distill=mode=='distill'
        size=len(data[0])
        raw=data[9]
        data[9]=(raw-raw.mean())/raw.std(unbiased=False).clamp_min(.1)
        p=min(1.,max(0.,(step-warm)/max(1,total-warm)))
        lr=(.00038*min(1.,(1+step)/10)*(.45+.55*(1-step/warm))) if distill else (.000018+.000082*(1+math.cos(p*math.pi))*.5)
        self.opt.param_groups[0]['lr']=lr
        self.bopt.param_groups[0]['lr']=.00032*(1-.85*p)
        metrics=[]
        belief_sum=0.
        belief_count=0
        mini=self.mini
        for epoch in range(2):
            for k,idx in enumerate(torch.randperm(size,device=d).split(mini)):
                if len(idx)<mini//4 and k:continue
                if k%6==0:pause()
                q=[z.index_select(0,idx) for z in data]
                a,old,adv,z=q[7:11]
                with amp(d):
                    lp,val=self.net(*q[:6])
                lp=lp.float()
                entropy=-(lp.exp()*lp).sum(1).mean()
                kl=lp.new_zeros(())
                if mode!='self':
                    ref,refval=q[11:]
                    kl=(ref.exp()*(ref-lp)).sum(1).mean()
                if distill:
                    pl=kl
                    target=.65*refval.sigmoid()+.35*z
                else:
                    dr=lp.gather(1,a[:,None]).flatten()-old
                    r=dr.exp()
                    pl=-torch.minimum(r*adv,r.clamp(.84,1.16)*adv).mean()
                    target=z
                    if mode=='self':kl=((r-1)-dr).mean().detach()
                vl=F.binary_cross_entropy_with_logits(val,target)
                loss=pl+.65*vl
                if not distill:
                    loss=loss-.004*entropy
                    if mode=='duel':loss=loss+.08*kl
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                norm=nn.utils.clip_grad_norm_(self.net.parameters(),1.)
                self.opt.step()
                if epoch==0:
                    with amp(d):
                        bl=self.belief(*q[:7]).mean()
                    self.bopt.zero_grad(set_to_none=True)
                    bl.backward()
                    nn.utils.clip_grad_norm_(self.belief.parameters(),1.)
                    self.bopt.step()
                    belief_sum=belief_sum+bl.detach()*len(idx)
                    belief_count+=len(idx)
                metrics.append(torch.stack([v.detach() for v in (loss,pl,vl,entropy,kl,norm)]))
        with torch.no_grad():
            torch._foreach_lerp_(self.ema,[p.detach() for p in self.net.parameters()],max(.035,2/(step+2)))
        m=torch.stack(metrics).mean(0).cpu().tolist()
        m.insert(5,(belief_sum/belief_count).item())
        if not all(map(math.isfinite,m)):raise FloatingPointError(str(m))
        return dict(zip(('loss','policy_loss','value_loss','entropy','kl','belief_nll','grad_norm'),m),lr=lr,samples=size)
