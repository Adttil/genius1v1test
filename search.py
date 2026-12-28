"""Common-world, policy-regularized lookahead. Does not accept true hidden labels."""
import time
import numpy as np
from policy import torch
from learn import amp

def regularized(prior,q,cap=.065,beta=8.):
    p=prior.softmax(1)
    low=torch.zeros_like(q[:,:1])
    high=low+beta
    for _ in range(12):
        mid=(low+high)*.5
        logw=(prior+mid*q).log_softmax(1)
        kl=(logw.exp()*(logw-p.log())).sum(1,keepdim=True)
        low,high=torch.where(kl>cap,low,mid),torch.where(kl>cap,mid,high)
    return (prior+low*q).argmax(1)

@torch.no_grad()
def improve(arena,ix,lp,model,belief,mode,keys,device,pause):
    # No evaluation RNG or match seed is passed to the world generator.
    k,depth,weighted={'short':(6,6,False),'long':(24,14,False),'strict':(6,6,True),'prior':(6,6,False)}[mode]
    # The prefix of a long run reuses the short run's candidate worlds.
    seeds=np.stack([np.random.default_rng([int(key),42]).integers(1,2**31,k,dtype=np.uint32) for key in keys])
    ix=np.asarray(ix,dtype=np.int32)
    chosen=lp[ix].argmax(1).cpu().numpy()
    ok=[]
    sampled=None
    if mode in ('short','long'):
        opts=arena.candidates(ix)
        root=[x[ix].to(device) for x in arena.data]
        # 331007 has left the deck automatically before the first battle.
        draws=np.stack([np.random.default_rng(int(key)).random((k,26),dtype=np.float32) for key in keys])
        uni=torch.from_numpy(draws).to(device)
        sampled=belief.sample(*root,allowed=torch.tensor(opts[:,2:],device=device),
                   retained=torch.tensor(opts[:,0],device=device),legend=int(opts[0,1]),uniforms=uni,excluded=1292).cpu().numpy()
    for j,i in enumerate(ix):
        try:
            target=None if sampled is None else sampled[j]
            count=k
            with arena.branch([i]*count,seeds[j],'cpu',target) as b:
                b.observe()
                if all(torch.equal(z[i].expand_as(s),s) for z,s in zip(arena.data,b.data)):ok.append(j)
        except ValueError:pass
    if not ok:return chosen,0,0
    ids=ix[ok]
    root_lp=lp[ids]
    pri,candidates=root_lp.topk(2,dim=1)
    seeds=seeds[ok]
    me=arena.meta[ids,0]
    changed=visited=0
    for start in range(0,len(ids),max(1,384//(2*k))):
        pause()
        sl=slice(start,start+max(1,384//(2*k)))
        n=len(ids[sl])
        try:
            targets=None if sampled is None else np.repeat(sampled[np.asarray(ok)[sl]].reshape(-1,26),2,0)
            worlds=arena.branch(np.repeat(ids[sl],k*2),np.repeat(seeds[sl].flatten(),2),device,targets)
        except ValueError:continue
        with worlds as b:
            b.observe()
            root=[x[ids[sl]].to(device) for x in arena.data]
            if any(not torch.equal(s.repeat_interleave(2*k,0),t.to(device)) for s,t in zip(root,b.data)):
                continue
            hypothetical=b.truth.to(device).reshape(n,k,2,26)[:,:,0]
            # A tempering heuristic on rule-generated candidates, not exact posterior samples.
            if weighted:
                score=belief.log_prob(*root,hypothetical)
                weights=.2/k+.8*(.28*score).softmax(1)
            else:weights=pri.new_full((n,k),1./k)
            b.advance(candidates[sl].repeat_interleave(k,0).flatten().cpu().numpy())
            for t in range(depth):
                if not b.observe():break
                inputs=[u.to(device,non_blocking=True) for u in b.data]
                with amp(device):
                    prob,value=model(*inputs)
                if t+1<depth:
                    b.advance(prob.argmax(1).int().cpu().numpy())
            who,winner=b.meta[:,:2].T
            root_side=me[sl].repeat(k*2)
            final=np.where(winner==255,.5,winner==root_side)
            if (who>=0).any():
                val=value.sigmoid().cpu().numpy()
                final=np.where(who<0,final,np.where(who==root_side,val,1-val))
            payoff=torch.tensor(final.reshape(n,k,2),device=device,dtype=torch.float32)
            q=(weights[:,:,None]*payoff).sum(1)
            diff=payoff[:,:,1]-payoff[:,:,0]
            sem=(weights.square().sum(1)*(weights*(diff-(q[:,1]-q[:,0])[:,None]).square()).sum(1)).sqrt()
            alt=(regularized(pri[sl],q)==1)&(q[:,1]-q[:,0]>.4*sem)
            chosen[np.asarray(ok)[sl]]=torch.where(alt,candidates[sl,1],candidates[sl,0]).cpu().numpy()
            changed+=int(alt.sum())
            visited+=n
    return chosen,visited,changed
