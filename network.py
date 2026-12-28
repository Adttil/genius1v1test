"""Independent policy/value network. No teacher activations or hidden labels enter this model."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.pre=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d),nn.GELU(approximate="tanh"),nn.Linear(3*d,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.pre(x)).view(b,t,3,d//48,48).permute(2,0,3,1,4).unbind(0)
        att=F.scaled_dot_product_attention(q,k,v)
        x=x+self.proj(att.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Mirror(nn.Module):
    def __init__(self,d=192,depth=5):
        super().__init__()
        self.id=nn.Embedding(5400,64,padding_idx=0)
        self.entity=nn.Linear(24+64,d)
        self.eq=nn.Linear(4*64,d)
        self.pos=nn.Parameter(torch.randn(1,96,d)*.08)
        self.extra=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU())
        self.public=nn.Sequential(nn.Linear(144+122+30+64*2,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        # Explicit recent history retains chronological slots. Secondary statuses
        # and other non-hand entities are pooled separately with position tags.
        self.blocks=nn.Sequential(*[Block(d) for _ in range(depth)],nn.LayerNorm(d))
        self.context=nn.Sequential(nn.Linear(d*2,d),nn.SiLU())
        self.win=nn.Linear(d,1)
        self.sw=nn.Linear(d,1)
        self.skill=nn.Linear(d,1)
        self.card=nn.Linear(d,6)
        self.tgt_q=nn.Linear(d,48)
        self.tgt_k=nn.Linear(d,48)
        self.select=nn.Linear(d,1)
        self.reroll_end=nn.Linear(d,17)
        self.keep=nn.Linear(d,1)
        self.combo=nn.Linear(d,32)
        self.register_buffer('bits',((torch.arange(32)[None,:]>>torch.arange(5)[:,None])&1).float())
    def forward(self,obs,ids,eq,mask,deck,played):
        b=obs.size(0)
        feat=obs[:,144:].reshape(b,96,24)
        emb=self.id(torch.cat([ids,eq,deck],1))
        token=self.entity(torch.cat([feat,emb[:,:96]],-1))
        dt=token.dtype
        token=token+self.pos.to(dt)
        chars=token[:,:6]+self.eq(emb[:,96:120].reshape(b,6,-1))
        alive=feat[:,:,:1].to(dt)
        deck_e=emb[:,120:]
        seen=(deck_e*played.unsqueeze(-1)).sum(1)*.2
        glob=self.public(torch.cat([obs[:,:144],mask,played,deck_e.mean(1),seen],1))
        # 1 context + 21 central entities + 5 select + 7 summaries + 14 history = 48.
        cuts=(21,29,37,45,49,65,77,81)
        z=self.extra(token[:,21:81])*alive[:,21:81]
        short=torch.stack([z[:,a-21:c-21].sum(1)*.5 for a,c in zip(cuts,cuts[1:])],dim=1)
        t=torch.cat([glob[:,None,:],chars,token[:,6:21],token[:,32:37],short,token[:,81:95]],1)
        y=self.blocks(t)
        ctx=self.context(torch.cat([y[:,0],y[:,1:22].mean(1)],1))
        hand=y[:,7:17]
        skill=self.skill(y[:,17:22]).squeeze(-1)
        card=self.card(hand)
        # Hand slots share parameters. In this mirror most target slots refer to own characters.
        hk=self.tgt_k(y[:,1:4])
        target=torch.bmm(self.tgt_q(hand),hk.transpose(1,2))*(48**-.5)
        play=torch.cat([card[:,:,:1],card[:,:,1:4]+target,card[:,:,4:5]],2)
        meta=self.reroll_end(ctx)
        mull=self.keep(hand[:,:5]).squeeze(-1)@self.bits.to(dt)+self.combo(ctx)
        logits=torch.cat([self.sw(y[:,1:4]).squeeze(-1),skill[:,:4],play.flatten(1),
                          card[:,:,5],meta[:,:1],mull,meta[:,1:],self.select(y[:,22:27]).squeeze(-1),skill[:,4:]],1)
        return F.log_softmax(logits.float().masked_fill(mask==0,-1e9),1),self.win(ctx).float().flatten()
