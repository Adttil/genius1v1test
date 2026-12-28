"""Invariance test on legal real opening observations and hidden labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from policy import torch
from arena import Arena
from network import Mirror
from belief import Belief
from learn import sample
from search import regularized
import numpy as np
torch.manual_seed(42)
net=Mirror().eval()
bel=Belief().eval()
with torch.no_grad(), Arena(np.arange(431,463),train=True) as game:
    for _ in range(6):
        game.observe()
        game.advance(sample(game.data[3].log()).numpy())
    game.observe()
    with game.branch(np.arange(32),np.arange(24351,24383),'cpu') as world:
        world.observe()
        assert all(torch.equal(a,b) for a,b in zip(game.data,world.data))
        assert (game.truth!=world.truth).any(1).all()
        lp,value=net(*game.data)
        alt,v2=net(*world.data)
        assert torch.equal(lp,alt) and torch.equal(value,v2)
        assert (game.data[3].gather(1,lp.argmax(1)[:,None])>0).all()
        assert torch.isfinite(bel(*game.data,world.truth)).all()
        assert torch.equal(regularized(lp.topk(2,1).values,torch.rand(32,2),cap=0),torch.zeros(32,dtype=torch.long))
print('PASS 32 hidden substitutions, policy, value, action legality, NLL, zero search budget')
