from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from network import Mirror
from policy import torch, load_teacher,load_file
from evaluate import Evaluator
from belief import Belief
from arena import Arena
from stats import contrast
device='cuda'
torch.manual_seed(40)
net=Mirror().to(device).eval()
bel=Belief().to(device).eval()
checkpoint=torch.load("runs/main/latest.pt",weights_only=True,map_location=device)
net.load_state_dict(checkpoint['actor'])
bel.load_state_dict(checkpoint['belief'])
print('Smoke test checkpoint',checkpoint['stats']['step'])
del checkpoint
for v in [9,7,6]:
    ref=load_teacher(v,device)
    gt=load_file(f'assets/golden_v{v}.safetensors',device=device)
    kw={'my_deck_ids':gt['my_deck_ids']} if v==9 else {}
    lp=ref.forward_policy(gt['actor_obs'],gt['token_ids'],gt['char_equip_ids'],gt['action_mask'],**kw)[0]
    matched=int((lp.argmax(1)==gt['log_probs'].argmax(1)).sum())
    err=(lp-gt['log_probs']).abs()[gt['action_mask']>0].max().item()
    print('GPU',v,'matched',matched,len(lp),'max legal error',err)
    assert matched==len(lp) and err<.001
    e=Evaluator(net,bel,ref,device,v)
    for mode in (['raw','prior','strict','short','long'] if v==9 else ['raw']):
        info,rows=e.run('check',8,mode,8,lambda:None)
        print(v,mode,info)
        if mode=='raw':base=rows
        else:print(contrast(rows,base))
    del e,ref
    torch.cuda.empty_cache()
