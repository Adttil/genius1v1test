"""Verified upstream networks used for teaching and evaluation."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
(ROOT/'.tmp').mkdir(exist_ok=True)
for key in ('TEMP','TMP','TMPDIR'):os.environ[key]=str(ROOT/'.tmp')
os.environ['CUDA_CACHE_PATH']=str(ROOT/'.tmp'/'cuda')
os.environ['TORCH_HOME']=str(ROOT/'.tmp'/'torch')
import hashlib,json
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from safetensors import safe_open
from model9.model_v9 import RetaimNetV9,RetaimNetV9Config
from model7.model_v7 import RetaimNetV7,RetaimNetV7Config
from model7.model import RetaimNet,RetaimNetConfig
torch.set_num_threads(5)
torch.set_num_interop_threads(1)

def load_teacher(version,device):
    root=ROOT/'assets'
    fn=root/f'v{version}.safetensors'
    golden=root/f'golden_v{version}.safetensors'
    hashes=json.loads((root/'versions.json').read_text('utf-8-sig'))
    for file in [fn,golden]:
        with file.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=hashes[file.name]['sha256']:
                raise ValueError(f'Unexpected SHA-256 for {file.name}')
    with safe_open(fn,framework='pt') as f:meta=f.metadata()
    cls,cfg={9:(RetaimNetV9,RetaimNetV9Config),7:(RetaimNetV7,RetaimNetV7Config),6:(RetaimNet,RetaimNetConfig)}[version]
    opts={k:json.loads(meta[k]) for k in cfg.__dataclass_fields__ if k in meta}
    opts['attn_backend']='sdpa'
    if version==9:opts['use_critic_opp_hand']=False
    model=cls(cfg(**opts)).eval().requires_grad_(False)
    if version==9:model._id_emb_baked=meta['id_emb_baked']=='true'
    mismatch=model.load_state_dict(load_file(fn),strict=False)
    with torch.no_grad():
        gt=load_file(golden)
        kw={'my_deck_ids':gt['my_deck_ids']} if version==9 else {}
        lp=model.forward_policy(gt['actor_obs'],gt['token_ids'],gt['char_equip_ids'],gt['action_mask'],**kw)[0]
        err=(lp-gt['log_probs']).abs()[gt['action_mask']>0].max().item()
        matched=(lp.argmax(1)==gt['log_probs'].argmax(1)).sum().item()
        print(f'v{version} golden {matched}/{len(lp)}, max legal logp error {err:.2g}, served parameters {sum(x.numel() for x in load_file(fn).values()):,}',flush=True)
        if matched!=len(lp) or err>1e-4:raise ValueError(mismatch)
    return model.to(device)
