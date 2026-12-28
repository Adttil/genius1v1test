# SPDX-License-Identifier: AGPL-3.0-or-later
# Local adapter for the pinned Retaim tables, 2026-12-28.
﻿from ._schema import *
import re
from pathlib import Path
import numpy as np
d=Path(__file__).parent
NUM_REROLL_PRESETS=16
PLAY_TARGETS_PER_CARD=5
MY_DECK_SLOTS=30
OPP_HAND_SLOTS=10
HL_VMIN, HL_VMAX=-1.5,1.5
VOCAB_HASH_HEX='0x78f5556c2678aa70'
def dense_to_vocab_lut():
    s=(d/'vocab.rs').read_text()
    out=np.zeros(DENSE_VOCAB_SIZE,np.int32)
    for k,i in [('CHAR',1),('ENTITY',200),('SKILL',1600)]:
        a=list(map(int,re.findall(r'\d+',s.split('static '+k+'_VOCAB_ID:')[1].split('= [',1)[1].split('];',1)[0])))
        out[i:i+len(a)]=a
    return out
def table(filename):
    data=np.fromfile(d/filename,dtype=[('id','<u2'),('vals','<f4',(64,))])
    out=np.zeros((VOCAB_SIZE,64),np.float32)
    out[data['id']]=data['vals']
    return out
def static_sem_table(): return table('static_sem.bin')
def static_sem_v9_table(): return table('static_sem_v9.bin')
def gts_bus_tables(): return np.split(table('gts_bus.bin'),2,axis=-1)
def gts_bus_v9_tables(): return np.split(table('gts_bus_v9.bin'),2,axis=-1)
def hl_bin_centers(): return np.arange(31,dtype=np.float32)*np.float32(0.1)-np.float32(1.5)
