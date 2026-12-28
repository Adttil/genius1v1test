"""Small, separate, end-to-end CPU test of report generation, branching and resume."""
import sys,tempfile,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from train import Experiment
from evaluate import Evaluator
from unittest.mock import patch

original=Evaluator.run
def few(self,tag,n,mode,batch,pause,folder=None,progress=None):
    stats,rows=original(self,'check',2,mode,2,pause,folder,progress)
    # With two seeds a lower bound above 50% should be impossible.
    assert stats['lo']<=.5
    return stats,rows

with tempfile.TemporaryDirectory(dir=root/'.tmp') as folder, patch.object(Evaluator,'run',few):
    path=Path(folder)
    shutil.copyfile(root/'weights/linnea-2600.pt',path/'best.pt')
    job=Experiment(path,dict(device='cpu',batch=4,mini=128,dev=2,steps=1),False)
    try:
        job.start()
        job.final()
        first=(path/'evaluation.json').read_bytes()
        r=json.loads(first)
        assert {9,7,6}=={g['v'] for g in r}
        assert any('vs_short' in g for g in r)
        with patch.object(Evaluator,'play',side_effect=AssertionError('replayed a saved evaluation')):
            job.final()
        assert (path/'evaluation.json').read_bytes()==first
    finally:job.lock.close()
print('PASS complete tournament, short vs long report, v7/v6 fallback, cached resume')
