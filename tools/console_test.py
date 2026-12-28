"""Check the console offline using a local read-only copy of its dashboard inputs."""
from render import *
import urllib.request
body=(root/'console.html').read_text('utf-8-sig')
raw=urllib.request.urlopen('http://127.0.0.1:8765/api/status?range=all',timeout=3).read().decode()
sample=json.loads(raw)
assert len(sample['history'])>=3000 and sample['history'][-1]['step']<=sample['status']['step']
test=body[:body.index('async function api(')]+"""
const sample="""+json.dumps(sample)+""";
render(sample);
const statesTest=[];
for(const n of ['120','600','all']) {
  range=n; $('rawScores').checked=true;redraw();
  statesTest.push($('wr').textContent);
}
$('rawScores').checked=false; redraw();
const recent=sample.history.map(r=>r.win_rate).filter(Number.isFinite).slice(-100);
const expected=pct(recent.reduce((s,x)=>s+x,0)/recent.length);
if(recent.length===100 && statesTest.every(score=>score===expected)) document.title='GREEN_OK';
</script></body></html>
"""
p=tmp/'console-static-test.html'
p.write_text(test,encoding='utf8')
assert 'GREEN_OK</title>' in run(p,'--dump-dom','--virtual-time-budget=500')
run(p,'--window-size=1340,1430',f'--screenshot={tmp/"score-graph.png"}','--virtual-time-budget=500')
print('PASS full history, 120 / 600 / all steps, raw and rolling scores')
