"""Local bounded Codex review. No remote scheduler, persistent service or sleep override."""
import os,subprocess,shutil,time,json,msvcrt,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
from run import run
RUN=ROOT/'runs/cpu' if '--test' in sys.argv else run
lock=(RUN/'watch.lock').open('a+b')
lock.seek(0)
try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
except OSError:sys.exit(0)
exe=shutil.which('codex.exe')
if not exe:sys.exit('Codex CLI unavailable')
def check(s):
    reviews=RUN/'reviews'
    reviews.mkdir(exist_ok=True)
    name=reviews/time.strftime('%Y%m%d-%H%M%S')
    data=dict(status=s)
    for f in ['development.json','evaluation.json']:
        if (RUN/f).exists():data[f]=json.loads((RUN/f).read_text())[-8:]
    if (RUN/'history.jsonl').exists():
        lines=(RUN/'history.jsonl').read_text(encoding='utf8').splitlines()
        rows=[json.loads(x) for x in lines[-1000:]]
        data['trend']=[]
        for end in range(len(rows),0,-200):
            window=rows[max(0,end-200):end]
            scores=[r['win_rate'] for r in window if r.get('win_rate') is not None]
            if scores:data['trend'].append(dict(start=window[0]['step'],end=window[-1]['step'],duel=sum(scores)/len(scores)))
        data['trend'].reverse()
        if (RUN/'progress.json').exists():data['comparison']=json.loads((RUN/'progress.json').read_text())
    prompt="""这是用户已授权的本机七圣莉邪镜像训练定时检查。仅根据所给 JSON 检查，无需任何工具，不改动文件，不调用或安排其他任务。用简体中文简短报告训练进展、预计剩余时间、是否有异常、是否继续。第一行严格为 CONTINUE 或 PAUSE，仅在存在明确严重异常时选 PAUSE。训练前 960 批蒸馏，之后 PPO 自博弈与对 v9 交替，损失定义不同，win_rate 缺失或起初胜率低都正常。开发集和 monitor 扩大复核集用于选权重与监控趋势，均非正式成绩。train_score 与 duel 为带探索训练得分，不能视作正式得分。程序自动判断平台期，勿因一次下降暂停。若已结束请结合正式置信区间总结。""" + json.dumps(data,ensure_ascii=False)
    env=dict(os.environ)
    for k in ('CODEX_THREAD_ID','CODEX_TURN_ID','CODEX_INTERNAL_ORIGINATOR_OVERRIDE'):env.pop(k,None)
    env['TEMP']=env['TMP']=str(ROOT/'.tmp')
    args=[exe,'exec','--ephemeral','--skip-git-repo-check','-s','read-only','-C',str(ROOT),'-c','model_reasoning_effort="low"','-o',str(name.with_suffix('.md')),'-']
    print(time.ctime(),'checking',s['step'],flush=True)
    try:
        with name.with_suffix('.log').open('wb') as log:
            p=subprocess.run(args,input=prompt.encode(),env=env,stdout=log,stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
        if p.returncode:raise RuntimeError(p.returncode)
        note=name.with_suffix('.md').read_text(encoding='utf8')
        (RUN/'review.md').write_text(note,encoding='utf8')
        current=json.loads((RUN/'status.json').read_text(encoding='utf8'))
        if note.strip().splitlines()[0]=='PAUSE' and current['state']=='running' and s['pid']==current['pid']:
            (RUN/'pause.request').touch()
        print('review ready',flush=True)
        return True
    except Exception as e:
        print('review unavailable',e,flush=True)
        return False
def watch():
    last=RUN/'last_review.json'
    record=json.loads(last.read_text()) if last.exists() else {'time':time.time(),'count':0}
    while not (RUN/'watch.stop').exists():
        try:
            s=json.loads((RUN/'status.json').read_text(encoding='utf8'))
        except (OSError,ValueError):time.sleep(20);continue
        if s['state'] in ('paused','pausing'):return
        if s['state'] in ('failed','finished'):
            check(s);return
        if time.time()-s['updated_at']>1200:
            s['message']='状态超过20分钟没有更新，请检查训练进程'
            check(s);return
        eta=s.get('eta_s') or 0
        interval=3600 if s['total_steps']>3000 else max(900,min(3600,eta/4))
        if time.time()-record['time']>=interval and s['step']>0 and record['count']<16:
            ok=check(s)
            record={'time':time.time(),'count':record['count']+1,'failures':0 if ok else record.get('failures',0)+1}
            last.write_text(json.dumps(record))
            if record['failures']>=3:return
        time.sleep(30)
if __name__=='__main__':
    if '--test' in sys.argv:
        check(json.loads((RUN/'status.json').read_text(encoding='utf8')))
    else:watch()
