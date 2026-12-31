"""Train V2 self-play or the two-deck ice experiment with a finite warm start."""
import argparse
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from policy import ROOT, torch
from train import write

CONFIG = dict(seed=20261230, steps=30000, schedule_steps=30000, batch=128, mini=384, epochs=2,
              lr=.000075, warmup=80, boost_start=300, practice=True, practice_start=100,
              benchmark=100, pairs=128, snapshot=500, save=25, capacity=14, family="v2")
VERSION = 2


class Pause(Exception):
    pass


def save_json(path, obj):
    write(path, json.dumps(obj,ensure_ascii=False,allow_nan=False))


def fork_ice(source, destination):
    """Start a separate PPO run at the completed distillation boundary."""
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(source/"distilled.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = state["cfg"]
    step = state["stats"]["step"]
    if (state["version"] != VERSION or cfg["family"] != "ice" or step != cfg["distill_steps"]
            or state["fingerprint"] != lineage(True) or set(state["pool"]) != {step}
            or state["matches"][-1]["step"] != step):
        raise ValueError("Expected a matching completed ice distillation checkpoint")
    cfg.update(actor_scale=.2, entropy_scale=.1, kl_limit=.01, early_eval=50,
               cache_limit_mb=3400, forked_from=source.name)
    state["stats"].update(state="paused",phase="已暂停",pid=0,message="已载入蒸馏断点，可以开始自主强化")
    destination.mkdir(parents=True)
    (destination/"pool").mkdir()
    (destination/"pairs").mkdir()
    name = f"opponent-{step}.pt"
    shutil.copyfile(source/"pool"/name,destination/"pool"/name)
    for item in state["matches"]:
        name = f'{item["step"]}-v9.json'
        shutil.copyfile(source/"pairs"/name,destination/"pairs"/name)
    with (source/"metrics.jsonl").open("rb") as src, (destination/"metrics.jsonl").open("xb") as dst:
        for row in src:
            if json.loads(row)["step"] > step:
                break
            dst.write(row)
    save_json(destination/"benchmarks.json",state["matches"])
    save_json(destination/"status.json",state["stats"])
    write(destination/"latest.pt",state)


def lineage(ice=False):
    names = (["assets/ice.toml", "arena_ice.dll", "assets/v9.safetensors"] if ice
             else ["assets/linnea.toml", "arena_v2.dll"])
    names += ["v2_model.py", "belief.py"]
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


class Session:
    def __init__(self, path, cfg):
        self.path = path
        self.checkpoint = path/"latest.pt"
        self.stats = dict(step=0,games=0,env_steps=0,elapsed_s=0.,branches=0,practice_total=0)
        self.elapsed = 0.
        self.t0 = time.monotonic()
        self.speeds, self.matches = {}, []
        self.folder = path/"pool"
        self.folder.mkdir(parents=True,exist_ok=True)
        self.pool, self.review, self.fresh = {}, [], []
        self.bench = None
        self.ice = cfg["family"] == "ice"
        self.specialist = False
        self.deck = None
        self.reference = None
        self.cfg, self.fingerprint = cfg, lineage(self.ice)
        self.log = self.path/"metrics.jsonl"

    def check(self):
        if (self.path/"pause.request").exists():
            raise Pause

    def status(self, state, phase, message, **other):
        self.stats.update(state=state,phase=phase,message=message,pid=os.getpid(),updated_at=time.time(),
                          total_steps=self.cfg["steps"],seed=self.cfg["seed"],
                          elapsed_s=self.elapsed+time.monotonic()-self.t0,**other)
        if torch.cuda.is_initialized():
            self.stats["gpu_mb"] = round(torch.cuda.max_memory_reserved()/2**20,1)
            self.stats["reserved_mb"] = round(torch.cuda.memory_reserved()/2**20,1)
        save_json(self.path/"status.json",self.stats)

    def initialize(self):
        from v2_learn import Learner
        state = None
        if self.checkpoint.exists():
            state = torch.load(self.checkpoint,map_location="cpu",weights_only=True)
            if state["version"] != VERSION or state["cfg"]["family"] != self.cfg["family"]:
                raise ValueError("Unsupported checkpoint")
            if state["fingerprint"] != self.fingerprint:
                raise ValueError("Model, engine or deck changed. Use original build or a new run.")
            self.cfg = state["cfg"]
            self.specialist = "specialist_start" in self.cfg
            if self.specialist:
                self.deck = self.cfg.get("specialist_deck", "ice")
                other = {"ice": "lyney", "lyney": "ice"}[self.deck]
                if state["stats"].get("specialist_deck", "ice") != self.deck:
                    raise ValueError("Specialist deck does not match checkpoint")
                if not self.ice or state["pool"] or state["stats"]["step"] < self.cfg["specialist_start"]:
                    raise ValueError("Unexpected specialist checkpoint")
                from stats import summarize
                self.reference = json.loads((ROOT/"assets/room-reference.json").read_bytes())[other]
                if state["stats"][other+"_step"] != self.reference["step"]:
                    raise ValueError("Unexpected reference checkpoint")
                state["stats"]["reference_score"] = summarize(self.reference["rows"])["score"]
                # Earlier checkpoints stored a second policy for dual evaluation.
                state.pop(other+"_actor", None)
            folder = self.path.name.casefold()
            if folder in ("ice-specialist", "lyney-specialist") and folder != f"{self.deck}-specialist":
                raise ValueError("The specialist requires its own forked checkpoint")
            self.stats = state["stats"]
            self.elapsed = self.stats["elapsed_s"]
            self.speeds, self.matches = state["speeds"], state["matches"]
            if self.specialist:
                from room_score import room_summary, room_score
                for old in self.matches:
                    if "room" in old:
                        continue
                    archive = self.path/"pairs"/f'{old["step"]}-v9.json'
                    if archive.exists():
                        rows = json.loads(archive.read_bytes())
                        old["room"] = room_summary(
                            [r for r in rows if r["seat"] == r["ice_seat"]],
                            [r for r in rows if r["seat"] != r["ice_seat"]])
                    else:
                        old["room"] = room_score(old["ice"], old["lyney"])
            self.pool, self.review, self.fresh = state["pool"], state["review"], state["fresh"]
            if self.log.exists():
                lines = []
                for line in self.log.read_text("utf8").splitlines():
                    try:
                        if json.loads(line)["step"] <= self.stats["step"]:
                            lines.append(line+"\n")
                    except ValueError:
                        pass
                write(self.log,"".join(lines))
            save_json(self.path/"benchmarks.json", self.matches)
            print("Resuming", self.stats["step"],flush=True)
        elif self.log.exists() or list(self.folder.glob("*.pt")):
            raise RuntimeError("No checkpoint found in an existing experiment")
        self.stats.update(family=self.cfg["family"], distill_steps=self.cfg.get("distill_steps",0))
        self.status("starting","初始化","检查 CUDA、模型和训练断点")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Standard training requires an NVIDIA GPU with BF16")
        torch.manual_seed(self.cfg["seed"])
        self.tr = Learner(self.cfg)
        self.stats.update(device_name=torch.cuda.get_device_name(), **self.tr.counts)
        if state is not None:
            self.tr.restore(state["learner"])
            if not all((self.folder/f"opponent-{k}.pt").exists() for k in self.pool):
                raise FileNotFoundError("One or more training opponents missing in pool")
        else:
            self.save()
        print("V2",self.cfg,self.tr.counts,self.stats["device_name"],flush=True)

    def save(self):
        self.stats["elapsed_s"] = self.elapsed+time.monotonic()-self.t0
        state = dict(version=VERSION,cfg=self.cfg,fingerprint=self.fingerprint,
              learner=self.tr.state(),stats=self.stats,pool=self.pool,review=self.review,
              fresh=self.fresh,matches=self.matches,speeds=self.speeds)
        write(self.checkpoint,state)
        # Evicted weights can only be retired after the new resume point is durable.
        for file in self.folder.glob("opponent-*.pt"):
            value = file.stem.split("-")[-1]
            if value.isdigit() and int(value) not in self.pool:
                file.unlink()

    def snapshot(self, step):
        if step in self.pool:
            return
        # FP16 archive is used only for frozen opponents, never to resume the learner.
        weights = {k:(v.half() if v.is_floating_point() else v).cpu()
                   for k,v in self.tr.ema.state_dict().items()}
        write(self.folder/f"opponent-{step}.pt",dict(step=step,seed=self.cfg["seed"],
              family=self.cfg["family"],actor=weights))
        self.pool[step] = dict(wr=.5,batches=0)
        if len(self.pool) > self.cfg["capacity"]:
            ids = sorted(self.pool)
            # Keep first and recent snapshots. Among crowded intervals replace
            # an easier opponent first. Hard opponents retain sampling weight.
            def redundant(i):
                gap = min(ids[i]-ids[i-1],ids[i+1]-ids[i])
                return gap / (.25+self.pool[ids[i]]["wr"])
            index = min(range(1,len(ids)-4),key=redundant)
            del self.pool[ids[index]]

    def policy_bundle(self):
        bundle = dict(family=self.cfg["family"], step=self.stats["step"], seed=self.cfg["seed"],
                      actor=self.tr.ema.state_dict(),fingerprint=self.fingerprint)
        if self.specialist:
            bundle["specialist_deck"] = self.deck
        return bundle

    def export(self):
        write(self.path/"final.pt",dict(self.policy_bundle(),belief=self.tr.belief.state_dict()))

    def keep_best(self):
        # latest.pt is replaced atomically. Preserve a separate resumable best.
        best = max((r for r in self.matches if r["step"] >= self.cfg["specialist_start"]),
                   key=lambda r:r[self.deck]["score"])
        if best["step"] == self.stats["step"]:
            base = self.path / f"best-{self.deck}"
            shutil.copyfile(self.checkpoint,base.with_suffix(".new"))
            os.replace(base.with_suffix(".new"),base.with_suffix(".pt"))
            save_json(base.with_suffix(".json"),best)

    def evaluate(self, step):
        if self.matches and self.matches[-1]["step"]==step:
            return
        start = time.monotonic()
        self.status("evaluating","换座评测","固定开局，双方交换座位")
        from v2_eval import Bench
        history = [i for i in self.pool if i < step]
        jobs = ["v9"] if self.ice else ["v9","v0"]
        result = dict(step=step)
        if history and (step-self.cfg.get("distill_steps",0)) % self.cfg["snapshot"] == 0:
            result["past_step"] = max(history)
            self.tr.load_opponent(self.folder,result["past_step"])
            jobs.append("past")
        with torch.random.fork_rng(devices=[0]):
            if self.bench is None:
                if self.ice:
                    from v2_eval import IceBench
                    self.bench = IceBench(self.tr,self.cfg["pairs"],deck=self.deck)
                else:
                    self.bench = Bench(self.tr,self.cfg["pairs"])
            folder = self.path/"pairs"
            folder.mkdir(exist_ok=True)
            for bot in jobs:
                self.status("evaluating",f"评测 · {bot}",f'同一批 {self.cfg["pairs"]} 个开局，双方交换座位')
                score, games = self.bench.run(bot,self.check)
                if self.specialist:
                    result.update(score)
                elif self.ice:
                    result[bot] = score["all"]
                    if bot=="v9":
                        result.update(ice=score["ice"], lyney=score["lyney"])
                    else:
                        result.update(past_ice=score["ice"], past_lyney=score["lyney"])
                else:
                    result[bot] = score
                save_json(folder/f"{step}-{bot}.json",games)
        if self.specialist:
            from stats import contrast
            from room_score import room_summary
            origin = self.cfg["specialist_start"]
            previous = json.loads((folder/f"{origin}-v9.json").read_bytes())
            before = [row for row in previous if (row["seat"] == row["ice_seat"]) == (self.deck == "ice")]
            result[self.deck+"_vs_start"] = contrast(games, before)
            other = "lyney" if self.deck == "ice" else "ice"
            rows = {self.deck: games, other: self.reference["rows"]}
            result["room"] = room_summary(rows["ice"], rows["lyney"])
            result["reference"] = dict(deck=other, step=self.reference["step"])
            write(self.path/"candidates"/f"{step}.pt",self.policy_bundle())
        self.matches.append(result)
        save_json(self.path/"benchmarks.json",self.matches)
        self.measure("benchmark",time.monotonic()-start)
        keys = [self.deck, "room"] if self.specialist else jobs
        print("Paired dev",step,[(op,result[op]["score"]) for op in keys],flush=True)

    def measure(self, key, dur):
        old = self.speeds.get(key,dur)
        self.speeds[key] = .86*old + .14*min(dur,2*old)

    def estimate(self):
        c, s = self.cfg, self.speeds
        step = self.stats["step"]
        left = c["steps"]-step
        warmup = c.get("distill_steps",0)
        pre = max(0, warmup-step)
        left -= pre
        default = s.get("self",7.5 if self.ice else 0.)
        early = math.ceil(warmup/c["benchmark"])-step//c["benchmark"] if pre else 0
        evals = early+math.ceil((c["steps"]-warmup)/c["benchmark"])-max(0,step-warmup)//c["benchmark"]
        if "early_eval" in c:
            evals += sum(i % c["benchmark"] != 0 and step < warmup+i < c["steps"]
                         for i in range(c["early_eval"],c["snapshot"],c["early_eval"]))
        mean = .5*(default+s.get("past",default))
        if "specialist_start" in c:
            mean = s.get("past",default)
        if self.ice:
            self.stats["distill_eta_s"] = round(pre*s.get("distill",default) + early*s.get("benchmark",14.))
        return round(pre*s.get("distill",default) + left*mean + evals*s.get("benchmark",14.) + left*s.get("branch",1.3)/10)

    def practice(self, step):
        n = self.cfg["batch"]//4
        rl_step = step-self.cfg.get("distill_steps",0)
        if not self.cfg["practice"] or rl_step<self.cfg["practice_start"] or rl_step % 10 != 4:
            return None
        if len(self.fresh)<n:
            return None
        tick = time.monotonic()
        rng = np.random.default_rng([self.cfg["seed"],step,682])
        retained = min(n//2,len(self.review))
        priorities = np.array([row[2] for row in self.review],dtype=float)
        retry = rng.choice(len(priorities),retained,replace=False,
                           p=priorities/priorities.sum()) if retained else []
        selected = [self.review[i] for i in retry]
        selected.extend(self.fresh[i] for i in rng.choice(len(self.fresh),n-retained,replace=False))
        practice, marks = self.tr.practice(step,selected,self.check)
        retry = set(retry)
        self.review = [s for i,s in enumerate(self.review) if i not in retry]
        for i,score in marks:
            seed, actions, _, visits, *layout = selected[i]
            if visits<4 and score>.45:
                self.review.append((seed,actions,score,visits+1,*layout))
        self.review = self.review[-256:]
        self.fresh.clear()
        self.measure("branch",time.monotonic()-tick)
        return practice

    def boundary(self):
        cfg, s = self.cfg, self.stats
        step = s["step"]
        if step == 0:
            return
        warmup = cfg.get("distill_steps",0)
        pos = step-warmup if step>=warmup else step
        if "specialist_start" not in cfg and step>=warmup and (pos == cfg["benchmark"] or pos % cfg["snapshot"] == 0):
            self.snapshot(step)
        benchmark = pos%cfg["benchmark"] == 0 or step == cfg["steps"]
        if "early_eval" in cfg and 0 < pos < cfg["snapshot"] and step > warmup:
            benchmark |= pos % cfg["early_eval"] == 0
        if benchmark or step%cfg["save"] == 0 or step in (1,3):
            self.save()
        if benchmark:
            self.evaluate(step)
            self.save()
            if "specialist_start" in cfg:
                self.keep_best()
            if step == warmup and "forked_from" not in cfg and not (self.path/"distilled.pt").exists():
                shutil.copyfile(self.checkpoint, self.path/"distilled.new")
                os.replace(self.path/"distilled.new",self.path/"distilled.pt")

    def run(self):
        from v2_learn import choose_opponent
        self.initialize()
        cfg, s = self.cfg, self.stats
        if self.checkpoint.exists() and s["step"]:
            self.boundary()
        for step in range(s["step"],cfg["steps"]):
            self.check()
            if step % 25 == 0 and shutil.disk_usage(self.path).free < 600_000_000:
                raise Pause("剩余磁盘空间不足 600 MB，已暂停")
            rl_step = step-cfg.get("distill_steps",0)
            pre = rl_step < 0
            opponent = None if pre else choose_opponent(cfg,rl_step,self.pool)
            if self.specialist:
                ours, rival = ("冰草", "莉叶林") if self.deck == "ice" else ("莉叶林", "冰草")
                label = f"{ours}专项 · 对 v9 {rival}"
                message = f"我方始终执{ours}，每批平分先后手，v9 固定选最高分操作"
            else:
                label = "v9 双向蒸馏" if pre else ("自博弈" if opponent is None else f"历史对手 · 第 {opponent:,} 批")
                message = ("学习 v9 在两套牌上的动作分布，胜负来自实际对局" if pre
                           else "仅使用本轮自博弈和历史策略 · 评测权重不参与更新")
            self.status("running",label,message,opponent=opponent)
            self.tr.load_opponent(self.folder,opponent)
            torch.manual_seed(cfg["seed"]*1000000+step)
            start = time.monotonic()
            if pre:
                data, actions, info, roots = self.tr.demonstrations(step,self.check)
            else:
                data, actions, info, roots = self.tr.collect(step,opponent,self.check)
                s.pop("teacher_ice_score", None)
            self.check()
            before = time.monotonic()
            practice = self.practice(step)
            overhead = time.monotonic()-before
            # Never save half an optimizer pass. A pause inside rollout or
            # rehearsal leaves the previous update's weights untouched.
            metrics = self.tr.update(step,data,practice)
            del data,practice
            if ("cache_limit_mb" in cfg and step % 10 == 9
                    and torch.cuda.memory_reserved() > cfg["cache_limit_mb"] * 2**20):
                torch.cuda.empty_cache()
            self.fresh = (self.fresh+roots)[-192:]
            if opponent is not None and not self.specialist:
                record = self.pool[opponent]
                record["batches"] += 1
                record["wr"] += (info["train_wr"]-record["wr"])/min(20,record["batches"]+1)
            sec = time.monotonic()-start
            self.measure("distill" if pre else ("self" if opponent is None else "past"),sec-overhead)
            s.update(step=step+1,env_steps=s["env_steps"]+actions,games=(step+1)*cfg["batch"],
                     sps=round(actions/sec,1),iteration_s=round(sec,3),**metrics,**info)
            s["practice_total"] += metrics["branches"]
            s["eta_s"] = self.estimate()
            self.status("running",label,message)
            with self.log.open("a",encoding="utf8") as f:
                f.write(json.dumps(s,ensure_ascii=False,allow_nan=False)+"\n")
            if step<5 or s["step"]%10==0:
                print("Batch",s["step"],label,round(sec,2),"s",round(s["loss"],4),
                      "entropy",round(s["entropy"],4),"MB",s["gpu_mb"],flush=True)
            self.boundary()
        self.export()
        self.status("finished","已完成","终版模型和完整断点已保存",eta_s=0)
        self.save()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--ice",action="store_true",help="Ice vs Lyney, v9 warm start followed by independent self-play")
    p.add_argument("--seed",type=int,default=CONFIG["seed"])
    p.add_argument("--steps",type=int,default=CONFIG["steps"])
    p.add_argument("--smoke",action="store_true",help="Only use with an isolated test run")
    args = p.parse_args()
    cfg = dict(CONFIG,steps=args.steps,seed=args.seed,schedule_steps=args.steps)
    if args.ice:
        os.environ["ICE_LYNEY"]="1"
        cfg.update(family="ice",distill_steps=960,distill_lr=.00018,steps=args.steps+960)
    else:
        os.environ.pop("ICE_LYNEY",None)
    path = (args.run or ROOT/("runs/ice-standard" if args.ice else "runs/v2-standard")).resolve()
    if path.name.casefold() in ("ice-specialist", "lyney-specialist") and (not args.ice or not (path/"latest.pt").is_file()):
        p.error("Prepare the matching specialist checkpoint first, then run with --ice")
    if path == ROOT/("runs/v2-standard" if args.ice else "runs/ice-standard"):
        p.error("The training directory belongs to the other experiment")
    if args.smoke:
        if ROOT/".tmp" not in path.parents:
            p.error("Smoke tests must use a separate --run below .tmp")
        cfg.update(steps=6,schedule_steps=6,benchmark=2,save=1,snapshot=4,pairs=8,
                   practice_start=0,boost_start=-1200,batch=16,mini=192,epochs=1)
        if args.ice:
            cfg.update(steps=8,distill_steps=2,batch=8,mini=48,pairs=4)
    if not 0<=cfg["seed"]<2**31 or cfg["steps"]<1 or cfg["steps"]*cfg["batch"] >= 1300000000:
        p.error("Invalid seed or training length")
    path.mkdir(exist_ok=True,parents=True)
    with (path/"train.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        job = Session(path,cfg)
        try:
            job.run()
        except Pause as reason:
            job.status("pausing","保存断点","保存最近一个完整批次")
            job.save()
            job.status("paused","已暂停",str(reason) or "断点已保存，可继续训练")
        except BaseException as err:
            traceback.print_exc()
            job.status("error","异常退出",str(err)[:420])
            raise


if __name__=="__main__":
    main()
