"""V2 self-play, with optional finite policy pretraining for the ice matchup."""
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from belief import Belief
from learn import Runner, amp, sample
from v2_arena import Arena
from v2_model import Actor, Critic


def visible(arena, device):
    raw = arena.data
    # For a fixed pair of decks the two lineups uniquely identify our list.
    # The 30 slots here must correspond to the *opponent's* public play counts,
    # hand labels and belief targets. The v9 teacher still gets its own list.
    inputs = [*raw[:3], arena.mask, getattr(arena, "foe_deck", raw[4]), *raw[5:]]
    return [x.to(device, copy=True, non_blocking=True) for x in inputs]


def ice_seats(cfg, step):
    """Balance ice/lyney independently of the learning seat (even/odd lanes)."""
    n = cfg["batch"]
    rng = np.random.default_rng([cfg["seed"], step, 286])
    return np.stack([rng.permutation(np.arange(n // 2) % 2) for _ in range(2)], 1).ravel()


def specialist_seats(cfg, ice_seat):
    """The simulator and replay always store Ice's seat, even for Lyney training."""
    deck = cfg.get("specialist_deck", "ice")
    if deck == "ice":
        return ice_seat
    if deck == "lyney":
        return 1 - ice_seat
    raise ValueError(f"Unknown specialist deck: {deck}")


def project_policy(log_probs, equivalents):
    """Sum probability mass for reroll presets with identical dice outcomes."""
    return torch.zeros_like(log_probs).scatter_add_(1, equivalents.long(), log_probs.exp())


def make_belief():
    return Belief(d=128, hidden=160, layers=3, context_dim=256)


def fresh_seeds(seed, step, n):
    # Disjoint from the evaluation intervals. The step number is zero based.
    i = np.arange(n, dtype=np.int64) + n * step
    return 1 + (i * 104729 + seed * 1237) % 1300000000


@torch.no_grad()
def seat_advantages(who, active, win0, baseline, expected, chosen, mix, lam=.95):
    """Unroll both players separately. Opponent/environment steps are transitions.

    baseline is V(s), expected is E_pi[Q(s,a)], chosen is Q(s,a).
    At mix=0 this is GAE. At mix=1 the trace uses Expected SARSA residuals.
    At lambda=1 with mix=0 it reduces to the exact return minus the baseline.
    """
    v = torch.lerp(baseline, expected, mix)
    q = torch.lerp(baseline, chosen, mix)
    out = torch.empty_like(v)
    follow = torch.stack((win0, 1-win0))
    for i in reversed(range(len(who))):
        seat = who[i].clamp_min(0).long()[None]
        target = follow.gather(0, seat)[0]
        out[i] = target - v[i]
        prior = v[i] + lam * (target - q[i])
        follow.scatter_(0, seat, torch.where(active[i], prior, target)[None])
    return out


def branch_weights(qlogits, ids, returns):
    """Each root contributes once, regardless of the number of continuations."""
    logits = qlogits.gather(1, ids)
    return F.binary_cross_entropy_with_logits(logits, returns)


def choose_opponent(cfg, step, pool):
    if "specialist_start" in cfg:
        return "v9"
    if not pool:
        return None
    r = np.random.default_rng([cfg["seed"], step, 17])
    latest = sorted(pool)
    # Half current self, the rest split between recent, difficult and old policies.
    slot = step % 20
    if slot < 10:
        return None
    if slot < 16:
        return int(r.choice(latest[-3:]))
    if slot < 19:
        difficulty = np.array([1-pool[i]["wr"] for i in latest])
        weight = (.1 + difficulty) ** 2
        return int(r.choice(latest, p=weight / weight.sum()))
    return int(r.choice(latest[:-3] or latest))


class Learner:
    def __init__(self, cfg, device="cuda"):
        self.cfg, self.device = cfg, device
        self.ice = cfg["family"] == "ice"
        self.specialist = "specialist_start" in cfg
        self.teacher = None
        self.v9 = None
        self.actor = Actor().to(device)
        self.critic = Critic().to(device)
        self.belief = make_belief().to(device)
        self.aux = nn.Linear(256, 38).to(device)
        self.ema = copy.deepcopy(self.actor).requires_grad_(False).eval()
        if not self.specialist:
            self.past = copy.deepcopy(self.ema)
            self.fixed = Runner(lambda x: self.past(*x)[0], device)
        self.loaded = None
        self.opt = torch.optim.AdamW([
            {"params": [*self.actor.parameters(), *self.aux.parameters()]},
            {"params": self.critic.parameters()}, {"params": self.belief.parameters()}],
            fused=device == "cuda", lr=cfg["lr"], weight_decay=.01, eps=1e-5)
        self.predict = Runner(lambda x: self.actor(*x)[:2], device)
        self.value = Runner(lambda x: self.critic(*x), device)
        if self.specialist:
            from policy import load_teacher
            self.v9 = load_teacher(9, device)
            self.rival = Runner(lambda x: self.v9.forward_policy(*x[:4], my_deck_ids=x[4])[0],
                                device, half=False)
        self.archives = []
        self.lanes = torch.arange(1, 9, device=device)
        self.modules = ("actor", "critic", "belief", "aux", "ema", "opt")
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.counts = dict(actor_params=count(self.actor)+count(self.aux), critic_params=count(self.critic),
                           belief_params=count(self.belief))
        self.counts["params"] = sum(self.counts.values())

    def state(self):
        return {k: getattr(self, k).state_dict() for k in self.modules}

    def restore(self, state):
        for name in self.modules:
            getattr(self, name).load_state_dict(state[name])

    def load_opponent(self, folder, stamp):
        if stamp == "v9" and self.specialist:
            return
        if stamp is not None and self.loaded != stamp:
            state = torch.load(folder / f"opponent-{stamp}.pt", weights_only=True, map_location="cpu")
            if state["seed"] != self.cfg["seed"] or state["step"] != stamp or state["family"] != self.cfg["family"]:
                raise ValueError("Unexpected opponent lineage")
            self.past.load_state_dict(state["actor"])
            self.loaded = stamp

    def v9_move(self, a, x):
        # v9 uses the unfiltered reroll mask and the acting player's own deck.
        raw = [*x[:3], *(t.to(self.device, non_blocking=True) for t in a.data[3:5])]
        return self.rival(raw).argmax(1)

    @torch.no_grad()
    def demonstrations(self, step, check):
        """Teach both lineups. The full teacher policy is projected onto V2 actions."""
        if not self.ice or step >= self.cfg["distill_steps"]:
            raise ValueError("Outside pretraining")
        if self.teacher is None:
            from policy import load_teacher
            from learn import teach
            self.v9 = load_teacher(9, self.device)
            self.teacher = Runner(lambda raw: teach(self.v9, raw), self.device)
        n, d = self.cfg["batch"], self.device
        seeds = fresh_seeds(self.cfg["seed"], step, n)
        layouts = ice_seats(self.cfg, step)
        greedy = (torch.arange(n, device=d) // 2 + step) % 4 == 0
        rows = []
        with Arena(seeds, device=d, train=True, ice_seat=layouts) as a:
            while a.observe():
                if len(rows) % 16 == 0:
                    check()
                x = visible(a, d)
                raw = [*x[:3], a.data[3].to(d, non_blocking=True),
                       a.data[4].to(d, non_blocking=True), x[5]]
                lp, value = self.teacher(raw)
                mapping = a.equivalents.to(d, non_blocking=True)
                target = project_policy(lp, mapping)
                # Actually follow v9's raw choice, including its greedy preset.
                # Train V2 on the corresponding distinct outcome.
                move = torch.where(greedy, lp.argmax(1), sample(lp))
                action = mapping.gather(1, move[:,None])[:,0].long()
                who = torch.from_numpy(a.meta[:,0].copy()).to(d, non_blocking=True)
                rows.append((*x, a.truth.to(d, copy=True, non_blocking=True), action,
                             target, value.sigmoid(), who))
                a.advance(action.int().cpu().numpy())
            meta = a.meta.copy()
        arrays = [torch.stack(col) for col in zip(*rows)]
        del rows
        who = arrays.pop()
        winner = torch.as_tensor(meta[:,1], device=d)
        arrays.append(torch.where(winner == 255, .5, (who == winner).float()))
        keep = (who >= 0) & (arrays[3].sum(2) > 1)
        ix = keep.flatten().nonzero().flatten()
        data = [v.flatten(0,1).index_select(0,ix) for v in arrays]
        if not torch.allclose((data[10]*data[3]).sum(1), torch.ones(len(ix),device=d), atol=1e-4):
            raise ValueError("Teacher probability outside legal student actions")
        info = dict(train_wr=None, boost=0., mean_actions=float(meta[:,2].mean()),
                    mean_rounds=float(meta[:,4].mean()), draw_rate=float(np.mean(meta[:,1]==255)),
                    teacher_ice_score=float(np.where(meta[:,1]==255, .5, meta[:,1]==layouts).mean()))
        return data, int(meta[:,2].sum()), info, []

    @torch.no_grad()
    def collect(self, step, opponent, check):
        n, d = self.cfg["batch"], self.device
        seeds = fresh_seeds(self.cfg["seed"], step, n)
        side = (np.arange(n) + step) % 2
        fixed = opponent is not None
        rows = []
        layouts = ice_seats(self.cfg, step) if self.ice else None
        if self.specialist:
            if opponent != "v9" or layouts is None:
                raise ValueError("Deck specialists train exclusively against v9 in the Ice/Lyney matchup")
            side = specialist_seats(self.cfg, layouts)
        kw = dict(ice_seat=layouts) if self.ice else {}
        with Arena(seeds, device=d, train=True, **kw) as a:
            while a.observe():
                if len(rows) % 16 == 0:
                    check()
                x = visible(a, d)
                truth = a.truth.to(d, copy=True, non_blocking=True)
                who = torch.from_numpy(a.meta[:, 0].copy()).to(d, non_blocking=True)
                role = (who == torch.as_tensor(side, device=d)) if fixed else who >= 0
                lp, val = self.predict(x)
                action = sample(lp)
                if self.specialist:
                    action = torch.where(role, action, self.v9_move(a,x))
                elif fixed:
                    action = torch.where(role, action, sample(self.fixed(x)))
                base, qs = self.value([*x, truth])
                q = qs.sigmoid()
                rows.append((*x, truth, who, role, action, lp.gather(1, action[:, None])[:, 0],
                             val.sigmoid(), base.sigmoid(), (lp.exp()*q).sum(-1),
                             q.gather(1, action[:, None])[:, 0]))
                a.advance(action.int().cpu().numpy())
            meta = a.meta.copy()
        arrays = [torch.stack(col) for col in zip(*rows)]
        del rows
        who, role, action, old, pred, base, expected, chosen = arrays[9:]
        winner = torch.as_tensor(meta[:, 1], device=d)
        w0 = torch.where(winner == 255, .5, (winner == 0).float())
        z = torch.where(who == 0, w0, 1-w0)
        # Give the privately informed critic time to learn from terminal results.
        rl_step = step - self.cfg.get("distill_steps", 0)
        boost = .80 * min(1., max(0., (rl_step-self.cfg["boost_start"])/1200))
        # Forced transitions have no fitted value target, so skip them in the trace too.
        keep = role & (arrays[3].sum(2) > 1)
        advantage = seat_advantages(who, keep, w0, base, expected, chosen, boost)
        ix = keep.flatten().nonzero().flatten()
        flat = [x.flatten(0, 1).index_select(0, ix) for x in [*arrays[:9], action, old, advantage, z]]
        wr = float(np.mean(np.where(meta[:, 1] == 255, .5, meta[:, 1] == side))) if fixed else None
        stats = dict(train_wr=wr, boost=boost, mean_actions=float(meta[:, 2].mean()),
                     mean_rounds=float(meta[:, 4].mean()), draw_rate=float(np.mean(meta[:, 1] == 255)))
        if self.specialist:
            stats.update(ice_seat0=int((layouts==0).sum()),ice_seat1=int((layouts==1).sum()))
        # Root selection uses only pre-decision visible information and policy estimates.
        # Never condition the branch pool on which player eventually won.
        roots = []
        if (not fixed or self.specialist) and self.cfg["practice"]:
            rng = np.random.default_rng([self.cfg["seed"], step, 52])
            valid = (keep & (arrays[7][:,:,67,0] == 6)).cpu().numpy()
            acts = action.cpu().numpy()
            vs = pred.cpu().numpy()
            for col in rng.permutation(n)[:min(n, 32)]:
                options = np.flatnonzero(valid[:, col])
                if len(options):
                    rare = options[vs[options, col] < .25]
                    t = int(rng.choice(rare if len(rare) and rng.random() < .25 else options))
                    row = (int(seeds[col]), acts[:t, col].tolist(), 1., 0)
                    roots.append((*row, int(layouts[col])) if self.ice else row)
        return flat, int(meta[:, 2].sum()), stats, roots


    @torch.no_grad()
    def practice(self, step, buffer, check):
        """Counterfactual supervision, deliberately outside the PPO trajectories.

        Every arm starts in the same hidden situation and uses the same random
        uniforms as its sibling. Future decisions see only the moving seat's view.
        """
        n = self.cfg["batch"] // 4
        if len(buffer) < n:
            return None, []
        rng = np.random.default_rng([self.cfg["seed"], step, 181])
        weights = np.array([s[2] for s in buffer], dtype=float)
        choice = rng.choice(len(buffer), n, replace=False, p=weights / weights.sum())
        selection = [buffer[i] for i in choice]
        device = self.device
        kw = dict(ice_seat=np.array([s[4] for s in selection])) if self.ice else {}
        with Arena([s[0] for s in selection], device, train=True, **kw) as origin:
            origin.replay([s[1] for s in selection])
            if origin.observe() != n or not np.all(origin.meta[:,3] > 0):
                raise ValueError("Non-action root in practice")
            root = visible(origin, device)
            me = origin.meta[:,0].copy()
            if self.specialist and not np.array_equal(me, specialist_seats(self.cfg, origin.ice_seat)):
                raise ValueError("Specialist practice root belongs to the wrong deck")
            truth = origin.truth.to(device, copy=True)
            with amp(device):
                lp, _, est, _ = self.actor(*root)
            best = lp.argmax(-1)
            jitter = -torch.empty_like(lp).exponential_().log()
            # Include every legal action in the sampling support, even if the
            # current policy has become overconfident in a different choice.
            proposal = torch.where(torch.rand(n, 1, device=device) < .25,
                                   torch.zeros_like(lp), lp*.65)
            alt = (proposal+jitter).masked_fill(root[3] == 0, -1e9)
            alt.scatter_(1,best[:,None],-1e9)
            candidates = torch.stack((best, alt.argmax(-1)), 1)
            seeds = rng.integers(1, 2147483647, size=n*2, dtype=np.uint32)
            with origin.fork(np.repeat(np.arange(n),4), seeds.repeat(2), device) as fork:
                if self.specialist:
                    # Both continuations of both actions use the root player's deck.
                    learner_seats = np.repeat(me, 4)
                fork.advance(candidates.repeat_interleave(2, dim=0).flatten().int().cpu().numpy())
                length = 0
                while fork.observe():
                    if length % 12 == 0:
                        check()
                    x = visible(fork, device)
                    lp, _ = self.predict(x)
                    g = -torch.empty((2*n,122), device=device).exponential_().log()
                    action = (lp+g.repeat_interleave(2,0)).argmax(1)
                    if self.specialist:
                        role = torch.as_tensor(fork.meta[:,0] == learner_seats, device=device)
                        action = torch.where(role, action, self.v9_move(fork,x))
                    fork.advance(action.int().cpu().numpy())
                    length += 1
                wins = fork.meta[:,1].reshape(n,2,2)
                scores = np.where(wins == 255,.5,wins == me[:,None,None])
        ret = torch.as_tensor(scores.mean(axis=1), device=device, dtype=torch.float32)
        flips = (scores[:,:,0] != scores[:,:,1]).mean()
        delta = (est.sigmoid().gather(1,candidates)-ret).cpu().numpy()
        priority = np.abs(delta[:,0]-delta[:,1])
        reviewed = [(int(j), float(.15+2*score)) for j,score in zip(choice,priority)]
        return (root, truth, candidates, ret, float(flips)), reviewed

    def schedule(self, step):
        cfg = self.cfg
        warmup = cfg.get("distill_steps", 0)
        actor_scale = 1.
        if step < warmup:
            frac = step / warmup
            lr = cfg["distill_lr"] * min(1., (step+1)/20) * (1.-.6*frac)
        else:
            step -= warmup
            actor_scale = cfg.get("actor_scale", 1.)
            warm = min(1., (step + 1) / cfg['warmup'])
            frac = min(1., step / cfg["schedule_steps"])
            lr = cfg["lr"] * warm * (.2 + .8*(1+math.cos(math.pi*frac))*.5)
        for group, ratio in zip(self.opt.param_groups, [actor_scale,1.35,2.0]):
            group["lr"] = lr * ratio
        return self.opt.param_groups[0]["lr"]

    def update(self, step, data, practice):
        warmup = self.cfg.get("distill_steps", 0)
        distill = step < warmup
        if warmup and step == warmup:
            # No imitation momentum or teacher graph in autonomous training.
            self.opt.state.clear()
            self.teacher = self.v9 = None
        rate = self.schedule(step)
        n = len(data[0])
        if n == 0:
            raise ValueError("No trainable decisions")
        if not distill:
            adv = data[11]
            data[11] = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(.1)
        metrics = []
        agreements = []
        entropy_weight = 0. if distill else (
            self.cfg.get("entropy_scale",1.) * (.002 + .008 * (1+(step-warmup)/300)**(-.5)))
        kl_limit = None if distill else self.cfg.get("kl_limit")
        nll = torch.zeros((), device=self.device)
        supervised_rows = 0
        auxloss = torch.zeros_like(nll)
        counter = torch.zeros_like(nll)
        train_groups = [list(g["params"]) for g in self.opt.param_groups]
        for epoch in range(self.cfg["epochs"]):
            shuffled = torch.randperm(n, device=self.device)
            for k, indices in enumerate(shuffled.split(self.cfg["mini"])):
                if len(indices) < self.cfg["mini"]//4 and k:
                    continue
                batch = [p.index_select(0,indices) for p in data]
                x = batch[:8]
                y, a, z = batch[8], batch[9], batch[12]
                self.opt.zero_grad(set_to_none=True)
                with amp(self.device):
                    lp, value, q, context = self.actor(*x)
                    aux = self.aux(context)
                if distill:
                    target, teacher_win = batch[10:12]
                    policy = F.kl_div(lp, target, reduction="batchmean")
                    agreements.append((lp.detach().argmax(1) == target.argmax(1)).float().mean())
                    value_target = .65*teacher_win + .35*z
                    kl = lp.new_zeros(())
                else:
                    old, advantage = batch[10:12]
                    log_ratio = lp.gather(1,a[:,None])[:,0] - old
                    ratio = log_ratio.exp()
                    kl = ((ratio-1)-log_ratio).mean()
                    policy = -torch.minimum(ratio*advantage, ratio.clamp(.84,1.16)*advantage).mean()
                    value_target = z
                entropy = -(lp.exp()*lp).sum(1).mean()
                value_loss = F.binary_cross_entropy_with_logits(value,value_target)
                q_loss = F.binary_cross_entropy_with_logits(q.gather(1,a[:,None])[:,0],z)
                cards = (x[4][:,:,None] == y[:,None,:10]).any(-1) & (x[4] != 0)
                dice = (y[:,10:,None] == self.lanes).any(1)
                auxloss = F.binary_cross_entropy_with_logits(aux.float(),torch.cat((cards,dice),1).float())
                loss = (policy + .5*value_loss + .22*q_loss + .08*auxloss
                        - entropy_weight*entropy + .08*kl)
                loss.backward()
                if epoch == 0:
                    with amp(self.device):
                        cv, cq = self.critic(*x,y)
                    critic_loss = (F.binary_cross_entropy_with_logits(cv,z) +
                                   F.binary_cross_entropy_with_logits(cq.gather(1,a[:,None])[:,0],z))
                    critic_loss.backward()
                    with amp(self.device):
                        belief_loss = self.belief(*x[:6],y,context=context.detach()).mean()
                    belief_loss.backward()
                    nll = nll + belief_loss.detach()*len(z)
                    supervised_rows += len(z)
                    # Pairwise rollouts train only the Q predictions. No hidden
                    # state is supplied to the actor and no winner becomes a policy label.
                    if k == 0 and practice is not None:
                        roots, hidden, arms, returns, _ = practice
                        with amp(self.device):
                            actor_q = self.actor(*roots)[2]
                            central_q = self.critic(*roots,hidden)[1]
                        counter = (branch_weights(actor_q,arms,returns)
                                   + branch_weights(central_q,arms,returns))
                        (.15 * counter).backward()
                        counter = counter.detach()
                else:
                    critic_loss = critic_loss.detach()
                norms = [nn.utils.clip_grad_norm_(params,1.,foreach=True)
                         for params in train_groups[:3 if epoch==0 else 1]]
                self.opt.step()
                metrics.append(torch.stack([v.detach() for v in
                    [loss,policy,value_loss,q_loss,critic_loss,entropy,kl,norms[0],auxloss]]))
                if epoch==0:
                    metrics[-1][7] = torch.stack(norms).max()
            if epoch == 0:
                critic_batches = len(metrics)
            # Check once per pass, so minibatches stay asynchronous on CUDA.
            if kl_limit is not None and epoch+1 < self.cfg["epochs"]:
                if torch.stack(metrics)[:,6].mean().item() > kl_limit:
                    break
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.actor.parameters()),
                                 max(.035,2/(step+2)))
        logged = torch.stack(metrics)
        averages = logged.mean(0)
        averages[4] = logged[:critic_batches,4].mean()
        values = torch.cat((averages,torch.stack([nll/supervised_rows,counter]))).tolist()
        if not all(map(math.isfinite,values)):
            raise FloatingPointError("Non-finite training metrics")
        return dict(zip(("loss","policy_loss","value_loss","q_loss","critic_loss","entropy","kl",
                         "grad_norm","aux_loss","belief_nll","branch_loss"),values), lr=rate,
                    distill_loss=values[1] if distill else None,
                    agreement=torch.stack(agreements).mean().item() if distill else None,
                    samples=n, branches=0 if practice is None else len(practice[1]),
                    branch_flip=None if practice is None else practice[-1],entropy_weight=entropy_weight,
                    ppo_epochs=0 if distill else epoch+1)
