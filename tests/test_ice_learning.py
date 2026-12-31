"""Training contracts shared between the smoke and full ice experiments."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v2_learn import Learner, ice_seats, project_policy, visible, choose_opponent
from v2_train import CONFIG, Session


class IceLearning(unittest.TestCase):
    def test_specialist_always_trains_only_ice_against_greedy_v9(self):
        self.check_specialist(False)

    def test_specialist_always_trains_only_lyney_against_greedy_v9(self):
        self.check_specialist(True)

    def check_specialist(self, lyney):
        cfg = dict(CONFIG, batch=8, distill_steps=960, specialist_start=7960, family="ice")
        if lyney:
            cfg.update(specialist_deck="lyney", specialist_start=7760)
        self.assertTrue(all(choose_opponent(cfg, step, {})=="v9" for step in range(7000,10000)))
        learner = Learner.__new__(Learner)
        learner.cfg, learner.ice, learner.specialist, learner.device = cfg, True, True, "cpu"
        n = cfg["batch"]
        x = torch.zeros(n,1,dtype=torch.int32)
        board = SimpleNamespace(data=[x.clone() for _ in range(8)], mask=torch.ones(n,122),
                                truth=x.clone(),foe_deck=x.clone(),meta=np.zeros((n,5),dtype=np.int32))
        board.data[3] = torch.full((n,122),2.)
        board.data[7] = torch.zeros(n,122,8,dtype=torch.int32)
        board.data[7][:,67,0] = 6
        moves = []
        layouts = ice_seats(cfg,7960)
        side = 1-layouts if lyney else layouts
        def observe():
            if len(moves)==2:
                board.meta[:,1] = layouts
                return 0
            actor = len(moves)
            board.meta[:,0] = actor
            # Acting deck is marked 1 when ice, 2 when Lyney.
            board.data[4][:,0] = torch.tensor(1+(layouts!=actor).astype(int))
            board.foe_deck[:] = 3-board.data[4]
            board.truth[:] = board.foe_deck
            return n
        board.observe, board.advance = observe, moves.append
        def rival(raw):
            torch.testing.assert_close(raw[3],board.data[3])
            torch.testing.assert_close(raw[4],board.data[4])
            return torch.nn.functional.one_hot(torch.ones(n,dtype=torch.long),122).float()
        learner.rival = rival
        learner.predict = lambda data:(torch.cat([torch.zeros(n,1),torch.full((n,121),-1e9)],1),torch.zeros(n))
        learner.value = lambda data:(torch.zeros(n),torch.zeros(n,122))
        with patch("v2_learn.Arena") as arena:
            arena.return_value.__enter__.return_value=board
            rows,_,info,roots = learner.collect(7960,"v9",lambda:None)
            np.testing.assert_array_equal(arena.call_args.kwargs["ice_seat"],layouts)
            for seat,action in enumerate(moves):
                np.testing.assert_array_equal(action,side!=seat)
            self.assertEqual(info["train_wr"],0. if lyney else 1.)
            self.assertEqual((info["ice_seat0"],info["ice_seat1"]),(4,4))
            self.assertEqual(len(rows[0]),n)
            self.assertTrue((rows[4]==(1 if lyney else 2)).all())
            torch.testing.assert_close(rows[8],rows[4])
            self.assertTrue((rows[9]==0).all() and (rows[12]==info["train_wr"]).all())
            self.assertEqual(len(roots),n)
            self.assertTrue(all(len(prefix)==(1-ice if lyney else ice) for _,prefix,_,_,ice in roots))
            for wrong in (None,7460):
                with self.assertRaises(ValueError):
                    learner.collect(7960,wrong,lambda:None)
            cfg["specialist_deck"] = "unknown"
            with self.assertRaises(ValueError):
                learner.collect(7960,"v9",lambda:None)

    @patch("v2_learn.Arena")
    def test_lyney_practice_preserves_ice_seats_and_scores_for_lyney(self, arena):
        learner = Learner.__new__(Learner)
        learner.cfg = dict(CONFIG, batch=8, specialist_start=7760, specialist_deck="lyney")
        learner.ice, learner.specialist, learner.device = True, True, "cpu"
        learner.actor = lambda *x: (torch.zeros(2,122),None,torch.zeros(2,122),None)
        learner.predict = lambda x: (torch.cat([torch.zeros(8,1),torch.full((8,121),-1e9)],1),None)
        learner.v9_move = lambda *args: torch.ones(8,dtype=torch.long)
        origin = arena.return_value.__enter__.return_value
        origin.meta = np.ones((2,5),dtype=np.int32)
        origin.data = [torch.zeros(2,1) for _ in range(8)]
        origin.mask,origin.foe_deck,origin.truth = torch.ones(2,122),torch.ones(2,1),torch.ones(2,1)
        origin.observe.return_value = 2
        def reset(seeds, device, *, train, ice_seat):
            origin.ice_seat = ice_seat
            origin.meta[:,0] = 1-ice_seat
            return arena.return_value
        arena.side_effect = reset
        fork = origin.fork.return_value.__enter__.return_value
        fork.meta = np.zeros((8,5),dtype=np.int32)
        fork.data = [torch.zeros(8,1) for _ in range(8)]
        fork.mask, fork.foe_deck = torch.ones(8,122),torch.ones(8,1)
        fork.observe.side_effect = [8,8,0]
        def advance(action):
            turn = fork.advance.call_count - 2
            if turn >= 0:
                np.testing.assert_array_equal(action, np.repeat(origin.ice_seat,4)==turn)
            fork.meta[:,0] = turn+1
            fork.meta[:,1] = 1-np.repeat(origin.ice_seat,4)
        fork.advance.side_effect = advance
        buffer = [(100+i,[],1.,0,i) for i in (0,1)]
        practice,_ = learner.practice(7774,buffer,lambda: None)
        torch.testing.assert_close(practice[3],torch.ones(2,2))
        self.assertEqual(fork.advance.call_count,3)
        # A replay buffer cannot be shared by the two training branches.
        learner.cfg["specialist_deck"] = "ice"
        with self.assertRaisesRegex(ValueError,"wrong deck"):
            learner.practice(7774,buffer,lambda: None)

    def test_retry_only_slows_actor_after_distillation(self):
        learner = Learner.__new__(Learner)
        learner.cfg = dict(CONFIG, distill_steps=960, distill_lr=.00018, actor_scale=.2)
        groups = [{}, {}, {}]
        learner.opt = SimpleNamespace(param_groups=groups)
        self.assertGreater(learner.schedule(959), .00007)
        rate = learner.schedule(960)
        self.assertAlmostEqual(rate, CONFIG["lr"] * .2 / CONFIG["warmup"])
        self.assertAlmostEqual(groups[1]["lr"], rate * 1.35 / .2)
        self.assertAlmostEqual(groups[2]["lr"], rate * 2 / .2)
        del learner.cfg["actor_scale"]
        self.assertAlmostEqual(learner.schedule(960), rate * 5)

    def test_retry_evaluates_more_often_without_extra_opponents(self):
        s = Session.__new__(Session)
        s.cfg = dict(CONFIG, distill_steps=960, steps=30960, early_eval=50, forked_from="source")
        s.ice = True
        s.speeds = dict(self=8., past=6., benchmark=15., branch=0.)
        s.stats = dict(step=960)
        self.assertEqual(s.estimate(), 30000*7 + 305*15)
        evaluations, snapshots = [], []
        s.evaluate = evaluations.append
        s.snapshot = snapshots.append
        s.save = lambda: None
        for n in range(961, 1561):
            s.stats["step"] = n
            s.boundary()
        self.assertEqual(evaluations, [*range(1010,1461,50),1560])
        self.assertEqual(snapshots, [1060,1460])

    def test_seats_are_balanced_with_each_learner_seat(self):
        for i in (0, 33, 960, 972, 9999):
            ice = ice_seats(CONFIG, i)
            np.testing.assert_array_equal(ice, ice_seats(CONFIG, i))
            for seat in (0, 1):
                self.assertEqual(int(ice[seat::2].sum()), CONFIG["batch"] // 4)

    def test_duplicate_rerolls_preserve_probability(self):
        p = torch.tensor([[.15,.21,.4,.24], [.1,.1,.7,.1]])
        ids = torch.tensor([[0,0,2,0], [0,1,2,2]],dtype=torch.int32)
        expected = torch.tensor([[.6,0,.4,0],[.1,.1,.8,0]])
        torch.testing.assert_close(project_policy(p.log(),ids), expected)

    def test_visible_foe_does_not_change_teacher_inputs(self):
        a = SimpleNamespace(data=[torch.tensor(i) for i in range(8)],mask=torch.tensor(71))
        self.assertEqual(visible(a,"cpu")[4],4)
        a.foe_deck = torch.tensor(30)
        x = visible(a,"cpu")
        self.assertEqual([int(t) for t in x],[0,1,2,71,30,5,6,7])
        self.assertEqual(a.data[4],4)
        self.assertEqual(a.data[3],3)

    def test_phase_switch_excludes_imitation_snapshots(self):
        s = Session.__new__(Session)
        s.cfg = dict(CONFIG, distill_steps=960, steps=30960)
        s.stats = {}
        s.ice = True
        s.speeds = {"distill":4., "self":8., "past":6., "benchmark":15., "branch":0.}
        evaluations, snapshots = [], []
        s.evaluate = evaluations.append
        s.snapshot = snapshots.append
        s.save = lambda: None
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            s.path = Path(folder)
            s.checkpoint = s.path/"latest.pt"
            s.checkpoint.touch()
            for n in (100,500,900,960,1000,1060,1460):
                s.stats["step"] = n
                s.boundary()
                s.estimate()
                if n == 960:
                    self.assertEqual(s.stats["distill_eta_s"],0)
                    self.assertEqual(s.estimate(),30000*7+300*15)
        self.assertEqual(snapshots,[960,1060,1460])
        self.assertEqual(evaluations,[100,500,900,960,1060,1460])


if __name__ == "__main__":
    unittest.main()
