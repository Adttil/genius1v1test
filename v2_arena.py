"""V2 batch owner. Inputs are views of host buffers refreshed by observe().

data[:6] matches arena.Arena including the full 122-way legal mask. Use mask
for V2 policy logits. It keeps the lowest index per distinct reroll pool.
data[6] is chronological visible history, left-padded to 192 events.
In ICE_LYNEY mode data[4] remains the actor's deck for the v9 teacher.
foe_deck gives the opponent's sorted deck, indexed identically to data[5].
equivalents maps the teacher's raw moves to the canonical V2 indices.
data[7] contains one descriptor per original action, zero for illegal actions.

Both use [kind, dense item ID, source, target, detail, count, x, y]. Pointers
are actor-view entity token indices + 1, zero absent. Decision kinds 1..9 are
choose, switch, skill, play, tune, end, mulligan, reroll and select. Detail
is a one-based slot, tuning element, returned hand bitmask, or rerolled
element bitmask (Cryo..Dendro). Count is dice cost or number returned.
For actions, x = required or tuning element (1..7, 8 aligned, 0 unspecified),
y = fast | effectless<<1 | technique<<2 | forced<<3 | energy_cost<<4.
For events, x = side (1 self, 2 opponent), y = round. Extra events cover
own cards entering hand (10), damage (11), healing (12), knockout (13),
active character reveal (14), and public opening mulligan count (15).
"""
import ctypes as C
import os
from pathlib import Path
import tomllib

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
HISTORY_SIZE = 192
# In the pinned V9 registry card 331007 is entity 1092. It plays itself
# before the first action and cannot be in an action-phase hidden hand.
BLESSING_ID = 200 + 1092
CODE = tomllib.loads((ROOT / 'assets/linnea.toml').read_text('utf-8-sig'))['deck'][0]['share_code'].encode()
# Opt-in inside the standalone tactical runner only. No fallback to the
# training simulator if a requested tactical build is missing.
TACTICAL = os.environ.get("LINNEA_TACTICAL_ARENA") == "1"
ICE_LYNEY = os.environ.get("ICE_LYNEY") == "1"
if TACTICAL and ICE_LYNEY:
    raise ValueError("Cannot use the mirror tactical arena for Ice vs Lyney")
if ICE_LYNEY:
    ICE_CODES = tuple(d["share_code"].encode() for d in
                      tomllib.loads((ROOT / "assets/ice.toml").read_text("utf-8-sig"))["deck"])
    dll = C.CDLL(str(ROOT / "arena_ice.dll"))
else:
    dll = C.CDLL(str(ROOT / ('arena_tactical.dll' if TACTICAL else 'arena_v2.dll')))
ptr = C.c_void_p
if ICE_LYNEY:
    dll.ice_start.argtypes = [C.c_char_p, C.c_char_p, ptr, ptr, C.c_size_t]
    dll.ice_start.restype = ptr
else:
    dll.batch_start.argtypes = [C.c_char_p, ptr, C.c_size_t]
    dll.batch_start.restype = ptr
_observe = getattr(dll, f'observe_{HISTORY_SIZE}')
_observe.argtypes = [ptr] * (14 if ICE_LYNEY else 12)
dll.advance.argtypes = [ptr, ptr]
dll.replay.argtypes = [ptr, ptr, ptr]
dll.release.argtypes = [ptr]
dll.release.restype = None
dll.fork_exact.argtypes = [ptr, ptr, ptr, C.c_size_t]
dll.fork_exact.restype = ptr
dll.branch.argtypes = [ptr, ptr, ptr, C.c_size_t, ptr]
dll.branch.restype = ptr
dll.extras.argtypes = [ptr, C.c_size_t, ptr]


def _seeds(values):
    seeds = np.ascontiguousarray(values, dtype=np.uint32)
    if seeds.ndim != 1:
        raise ValueError('seeds must be a vector')
    return seeds


class Arena:
    def __init__(self, seeds, device='cpu', train=False, *, ice_seat=None, _native=None):
        seeds = _seeds(seeds)
        self.n = len(seeds)
        self.handle = _native
        if ICE_LYNEY:
            seats = np.asarray(ice_seat)
            if (seats.shape != (self.n,) or seats.dtype.kind not in "biu"
                    or np.any((seats != 0) & (seats != 1))):
                raise ValueError("ice_seat must specify seat 0 or 1 for each game")
            self.ice_seat = np.array(seats, dtype=np.uint8, order='C', copy=True)
        elif ice_seat is not None:
            raise ValueError("Set ICE_LYNEY=1 before importing the ice arena")
        pinned = torch.device(device).type == 'cuda'

        def buf(*dims, integer=False):
            return torch.zeros((self.n, *dims), dtype=torch.int32 if integer else torch.float32,
                               device='cpu', pin_memory=pinned)

        self.meta = np.empty((self.n, 5), np.int32)
        self.data = [buf(2448), buf(96, integer=True), buf(24, integer=True), buf(122),
                     buf(30, integer=True), buf(30), buf(HISTORY_SIZE, 8, integer=True),
                     buf(122, 8, integer=True)]
        self.mask = buf(122)
        self.truth = buf(26, integer=True) if train else None
        self.args = [self.meta.ctypes.data, *(b.data_ptr() for b in self.data), self.mask.data_ptr(),
                     self.truth.data_ptr() if train else None]
        if ICE_LYNEY:
            self.foe_deck = buf(30, integer=True)
            self.equivalents = buf(122, integer=True)
            self.args.extend((self.foe_deck.data_ptr(), self.equivalents.data_ptr()))
            if _native is None:
                self.handle = dll.ice_start(*ICE_CODES, seeds.ctypes.data,
                                            self.ice_seat.ctypes.data, self.n)
        elif _native is None:
            self.handle = dll.batch_start(CODE, seeds.ctypes.data, self.n)
        if not self.handle:
            raise RuntimeError('could not initialize v2 arena')

    def _handle(self):
        if not self.handle:
            raise RuntimeError('arena is closed')
        return self.handle

    def observe(self):
        count = _observe(self._handle(), *self.args)
        if count < 0:
            raise RuntimeError(f'engine mismatch or turn limit {count}')
        return count

    def advance(self, actions):
        act = np.ascontiguousarray(actions)
        if act.shape != (self.n,) or (act.size and act.dtype.kind not in 'iu'):
            raise ValueError('expected one action per row')
        if act.dtype.itemsize > 4 and act.size and (act.min() < -(1 << 31) or act.max() >= (1 << 31)):
            raise ValueError('action outside integer range')
        act = act.astype(np.int32, copy=False)
        code = dll.advance(self._handle(), act.ctypes.data)
        if code:
            raise RuntimeError(f'illegal move at row {-code - 1}')

    def replay(self, prefixes):
        """Play a variable-length prefix per fresh row in a single native call."""
        if len(prefixes) != self.n:
            raise ValueError('expected one action prefix per row')
        sizes = np.fromiter(map(len, prefixes), dtype=np.int64, count=self.n)
        if np.any(sizes > 511):
            raise ValueError('prefixes may have at most 511 actions')
        if sizes.sum():
            flat = np.concatenate([np.asarray(p) for p in prefixes if len(p)])
            if flat.ndim != 1 or flat.dtype.kind not in 'iu' or flat.min() < 0 or flat.max() >= 122:
                raise ValueError('prefixes must contain integer action IDs in [0,121]')
            flat = np.ascontiguousarray(flat, dtype=np.int32)
        else:
            flat = np.empty(0, dtype=np.int32)
        code = dll.replay(self._handle(), sizes.ctypes.data, flat.ctypes.data)
        if code:
            raise ValueError(f'invalid prefix or non-fresh game at row {-code - 1}')

    def _indices(self, indices):
        ix = np.ascontiguousarray(indices)
        if ix.ndim != 1 or (len(ix) and (ix.dtype.kind not in 'iu' or ix.min() < 0 or ix.max() >= self.n)):
            raise IndexError('invalid game indices')
        return ix.astype(np.int32, copy=False)

    def candidates(self, indices):
        ix = self._indices(indices)
        out = np.zeros((len(ix), 24), np.int32)
        for j, i in enumerate(ix):
            if dll.extras(self._handle(), int(i), out[j].ctypes.data):
                raise ValueError('expected an action prompt')
        return out

    def fork(self, indices, seeds=None, device='cpu'):
        """Training-only clones. Zero seeds preserve the engine random stream."""
        if self.truth is None:
            raise RuntimeError('exact forks require a training arena')
        ix = self._indices(indices)
        if seeds is None or (np.isscalar(seeds) and seeds == 0):
            seeds = np.zeros(len(ix), np.uint32)
        else:
            seeds = _seeds(seeds)
        if len(ix) != len(seeds):
            raise ValueError('expected one seed per index')
        h = dll.fork_exact(self._handle(), ix.ctypes.data, seeds.ctypes.data, len(ix))
        if not h:
            raise RuntimeError('exact fork failed')
        return Arena(seeds, device=device, train=True, _native=h,
                     ice_seat=self.ice_seat[ix] if ICE_LYNEY else None)

    def branch(self, indices, seeds, device='cpu', targets=None, *, train=True):
        """Sample action-phase hypotheses with only public history for the opponent."""
        ix, seeds = self._indices(indices), _seeds(seeds)
        if len(ix) != len(seeds):
            raise ValueError('expected one seed per index')
        labels = None
        if targets is not None:
            labels = np.ascontiguousarray(targets, dtype=np.int32)
            if labels.shape != (len(ix), 26):
                raise ValueError('expected [len(indices),26] targets')
        h = dll.branch(self._handle(), ix.ctypes.data, seeds.ctypes.data, len(ix),
                       None if labels is None else labels.ctypes.data)
        if not h:
            raise ValueError('inconsistent root or legal actions in sampled worlds')
        return Arena(seeds, device=device, train=train, _native=h,
                     ice_seat=self.ice_seat[ix] if ICE_LYNEY else None)

    def __enter__(self):
        return self

    def close(self):
        if getattr(self, 'handle', None):
            dll.release(self.handle)
            self.handle = None

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()
