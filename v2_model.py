"""V2 networks for the Linnea mirror, initialized entirely from scratch.

Each model owns its embeddings, causal event encoder and board Transformer.
Only Critic.forward accepts hidden cards and dice. The actor's context is also
the public input to the belief model.
"""

import torch
from torch import nn
from torch.nn import functional as F


N_ENTITIES = 96
N_EVENTS = 192
RECENT_EVENTS = 96
HISTORY_GROUP = 8
N_ACTIONS = 122
VOCAB_SIZE = 5400
CONTEXT_DIM = 256


def _rows(x, indices):
    return x.gather(1, indices.long().unsqueeze(-1).expand(-1, -1, x.size(-1)))


def _attend(q, k, v, heads, mask=None, causal=False):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    out = F.scaled_dot_product_attention(
        split(q), split(k), split(v), attn_mask=mask, is_causal=causal
    )
    return out.transpose(1, 2).flatten(2)


class _Block(nn.Module):
    def __init__(self, width, head_dim, expansion):
        super().__init__()
        self.heads = width // head_dim
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, expansion * width),
            nn.GELU(approximate="tanh"), nn.Linear(expansion * width, width),
        )

    def forward(self, x, mask=None, causal=False):
        q, k, v = self.qkv(self.norm(x)).chunk(3, -1)
        x = x + self.out(_attend(q, k, v, self.heads, mask, causal))
        return x + self.ff(x)


class _CrossAttention(nn.Module):
    def __init__(self, width, memory_width, head_dim):
        super().__init__()
        self.heads = width // head_dim
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.kv = nn.Linear(memory_width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, memory, mask=None):
        k, v = self.kv(memory).chunk(2, -1)
        return x + self.out(_attend(self.query(x), k, v, self.heads, mask))


class _Fields(nn.Module):
    """Separate embedding ranges for the seven non-ID descriptor fields."""

    def __init__(self, *sizes):
        super().__init__()
        self.table = nn.Embedding(sum(sizes), 8)
        offsets = torch.tensor([0, *sizes[:-1]], dtype=torch.int32).cumsum(0)
        self.register_buffer("offsets", offsets.to(torch.int32), persistent=False)

    def forward(self, x):
        fields = torch.cat((x[:, :, :1], x[:, :, 2:]), dim=-1)
        return self.table(fields + self.offsets).flatten(2)


class _History(nn.Module):
    def __init__(self, emb, width):
        super().__init__()
        # kind, source, target, detail, count, side, round
        self.codes = _Fields(32, 97, 97, 256, 17, 3, 32)
        self.input = nn.Linear(emb + 7 * 8, width)
        # Each channel learns its own ordered temporal filter. A compressed
        # token represents the prefix ending at the last event of its group.
        self.temporal = nn.Parameter(torch.randn(HISTORY_GROUP, width) * HISTORY_GROUP**-0.5)
        length = (N_EVENTS - RECENT_EVENTS) // HISTORY_GROUP + RECENT_EVENTS
        self.position = nn.Parameter(torch.randn(1, length, width) * 0.1)
        self.register_buffer("steps", torch.arange(length), persistent=False)
        self.blocks = nn.ModuleList([_Block(width, 32, 3) for _ in range(2)])

    def forward(self, history, item):
        x = self.input(torch.cat((item, self.codes(history)), dim=-1))
        valid = history[:, :, 0].ne(0)
        early = x[:, :-RECENT_EVENTS] * valid[:, :-RECENT_EVENTS, None]
        groups = early.unflatten(1, (-1, HISTORY_GROUP))
        pooled = (groups * self.temporal.to(x.dtype)).sum(2)
        x = torch.cat((pooled, x[:, -RECENT_EVENTS:]), 1)

        # Move left padding to the right. Valid queries then see only real
        # events with is_causal=True, without a per-example attention mask.
        grouped = valid[:, :-RECENT_EVENTS].unflatten(1, (-1, HISTORY_GROUP)).any(2)
        length = torch.cat((grouped, valid[:, -RECENT_EVENTS:]), 1).sum(1, keepdim=True)
        index = (self.steps + x.size(1) - length) % x.size(1)
        x = _rows(x, index) + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x, causal=True)
        return x, self.steps < length


class _Actions(nn.Module):
    """Score all descriptors with small queries into the contextual board."""

    def __init__(self, emb, width, board, action):
        super().__init__()
        # kind, source, target, detail, count, element, flags
        self.codes = _Fields(32, 97, 97, 256, 17, 9, 256)
        bits = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
        self.register_buffer("bits", bits.float(), persistent=False)
        self.pointer = nn.Linear(width, 32, bias=False)
        self.input = nn.Linear(emb + 7 * 8 + 8 + 8 + 8 + 3 * 32, action)
        self.condition = nn.Linear(CONTEXT_DIM + 1, action)
        self.match = _CrossAttention(action, board, 32)
        self.readout = nn.Sequential(nn.LayerNorm(action), nn.Linear(action, action), nn.SiLU())

    def forward(self, actions, item, entities, dice, board, context, value):
        kind, _, source, target, detail, _, _, flags = actions.unbind(-1)
        pointer = self.pointer(entities)
        # Index 0 means absent. Index 1 is the first character.
        refs = F.pad(pointer, (0, 0, 1, 0))
        src, dst = _rows(refs, torch.cat((source, target), 1)).chunk(2, 1)

        # Ground each exchange in the specific cards being returned and
        # each reroll in the count of dice of each affected element.
        bits = F.embedding(detail, self.bits)
        returned = torch.bmm(bits[:, :, :5] * (kind == 7).unsqueeze(-1), pointer[:, 6:11])
        rerolled = bits * (kind == 8).unsqueeze(-1) * dice.unsqueeze(1)
        desc = torch.cat((item, self.codes(actions), bits, F.embedding(flags, self.bits),
                          rerolled, src, dst, returned), dim=-1)
        x = self.input(desc)
        # The policy cannot backpropagate through the scalar value prediction.
        state = self.condition(torch.cat((context, value.detach().tanh().unsqueeze(-1)), 1))
        return self.readout(self.match(x + state.unsqueeze(1), board))


class _Model(nn.Module):
    def __init__(self, emb, width, board, depth, expansion, action):
        super().__init__()
        self.identity = nn.Embedding(VOCAB_SIZE, emb, padding_idx=0)
        self.entity = nn.Linear(24 + emb, width)
        self.equipment = nn.Linear(4 * emb, width, bias=False)
        self.position = nn.Parameter(torch.randn(1, N_ENTITIES, width) * 0.1)
        # The engine reserves the empty register slot 31. Keep it available
        # even in an entirely empty row of a static inference batch.
        self.register_buffer("register", torch.arange(N_ENTITIES) == 31, persistent=False)
        self.entity_block = _Block(width, 32, 3)
        self.history = _History(emb, width)
        self.memory_norm = nn.LayerNorm(width)
        self.global_state = nn.Sequential(
            nn.Linear(144 + N_ACTIONS + 30 + 2 * emb, board),
            nn.LayerNorm(board), nn.SiLU(), nn.Linear(board, board),
        )
        # Expensive layers operate on 24 queries. Keep each of the six
        # characters, ten hand slots and five skills as a separate query.
        self.core = nn.Linear(width, board)
        self.queries = nn.Parameter(torch.randn(1, 24, board) * 0.1)
        self.read_memory = _CrossAttention(board, width, 64)
        self.blocks = nn.Sequential(
            *[_Block(board, 64, expansion) for _ in range(depth)], nn.LayerNorm(board)
        )
        self.context = nn.Sequential(nn.Linear(2 * board, CONTEXT_DIM), nn.LayerNorm(CONTEXT_DIM))
        self.value = nn.Sequential(nn.Linear(CONTEXT_DIM, 128), nn.SiLU(), nn.Linear(128, 1))
        self.actions = _Actions(emb, width, board, action)
        self.q = nn.Linear(action, 1)

    def _encode(self, obs, ids, eq, mask, deck, played, history, actions, private=None):
        all_ids = torch.cat((ids, eq, deck, history[:, :, 1], actions[:, :, 1]), 1)
        entities, gear, cards, events, items = self.identity(all_ids).split(
            (N_ENTITIES, 24, 30, N_EVENTS, N_ACTIONS), dim=1
        )
        features = obs[:, 144:].reshape(-1, N_ENTITIES, 24)
        visible = features[:, :, 0].ne(0) | self.register
        x = self.entity(torch.cat((features, entities), dim=-1))
        equip = self.equipment(gear.reshape(-1, 6, gear.size(-1) * 4))
        x = torch.cat((x[:, :6] + equip, x[:, 6:]), 1) + self.position.to(x.dtype)
        if private is not None:
            x = torch.cat((x, private[0]), 1)
            visible = torch.cat((visible, private[1]), 1)
        x = self.entity_block(x, visible[:, None, None, :])
        x = x * visible.unsqueeze(-1)

        past, valid = self.history(history, events)
        memory = self.memory_norm(torch.cat((x, past), 1))
        valid = torch.cat((visible, valid), 1)
        seen = (cards * played.unsqueeze(-1)).sum(1) * 0.2
        global_state = self.global_state(
            torch.cat((obs[:, :144], mask, played, cards.mean(1), seen), dim=1)
        )
        core = self.core(x[:, :21])
        queries = self.queries.to(core.dtype)
        board = torch.cat((global_state.unsqueeze(1), core), 1) + queries[:, :22]
        board = torch.cat((board, queries[:, 22:].expand(obs.size(0), -1, -1)), 1)
        board = self.blocks(self.read_memory(board, memory, valid[:, None, None, :]))
        context = self.context(torch.cat((board[:, 0], board[:, 1:].mean(1)), 1)).float()
        value = self.value(context).float().squeeze(-1)
        action = self.actions(actions, items, x[:, :N_ENTITIES], obs[:, 7:15], board, context, value)
        return action, value, self.q(action).float().squeeze(-1), context


class Actor(_Model):
    """Public policy log probabilities, win logit, per-action Q logits and context."""

    def __init__(self):
        super().__init__(emb=64, width=128, board=320, depth=5, expansion=4, action=96)
        self.policy = nn.Linear(96, 1)

    def forward(self, obs, ids, eq, mask, deck, played, history, actions):
        action, value, q, context = self._encode(obs, ids, eq, mask, deck, played, history, actions)
        logits = self.policy(action).float().squeeze(-1)
        illegal = mask == 0
        lp = F.log_softmax(logits.masked_fill(illegal, -1e9), dim=1)
        return lp.masked_fill(illegal, -1e9), value, q, context


class Critic(_Model):
    """Independent training critic with current opponent hand and dice only."""

    def __init__(self):
        super().__init__(emb=48, width=96, board=192, depth=4, expansion=3, action=64)
        self.hand = nn.Linear(48, 96)
        self.dice = nn.Linear(8, 96)
        self.private_position = nn.Parameter(torch.randn(1, 11, 96) * 0.1)
        self.register_buffer("lanes", torch.arange(1, 9, dtype=torch.int32), persistent=False)

    def forward(self, obs, ids, eq, mask, deck, played, history, actions, truth):
        hand = self.hand(self.identity(truth[:, :10]))
        counts = (truth[:, 10:, None] == self.lanes).sum(1).to(hand.dtype)
        dice = self.dice(counts * 0.125).unsqueeze(1)
        tokens = torch.cat((hand, dice), 1) + self.private_position.to(hand.dtype)
        present = F.pad(truth[:, :10].ne(0), (0, 1), value=True)
        _, value, q, _ = self._encode(
            obs, ids, eq, mask, deck, played, history, actions, (tokens, present)
        )
        return value, q
