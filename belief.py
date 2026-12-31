"""Conditional likelihood of ordered hands and sorted dice in the fixed mirror.

Only the six observer tensors enter encode(). Supply hidden tokens exclusively
as training targets or as hypotheses from independently reconstructed worlds.
The likelihood conditions on the public lengths, so zero padding has no cost.
"""
import torch
from torch import nn
from torch.nn import functional as F


class _CausalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, d // 32, 32).permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class Belief(nn.Module):
    """Independent autoregressive model. Lower forward()/score() means more likely.

    truth: [B,26] or [B,K,26] for K hypotheses sharing each root observation.
    Returns FP32 mean NLL [B] or [B,K]. log_prob() returns the joint log mass
    instead. Compare hypotheses of equal, publicly consistent lengths only.
    """
    def __init__(self, *, d=96, hidden=128, layers=2, context_dim=0):
        super().__init__()
        self.context_dim = context_dim
        self.entity = nn.Embedding(5400, 16, padding_idx=0)
        self.context = nn.Sequential(
            nn.Linear(2448 + 122 + 30 + (96 + 24 + 30) * 16 + context_dim, hidden),
            nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, d),
        )
        self.previous = nn.Linear(16, d, bias=False)
        self.die_embed = nn.Embedding(9, 16, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 26, d) * 0.15)
        self.blocks = nn.Sequential(*(_CausalBlock(d) for _ in range(layers)), nn.LayerNorm(d))
        # Thirty deck slots and a generated-card channel. The latter factors
        # dense IDs 200..5399 into 80 groups of 65 to avoid a full vocab softmax.
        self.cards = nn.Linear(d, 31 + 80 + 65)
        self.dice = nn.Linear(d, 8)
        self.register_buffer("lanes", torch.arange(1, 9), persistent=False)

    def encode(self, obs, ids, eq, mask, deck, played, context=None):
        emb = self.entity(torch.cat((ids, eq, deck), 1)).flatten(1)
        inputs = torch.cat((obs, mask, played, emb), 1)
        if self.context_dim:
            if context is None or context.shape != (len(obs), self.context_dim):
                raise ValueError("Missing actor context")
            inputs = torch.cat((inputs, context.detach().float()), 1)
        return self.context(inputs.to(self.context[0].weight.dtype))

    def _decode(self, context, hand, dice):
        # Shift before causal attention. Die 1 can condition on the whole hand.
        prev = torch.cat((self.entity(hand), self.die_embed(dice[:, :-1])), 1)
        x = self.previous(F.pad(prev, (0, 0, 1, 0)))
        x = x + self.pos.to(x.dtype) + context[:, None, :]
        return self.blocks(x)

    def _token_logp(self, context, deck, played, truth):
        hand, dice = truth.long().split((10, 16), 1)
        h = self._decode(context, hand, dice)
        base, high, low = self.cards(h[:, :10]).float().split((31, 80, 65), -1)

        # Each sorted run of identical cards is one outcome, weighted by the
        # copies left after public plays and the *strictly preceding* tokens.
        same = deck[:, 1:] == deck[:, :-1]
        first = ~F.pad(same, (1, 0))
        copies = 1 + F.pad(same, (0, 1)).float()  # at most two copies in this deck
        match = hand[:, :, None] == deck[:, None, :]
        used = F.pad(match[:, :-1].float().cumsum(1), (0, 0, 1, 0))
        left = (copies - played.float())[:, None, :] - used
        allowed = first[:, None, :] & (deck[:, None, :] != 0) & (left > 0)
        direct = (base[:, :, :30] + left.clamp_min(1).log()).masked_fill(~allowed, -1e9)
        lp = F.log_softmax(torch.cat((direct, base[:, :, 30:]), -1), -1)
        # Only one slot is eligible for each ID, even when the deck has two.
        from_deck = lp[:, :, :30].masked_fill(~match, -1e9).amax(-1)
        code = (hand - 200).clamp_min(0)
        generated = (lp[:, :, 30]
                     + F.log_softmax(high, -1).gather(-1, (code // 65).unsqueeze(-1)).squeeze(-1)
                     + F.log_softmax(low, -1).gather(-1, (code % 65).unsqueeze(-1)).squeeze(-1))
        hand_lp = torch.logaddexp(from_deck, generated)

        # Nondecreasing lanes give one representation per dice multiset.
        lower = F.pad(dice[:, :-1], (1, 0))
        logits = self.dice(h[:, 10:]).float().masked_fill(self.lanes < lower.unsqueeze(-1), -1e9)
        index = (dice - 1).clamp_min(0).unsqueeze(-1)
        dice_lp = F.log_softmax(logits, -1).gather(-1, index).squeeze(-1)
        return torch.cat((hand_lp, dice_lp), 1).masked_fill(truth == 0, 0.0)

    def log_prob(self, obs, ids, eq, mask, deck, played, truth, context=None):
        """Joint conditional log probability. This does not correct proposal bias."""
        if truth.ndim not in (2, 3) or truth.shape[0] != obs.shape[0] or truth.shape[-1] != 26:
            raise ValueError("Expected truth [B,26] or [B,K,26] matching the observation batch")
        ctx = self.encode(obs, ids, eq, mask, deck, played, context)
        if truth.ndim == 3:
            k = truth.shape[1]
            ctx, deck, played = (t.repeat_interleave(k, dim=0) for t in (ctx, deck, played))
        lp = self._token_logp(ctx, deck, played, truth.reshape(-1, 26))
        return lp.sum(-1).reshape(truth.shape[:-1])

    def forward(self, obs, ids, eq, mask, deck, played, truth, context=None):
        joint = self.log_prob(obs, ids, eq, mask, deck, played, truth, context)
        return -joint / truth.ne(0).sum(-1).clamp_min(1)

    score = forward

    @torch.no_grad()
    def sample(self, obs, ids, eq, mask, deck, played, *, allowed, retained, legend: int, uniforms, excluded=None, context=None):
        """Draw [B,K,26] int32 worlds from the visible root and caller's uniforms.

        allowed contains dense IDs of possible generated cards, zero padded.
        retained is a zero-based reserved hand slot or -1. An impossible world
        returns all zeros. The engine must still check full game consistency.
        """
        b = obs.shape[0]
        if uniforms.ndim != 3 or uniforms.shape[0] != b or uniforms.shape[2] != 26:
            raise ValueError("Expected uniforms [B,K,26] matching the observation batch")
        if allowed.ndim != 2 or allowed.shape[0] != b or retained.shape != (b,):
            raise ValueError("Expected allowed [B,M] and retained [B]")
        k = uniforms.shape[1]
        n = b * k
        coins = uniforms.float().reshape(n, 26)
        hand_len = (obs[:, 18].float() * 10).round().int()
        dice_len = (obs[:, 16].float() * 16).round().int()
        deck = deck.int()
        same = deck[:, 1:] == deck[:, :-1]
        copies = 1 + F.pad(same, (0, 1)).int() - played.int()
        usable = ~F.pad(same, (1, 0)) & (deck >= 200) & (deck < 5400)
        left = copies.masked_fill(~usable, 0).clamp_min(0)
        if excluded is not None:
            left.masked_fill_(deck == excluded, 0)
        keep = retained >= 0
        available = ((deck == legend) & (left > 0)).any(1)
        valid = ((retained == -1) | (keep & (retained < hand_len) & available))
        valid &= (hand_len >= 0) & (hand_len <= 10) & (dice_len >= 0) & (dice_len <= 16)
        # Reserve the Legend before drawing any other slot, even if it is last.
        left.masked_fill_(keep[:, None] & (deck == legend), 0)

        has_extra = allowed.shape[1] != 0
        if has_extra:
            extra = allowed.int().sort(1).values
            unique = ~F.pad(extra[:, 1:] == extra[:, :-1], (1, 0))
            # A generated ID may not restore a spent deck copy.
            unique &= (extra >= 200) & (extra < 5400) & (extra != legend)
            unique &= ~(extra[:, :, None] == deck[:, None, :]).any(2)
            deck = torch.cat((deck, extra.masked_fill(~unique, 0)), 1)
            left = torch.cat((left, unique.int()), 1)
            code = (deck[:, 30:].long() - 200).clamp_min(0)
            hi, lo = (t.repeat_interleave(k, 0) for t in (code // 65, code % 65))

        ctx = self.encode(obs, ids, eq, mask, deck[:, :30], played, context)
        ctx, deck, left, retained, hand_len, dice_len, valid = (
            t.repeat_interleave(k, 0) for t in
            (ctx, deck, left, retained, hand_len, dice_len, valid)
        )
        out = torch.zeros((n, 26), device=obs.device, dtype=torch.int32)
        prev = out[:, 0]
        *layers, norm = self.blocks
        cache = []

        def draw(logits, u):
            # Normalize by the actual accumulated mass. Strict comparison skips
            # leading masked outcomes even for a uniform of exactly zero.
            cdf = logits.softmax(1).cumsum(1)
            return ((cdf / cdf[:, -1:]) <= u[:, None]).sum(1, keepdim=True)

        for i in range(26):
            emb = self.entity(prev) if i <= 10 else self.die_embed(prev)
            x = self.previous(emb) + self.pos[:, i].to(ctx.dtype) + ctx
            # One query per layer. Each cache contains only the causal prefix.
            for j, block in enumerate(layers):
                qkv = block.qkv(block.norm(x)).view(n, 3, -1, 1, 32).transpose(0, 1)
                if i == 0:
                    cache.append(qkv.new_empty((2, n, qkv.size(2), 26, 32)))
                cache[j][:, :, :, i:i+1].copy_(qkv[1:])
                keys, values = cache[j][:, :, :, :i+1].unbind()
                attn = F.scaled_dot_product_attention(qkv[0], keys, values)
                x = x + block.out(attn.reshape(n, -1))
                x = x + block.ff(x)
            h = norm(x)

            if i < 10:
                base, high, low = self.cards(h).float().split((31, 80, 65), 1)
                logits = base[:, :30] + left[:, :30].float().clamp_min(1).log()
                if has_extra:
                    gen = (base[:, 30:] + high.log_softmax(1).gather(1, hi)
                           + low.log_softmax(1).gather(1, lo))
                    logits = torch.cat((logits, gen), 1)
                index = draw(logits.masked_fill(left <= 0, -1e9), coins[:, i])
                forced = retained == i
                valid &= (hand_len <= i) | forced | (left.gather(1, index).squeeze(1) > 0)
                card = torch.where(forced, legend, deck.gather(1, index).squeeze(1))
                prev = torch.where(valid & (i < hand_len), card, 0)
                left -= (deck == prev[:, None]).int()
            else:
                logits = self.dice(h).float()
                if i > 10:
                    logits.masked_fill_(self.lanes < prev[:, None], -1e9)
                lane = draw(logits, coins[:, i]).squeeze(1).int() + 1
                prev = torch.where(i - 10 < dice_len, lane, 0)
            out[:, i] = prev

        return out.masked_fill_(~valid[:, None], 0).view(b, k, 26)
