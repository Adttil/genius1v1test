//! Samples fixed-deck worlds using an independent caller seed.
//! `sample` replays the opening. `later` reconstructs an ordinary action prompt.

use std::sync::LazyLock;

use retaim_core::{
    REGISTRY_V2 as REG,
    action::Action,
    deck_pool::{DeckPool, OwnedDeckSpec},
    rng::MinStdRng,
    v2::{
        game::GameV2,
        state::{GameConfigV2, OppPublicTracker, PlayerStateV2, WaitingV2},
        types::PhaseKind,
    },
};

#[cfg(ice)]
use retaim_core::v2::types::tag_bit;

#[cfg(ice)]
fn deck_defs(p: &PlayerStateV2) -> Option<[u16; 30]> {
    let mut ids: [u16; 30] = p.initial_pile_defs.as_slice().try_into().ok()?;
    ids.sort_unstable();
    Some(ids)
}

#[cfg(ice)]
pub fn tagged(p: &PlayerStateV2, tag: u128) -> Option<u16> {
    p.initial_pile_defs.iter().copied().find(|&id| REG.entities[id as usize].tags & tag != 0)
}

#[cfg(ice)]
static ICE_DECKS: LazyLock<Option<DeckPool>> = LazyLock::new(|| {
    DeckPool::from_toml_str(&REG, "ice", include_str!("../assets/ice.toml")).ok()
});

#[cfg(ice)]
fn initial_deck(p: &PlayerStateV2) -> Option<&'static OwnedDeckSpec> {
    ICE_DECKS.as_ref()?.decks.iter().find(|deck| deck.characters == p.initial_char_ids)
}

#[cfg(not(ice))]
const LEGEND: u32 = 330012;
const BLESSING: u32 = 331007;
const RANDOM_TRIES: usize = 64;

#[cfg(not(ice))]
static DECK: LazyLock<Option<OwnedDeckSpec>> = LazyLock::new(|| {
    let mut pool = DeckPool::from_toml_str(
        &REG, "linnea", include_str!("../assets/linnea.toml"),
    ).ok()?;
    (pool.decks.len() == 1).then(|| pool.decks.remove(0))
});

// The number of cards returned and whether slot zero was kept are public.
// In this deck the single Arcane Legend always occupies the first slot.
fn mulligan(t: &OppPublicTracker, side: usize, rng: &mut MinStdRng) -> Option<u8> {
    let returned = t.init_mulligan_count[side];
    let first = match t.init_slot0_slot[side] {
        0 => 0,
        u8::MAX => 1,
        _ => return None,
    };
    let mut slots = [1, 2, 3, 4];
    rng.shuffle(&mut slots);
    let n = returned.checked_sub(first)? as usize;
    Some(slots.get(..n)?.iter().fold(first, |m, i| m | (1 << i)))
}

// Construct a plausible initial shuffle that replays to our known hand in its
// actual slot order. No card in the real pile or real initial shuffle is read.
fn our_opening(
    deck: &OwnedDeckSpec, me: &PlayerStateV2, mask: u8, rng: &mut MinStdRng,
) -> Option<[u32; 30]> {
    #[cfg(ice)]
    let (legend, blessing) = (
        REG.entities[tagged(me, tag_bit::LEGEND)? as usize].official_id,
        REG.entities[tagged(me, tag_bit::BLESSING)? as usize].official_id,
    );
    #[cfg(not(ice))]
    let (legend, blessing) = (LEGEND, BLESSING);
    let mut hand = Vec::with_capacity(5);
    for c in me.hands.iter() {
        hand.push(REG.entities.get(c.def_idx as usize)?.official_id);
    }
    // At action-phase entry the Blessing plays itself from the hand or pile.
    if hand.len() == 4 {
        let first = usize::from(mask & 1 == 0);
        hand.insert(first + rng.next_bound(5 - first), blessing);
    }
    if hand.len() != 5 || (mask & 1 == 0) != (hand[0] == legend) {
        return None;
    }
    let mut rest = deck.cards.to_vec();
    for id in &hand {
        let pos = rest.iter().position(|v| v == id)?;
        rest.swap_remove(pos);
    }
    rng.shuffle(&mut rest);

    let kept = 5 - mask.count_ones() as usize;
    let replacements = &hand[kept..];
    let mut initial = [0u32; 30];
    let mut retained = hand[..kept].iter();
    for (i, card) in initial[..5].iter_mut().enumerate() {
        *card = if mask & (1 << i) == 0 {
            *retained.next()?
        } else {
            // perform_switch_hands skips all returned definitions on redraw.
            let pos = rest.iter().position(|v| {
                if i == 0 { *v == legend } else { !replacements.contains(v) }
            })?;
            rest.swap_remove(pos)
        };
    }
    initial[5..5 + replacements.len()].copy_from_slice(replacements);
    initial[5 + replacements.len()..].copy_from_slice(&rest);
    Some(initial)
}

/// Rebuild the game through the engine so instance IDs, card variables,
/// passive skills, dice conversions and public trackers are internally consistent.
/// Uses a simple opening prior for the opponent's mulligan and reroll.
pub fn sample(g: &GameV2, seed: u32) -> Option<GameV2> {
    let s = &g.state;
    #[cfg(ice)]
    let (deck, other) = (initial_deck(&s.players[0])?, initial_deck(&s.players[1])?);
    #[cfg(not(ice))]
    let (deck, other) = (DECK.as_ref()?, DECK.as_ref()?);
    #[cfg(ice)]
    let (other_legend, other_blessing) = (
        REG.entities[tagged(&s.players[1], tag_bit::LEGEND)? as usize].official_id,
        REG.entities[tagged(&s.players[1], tag_bit::BLESSING)? as usize].official_id,
    );
    #[cfg(not(ice))]
    let (other_legend, other_blessing) = (LEGEND, BLESSING);
    if s.round != 1 || s.phase != PhaseKind::Action
        || s.waiting != (WaitingV2::Action { who: 0 }) || s.current_turn != 0
        || s.step_count != 0 || !g.history.as_slice().is_empty()
        || s.config.initial_hands_count != 5 || s.opp_pub.tuned_count != [0, 0]
        || s.players[0].initial_char_ids != deck.characters || s.players[1].initial_char_ids != other.characters
    {
        return None;
    }
    let me = &s.players[0];
    let opp = &s.players[1];
    let slots = [me.active_slot()? as u8, opp.active_slot()? as u8];
    // Only the public count distinguishes a Blessing drawn in the opponent's
    // five from a Blessing that left their pile when the action phase began.
    let public_pile_len = opp.pile.len();
    if !matches!(public_pile_len, 24 | 25) {
        return None;
    }
    let mut rng = MinStdRng::new(seed.wrapping_add(1));
    let my_mask = mulligan(&s.opp_pub, 0, &mut rng)?;
    let my_order = our_opening(deck, me, my_mask, &mut rng)?;
    let config = GameConfigV2 { no_shuffle: true, ..s.config };

    for attempt in 0..=RANDOM_TRIES {
        let opp_mask = mulligan(&s.opp_pub, 1, &mut rng)?;
        let mut opp_order = other.cards;
        rng.shuffle(&mut opp_order);
        if attempt == RANDOM_TRIES {
            // Bound latency even when repeated proposals miss the public count.
            // Place the Blessing in a kept slot, first redraw or deep in the pile.
            let legend = opp_order.iter().position(|&id| id == other_legend)?;
            opp_order.swap(0, legend);
            let blessing = opp_order.iter().position(|&id| id == other_blessing)?;
            let target = if public_pile_len == 25 {
                (1..5).find(|i| opp_mask & (1 << i) == 0).unwrap_or(5)
            } else {
                29
            };
            opp_order.swap(target, blessing);
        }
        let opp_preset = 1 + rng.next_bound(2) as u8;
        let mut w = GameV2::new_game(
            &REG, deck.characters, &my_order, other.characters, &opp_order,
            config, rng.next_u32(),
        ).ok()?;
        w.state.config = s.config;
        for mask in [my_mask, opp_mask] {
            w.step_rl(&REG, Action::SwitchHands(mask));
        }
        let sampled_hand = &w.state.players[1].hands;
        let has_blessing = sampled_hand.iter().any(|c| {
            REG.entities[c.def_idx as usize].official_id == other_blessing
        });
        if has_blessing != (public_pile_len == 25) {
            continue;
        }

        for slot in slots {
            w.step_rl(&REG, Action::ChooseActive(slot));
        }
        // Preset 0 keeps all. For the opponent sample keeping either active
        // or team elements and always keep Omni. Blessing then converts dice.
        w.step_rl(&REG, Action::RerollPreset(0));
        w.step_rl(&REG, Action::RerollPreset(opp_preset));
        let us = &mut w.state.players[0];
        if w.state.waiting != s.waiting || w.state.opp_pub != s.opp_pub
            || w.state.round != 1 || us.dice.total() != me.dice.total()
            || !us.hands.iter().map(|c| c.def_idx).eq(me.hands.iter().map(|c| c.def_idx))
        {
            return None;
        }
        us.dice = me.dice;
        return Some(w);
    }
    None
}

use retaim_core::v2::{
    primitives::compute_inserted_vars,
    rl::{history_kind, HistoryEntry},
    state::{CardInst, DicePoolV2, GameStateV2, RngV2, MAX_HANDS},
    types::{DiceKind, EntryStatusKind},
};

// Expose the board, never inactive storage, hand/pile listeners, the discard
// buffer (contains private tuning IDs), die faces, or the allocator cursor.
fn board(p: &PlayerStateV2) -> PlayerStateV2 {
    let mut out = PlayerStateV2 {
        who: p.who,
        active_char_uid: p.active_char_uid,
        declared_end: p.declared_end,
        has_defeated: p.has_defeated,
        can_charged: p.can_charged,
        plunging: p.plunging,
        legend_used: p.legend_used,
        skip_next_turn: p.skip_next_turn,
        defeated_switching: p.defeated_switching,
        initial_char_ids: p.initial_char_ids,
        ..Default::default()
    };
    for (src, dst) in p.characters.iter().zip(&mut out.characters) {
        src.copy_active_into(dst);
    }
    p.combat_statuses.copy_active_into(&mut out.combat_statuses);
    p.summons.copy_active_into(&mut out.summons);
    p.supports.copy_active_into(&mut out.supports);
    p.round_skill_log.copy_active_into(&mut out.round_skill_log);
    out
}

fn board_max_id(p: &PlayerStateV2) -> u16 {
    p.characters.iter().map(|c| c.uid)
        .chain(p.characters.iter().flat_map(|c| c.entities.iter().map(|e| e.uid)))
        .chain(p.combat_statuses.iter().map(|e| e.uid))
        .chain(p.summons.iter().map(|e| e.uid))
        .chain(p.supports.iter().map(|e| e.uid))
        .map(|uid| uid.0).max().unwrap_or(0)
}

#[cfg(not(ice))]
static DEFS: LazyLock<Option<[u16; 30]>> = LazyLock::new(|| {
    let mut ids = [0; 30];
    for (id, &official) in ids.iter_mut().zip(&DECK.as_ref()?.cards) {
        *id = REG.find_entity(official)?;
    }
    ids.sort_unstable();
    Some(ids)
});

fn take(pool: &mut Vec<u16>, id: u16) -> Option<()> {
    let pos = pool.iter().position(|&x| x == id)?;
    pool.swap_remove(pos);
    Some(())
}

fn remaining(defs: &[u16; 30], counts: &[u8; 30], opponent: bool) -> Option<Vec<u16>> {
    let mut pool = defs.to_vec();
    #[cfg(not(ice))]
    take(&mut pool, REG.find_entity(BLESSING)?)?;
    #[cfg(ice)]
    {
        let id = defs.iter().copied().find(|&d| REG.entities[d as usize].tags & tag_bit::BLESSING != 0)?;
        take(&mut pool, id)?;
    }
    for (i, &n) in counts.iter().enumerate() {
        if n == 0 { continue; }
        if i > 0 && defs[i - 1] == defs[i] { return None; }
        let id = REG.entities[defs[i] as usize].official_id;
        // These effects can attach modifiers to hidden cards or create a
        // random item. Reject from public plays, never inspect hidden attachments.
        if matches!(id, 331721 | 332060) || (opponent && id == 332065) {
            return None;
        }
        for _ in 0..n {
            take(&mut pool, defs[i])?;
        }
    }
    Some(pool)
}

fn make_card(s: &mut GameStateV2, who: usize, def_idx: u16, hand: bool) -> CardInst {
    let ed = &REG.entities[def_idx as usize];
    let mut vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
    // Card 332051 tracks disposed summons and supports on entering the hand.
    if hand && ed.official_id == 332051 {
        let (supports, summons) = s.extensions.disposed_support_and_summons[who];
        vars[0] = i32::from(summons.min(4));
        vars[1] = i32::from(supports.min(4));
    }
    CardInst {
        uid: s.alloc_uid(),
        def_idx,
        entry_status: EntryStatusKind::Settled,
        vars,
        ..Default::default()
    }
}

// A heuristic distribution given the public die count. Model keeping useful
// elements and Omni on reroll, plus the deterministic pairs from the Blessing.
fn dice_prior(p: &PlayerStateV2, n: u8, omni: bool, rng: &mut MinStdRng) -> DicePoolV2 {
    let mut dice = DicePoolV2::EMPTY;
    if omni {
        dice.add(DiceKind::OmniOrAligned, n);
        return dice;
    }
    let useful = p.useful_elem_mask(&REG);
    let blessing = p.supports.iter().any(|c| REG.entities[c.def_idx as usize].official_id == BLESSING);
    #[cfg(ice)]
    let ice = p.supports.iter().any(|c| REG.entities[c.def_idx as usize].official_id == 331008);
    #[cfg(not(ice))]
    let ice = false;
    let mut rolls = [DiceKind::Void; 16];
    let slots = &mut rolls[..usize::from(n.max(8))];
    for (i, die) in slots.iter_mut().enumerate() {
        if ice && i < 4 {
            *die = if i < 2 { DiceKind::Cryo } else { DiceKind::Dendro };
        } else if blessing && i < 4 {
            *die = if i < 2 { DiceKind::Geo } else { DiceKind::Pyro };
        } else {
            let mut d = 1 + rng.next_bound(8) as u8;
            if d != 8 && useful & (1 << d) == 0 {
                d = 1 + rng.next_bound(8) as u8;
            }
            *die = DiceKind::from_u8(d);
        }
    }
    rng.shuffle(slots);
    for &d in &slots[..usize::from(n)] { dice.add(d, 1); }
    dice
}

// Linnea's skill creates 116143 or upgrades a retained copy to 116144.
// Recover its identity only from complete public action history. A later
// tuning, a talent trigger, or a missing entry makes this inference ambiguous.
fn linnea_cards(g: &GameV2, opp: usize, expected: usize) -> Option<Vec<(u16, u8)>> {
    if expected == 0 {
        return Some(Vec::new());
    }
    if g.history.as_slice().len() != usize::from(g.state.step_count) {
        return None;
    }
    let basic = REG.find_entity(116143)?;
    let upgraded = REG.find_entity(116144)?;
    let talent = REG.find_entity(216141)?;
    let mut extra: Vec<(u16, u8)> = Vec::new();
    for h in g.history.as_slice().iter().rev().filter(|h| h.actor as usize == opp) {
        match h.kind {
            history_kind::USE_SKILL if REG.skills.get(h.def_idx as usize)?.official_id == 16142 => {
                if let Some(card) = extra.iter_mut().find(|c| c.0 == basic) {
                    card.0 = upgraded;
                } else {
                    extra.push((basic, h.round));
                }
            }
            history_kind::PLAY_CARD if h.def_idx == talent => return None,
            history_kind::PLAY_CARD if h.def_idx == basic || h.def_idx == upgraded => {
                let index = extra.iter().position(|c| c.0 == h.def_idx)?;
                extra.remove(index);
            }
            history_kind::ELEMENTAL_TUNING if !extra.is_empty() => return None,
            _ => {}
        }
    }
    (extra.len() == expected).then_some(extra)
}

/// Ordinary action only. Counts index the fixed sorted deck, using the first
/// occurrence of each definition. `mine` includes our plays and tunings;
/// `played` contains only public plays by the other player. Neither includes
/// the automatically played Blessing. Unsupported observations return None.
pub fn later(g: &GameV2, played: &[u8; 30], mine: &[u8; 30], seed: u32) -> Option<GameV2> {
    let real = &g.state;
    let WaitingV2::Action { who } = real.waiting else { return None; };
    #[cfg(not(ice))]
    {
        let deck = DECK.as_ref()?;
        if real.players.iter().any(|p| p.initial_char_ids != deck.characters) { return None; }
    }
    if who > 1 || real.current_turn != who || real.phase != PhaseKind::Action
        || real.round == 0 || !g.stack.is_empty() || g.stack.pending_request.is_some()
        // The Legend can put generated cards on either side's pile bottom.
        // A count check alone cannot identify subsequent draws or overdraws.
        || real.players.iter().any(|p| p.legend_used)
    {
        return None;
    }
    let me = who as usize;
    let opp = me ^ 1;
    let us = &real.players[me];
    let them = &real.players[opp];
    #[cfg(ice)]
    let (ours, defs) = (&deck_defs(us)?, &deck_defs(them)?);
    #[cfg(not(ice))]
    let (ours, defs) = (DEFS.as_ref()?, DEFS.as_ref()?);
    let mut rng = MinStdRng::new(seed.wrapping_add(1));
    let mut my_pool = remaining(ours, mine, false)?;
    let mut pool = remaining(defs, played, true)?;
    let tuned = usize::from(real.opp_pub.tuned_count[opp]);
    let n = them.hands.len();
    let extra_count = (n + them.pile.len() + tuned).checked_sub(pool.len())?;
    let generated = linnea_cards(g, opp, extra_count)?;
    if my_pool.len() != us.hands.iter().filter(|c| !c.not_initial).count() + us.pile.len()
        || them.hands.iter().any(|c| c.is_revealed)
        || them.dice.total() > 16
    {
        return None;
    }

    let mut s=public_board(g,me,defs);
    s.players[opp].dice = dice_prior(&s.players[opp], them.dice.total(), real.config.always_omni, &mut rng);
    for c in us.hands.iter() {
        if c.not_initial {
            if !matches!(REG.entities.get(c.def_idx as usize)?.official_id, 116143 | 116144 | 116146 | 116147 | 116149) {
                return None;
            }
        } else {
            take(&mut my_pool, c.def_idx)?;
        }
        copy_hand_card(&mut s,me,us,c);
    }
    // Opening slot zero is a known Legend while retained. If it disappeared
    // and was not publicly played, assign it only to a plausible hidden zone.
    #[cfg(not(ice))]
    let legend = REG.find_entity(LEGEND)?;
    #[cfg(ice)]
    let legend = tagged(them, tag_bit::LEGEND)?;
    let retained = usize::from(s.opp_pub.init_slot0_slot[opp]);
    let mut hand = [None; MAX_HANDS];
    if n > hand.len() { return None; }
    for (id, round) in generated.into_iter().rev() {
        let slot = (0..n).rev().find(|&i| {
            hand[i].is_none() && s.opp_pub.hand_entered_round[opp][i] == round
        })?;
        hand[slot] = Some(id);
    }
    rng.shuffle(&mut pool);
    if retained < n {
        take(&mut pool, legend)?;
        hand[retained] = Some(legend);
    } else if pool.contains(&legend) {
        let mut possible = Vec::new();
        if s.opp_pub.init_mulligan_count[opp] != 0 {
            possible.extend((0..n).filter(|&i| {
                hand[i].is_none() && s.opp_pub.hand_entered_round[opp][i] > 0
            }));
            possible.extend(n..n + them.pile.len());
        }
        possible.extend(n + them.pile.len()..n + them.pile.len() + tuned);
        if possible.is_empty() { return None; }
        let pos = possible[rng.next_bound(possible.len())];
        take(&mut pool, legend)?;
        if pos < n { hand[pos] = Some(legend); }
        else { pool.insert(pos - extra_count, legend); }
    }
    let mut cards = pool.into_iter();
    for chosen in &hand[..n] {
        let def = match chosen { Some(id) => *id, None => cards.next()? };
        let mut card = make_card(&mut s, opp, def, true);
        card.not_initial = !defs.contains(&def);
        s.players[opp].hands.push(card);
    }
    rng.shuffle(&mut my_pool);
    for (side, pile) in [(me, my_pool.as_slice()), (opp, cards.as_slice().get(..them.pile.len())?)] {
        for &id in pile {
            let card = make_card(&mut s, side, id, false);
            s.players[side].pile.push(card);
        }
    }
    let mut hidden_tunes = cards.as_slice().get(them.pile.len()..)?.iter();
    complete(g,s,opp,rng,&mut hidden_tunes)
}

fn public_board(g:&GameV2,me:usize,defs:&[u16])->GameStateV2 {
    let real=&g.state;
    let us=&real.players[me]; let who=me as u8; let opp=me^1;
    // Only the active prefixes of public counters and committed actions are
    // observable. Discard any private origin classification of played cards.
    let mut s = GameStateV2 {
        players: [board(&real.players[0]), board(&real.players[1])],
        config: real.config, phase: real.phase, prev_phase: real.prev_phase,
        round: real.round, current_turn: who, round_first_player: real.round_first_player,
        first_end_player: real.first_end_player, public_played_buckets: real.public_played_buckets,
        opp_pub: real.opp_pub, winner: real.winner, waiting: real.waiting,
        step_count: real.step_count, ..Default::default()
    };
    let e = &real.extensions;
    let dst = &mut s.extensions;
    dst.active_mask = e.active_mask;
    dst.lunar_reaction_count = e.lunar_reaction_count;
    dst.techniques_played_count = e.techniques_played_count;
    dst.disposed_support_count = e.disposed_support_count;
    dst.disposed_support_and_summons = e.disposed_support_and_summons;
    dst.lyresong_is_first = e.lyresong_is_first;
    for side in 0..2 {
        e.absorbed[side].copy_active_into(&mut dst.absorbed[side]);
        e.damage_types[side].copy_active_into(&mut dst.damage_types[side]);
        e.card_played[side].copy_active_into(&mut dst.card_played[side]);
    }
    e.non_initial_played[me].copy_active_into(&mut dst.non_initial_played[me]);
    for &id in e.card_played[opp].iter() {
        if !defs.contains(&id) {
            dst.non_initial_played[opp].push(id);
        }
    }
    s.next_uid = board_max_id(&s.players[0]).max(board_max_id(&s.players[1])).max(66);
    #[cfg(not(ice))]
    for p in &mut s.players {
        for &d in defs { p.initial_pile_defs.push(d); }
    }
    #[cfg(ice)]
    for (p, src) in s.players.iter_mut().zip(&real.players) {
        src.initial_pile_defs.copy_active_into(&mut p.initial_pile_defs);
        p.initial_pile_defs.as_mut_slice().sort_unstable();
    }
    s.players[me].dice = us.dice;
    s
}
fn copy_hand_card(s:&mut GameStateV2,me:usize,us:&PlayerStateV2,c:&CardInst) {
        let mut ours = *c;
        ours.uid = s.alloc_uid();
        s.players[me].hands.push(ours);
        for att in us.attachments.iter().filter(|a| a.host_uid == c.uid) {
            let mut a = *att;
            a.host_uid = ours.uid;
            a.uid = s.alloc_uid();
            s.players[me].attachments.push(a);
        }

}
fn complete(g:&GameV2,mut s:GameStateV2,opp:usize,mut rng:MinStdRng,hidden_tunes:&mut std::slice::Iter<u16>)->Option<GameV2> {
    let real=&g.state;
    s.rng = RngV2::new_exact(rng.next_u32());
    let mut w = GameV2::from_shadow_state(&REG, s, real.waiting);
    for e in g.history.as_slice().iter().rev() {
        let def_idx = if e.actor as usize == opp && e.kind == history_kind::ELEMENTAL_TUNING {
            *hidden_tunes.next()?
        } else {
            e.def_idx
        };
        w.history.push_front(HistoryEntry {
            kind: e.kind, actor: e.actor, def_idx, param: e.param,
            dice_spent: e.dice_spent, round: e.round, meta: e.meta,
        });
    }
    Some(w)
}

#[path="latent.rs"] pub mod latent;
