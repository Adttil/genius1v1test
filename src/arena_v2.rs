//! Independent V2 DLL. V9 simulation and actor encoding are unchanged.
//! History is recorded per viewer at transition time. The third log holds
//! only shared events for simulated opponents in hypothetical worlds.
use retaim_core::{
    REGISTRY_V2 as REG,
    action::Action,
    encoder,
    fixed_vec::FixedVec,
    v2::{
        game::{GameV2, LegalActionV2 as Legal},
        rl::{legal_action_v2_to_rl_index, reroll_keep_mask_to_pool, reroll_preset_to_keep_mask_v2},
        state::{GameStateV2, MAX_HANDS, RngV2, WaitingV2 as Wait},
        types::{PhaseKind, Uid},
    },
};
mod worlds;
#[cfg(tactical)]
mod forced_line;
#[cfg(tactical)]
mod line_search;

// The pointer banks and dense identity ranges below are part of the V2 model
// ABI. Fail the build if a new upstream core silently changes this layout.
const _: () = {
    use retaim_core::generated_schema::*;
    assert!(SCHEMA_HASH == 0x127ca9cc2b7ad384);
    assert!(ACTION_SPACE_SIZE == 122 && ACTOR_OBS_DIM == 2448 && NUM_ENTITY_TOKENS == 96);
    assert!(DENSE_VOCAB_SIZE == 5400);
    assert!(DENSE_CHAR_ID_BASE == 1 && DENSE_ENTITY_ID_BASE == 200 && DENSE_SKILL_ID_BASE == 1600);
    assert!(retaim_core::v2::state::MAX_DICE == 16);
};

type Token = [i32; 8];
const EVENTS: usize = 192;
type History = [Token; EVENTS];
type Actions = [Token; 122];
const ZERO: Token = [0; 8];

#[derive(Clone)]
struct Log {
    rows: History,
    next: usize,
}

impl Log {
    fn new() -> Self {
        Self { rows: [ZERO; EVENTS], next: 0 }
    }

    fn push(&mut self, row: Token) {
        self.rows[self.next] = row;
        self.next = (self.next + 1) % EVENTS;
    }

    fn write(&self, out: &mut History) {
        let split = EVENTS - self.next;
        out[..split].copy_from_slice(&self.rows[self.next..]);
        out[split..].copy_from_slice(&self.rows[..self.next]);
    }
}

// Entity indices are one based. LegalAction targets refer only to board zones.
include!("action_tokens.rs");

#[derive(Clone)]
struct Game {
    n: GameV2,
    steps: i32,
    first: bool,
    played: [[u8; 30]; 2],
    spent: [[u8; 30]; 2],
    views: [Log; 2],
    public: Log,
}

impl Game {
    fn new(n: GameV2) -> Self {
        let mut g = Self {
            n,
            steps: 0,
            first: true,
            played: [[0; 30]; 2],
            spent: [[0; 30]; 2],
            views: [Log::new(), Log::new()],
            public: Log::new(),
        };
        for side in 0..2 {
            g.draws(side, &[]);
        }
        g
    }

    fn draws(&mut self, side: usize, old: &[(Uid, u16)]) {
        for (j, c) in self.n.state.players[side].hands.iter().take(10).enumerate() {
            if !old.contains(&(c.uid, c.def_idx)) {
                self.views[side].push([
                    10,
                    200 + c.def_idx as i32,
                    7 + j as i32,
                    0,
                    0,
                    1,
                    1,
                    self.n.state.round.min(31) as i32,
                ]);
            }
        }
    }

    // Public log is in absolute seat coordinates. Exposed views are relative
    // to the observer. Restrict shared pointers to character slots only.
    fn shared(&mut self, who: usize, mut t: Token, sent_to_self: bool) {
        t[6] = who as i32;
        self.public.push(t);
        if !sent_to_self {
            self.views[who].push(for_view(t, who));
        }
        self.views[who ^ 1].push(for_view(t, who ^ 1));
    }

    fn act(&mut self, idx: usize) -> bool {
        if idx >= 122 || self.n.state.is_terminal() || self.steps >= 512 {
            return false;
        }
        let mut descriptors = [ZERO; 122];
        if describe(&self.n, &mut descriptors) & (1u128 << idx) == 0 {
            return false;
        }
        let s = &self.n.state;
        let me = s.current_actor().unwrap() as usize;
        let round = s.round.min(31) as i32;
        let opening = s.phase == PhaseKind::InitHands;
        let waiting = s.waiting;
        let hp = s.players.each_ref().map(|p| p.characters.each_ref().map(|c| c.hp));
        let active = [char_ptr(s, 0), char_ptr(s, 1)];
        let mut hands = [[(Uid::NONE, 0u16); MAX_HANDS]; 2];
        for (old, p) in hands.iter_mut().zip(&s.players) {
            for (dest, c) in old.iter_mut().zip(p.hands.iter()) {
                *dest = (c.uid, c.def_idx);
            }
        }
        let mut t = descriptors[idx];
        t[6] = 1;
        t[7] = round;
        self.views[me].push(t);
        if matches!(waiting, Wait::Action { .. }) {
            self.first = false;
            if matches!(t[0], 4 | 5) {
                let mut deck = [0; 30];
                encoder::encode_my_deck_ids(&self.n, &mut deck);
                if let Some(i) = deck.iter().position(|&d| d == t[1]) {
                    self.spent[me][i] += 1;
                    if t[0] == 4 {
                        self.played[me][i] += 1;
                    }
                }
            }
            // Keep exactly the information exposed by the V9 action history:
            // no hand locations, tuning identity or hidden target parameters.
            match t[0] {
                3 => {
                    t[2] = active[me];
                    t[3] = 0;
                }
                4 => {
                    t[2..5].fill(0);
                }
                5 => {
                    t[1..3].fill(0);
                }
                _ => {}
            }
            self.shared(me, t, true);
        }
        self.n.step_rl_sub(&REG, Action::from_index(idx, waiting.is_choose_active()).unwrap(), 0);
        self.steps += 1;

        // Initial decisions are simultaneous. Never publish a pending choice.
        if opening && self.n.state.phase != PhaseKind::InitHands {
            for i in 0..2 {
                let n = self.n.state.opp_pub.init_mulligan_count[i] as i32;
                self.shared(i, [15, 0, 0, 0, 0, n, 0, round], false);
            }
        }
        let now = self.n.state.round.min(31) as i32;
        for i in 0..2 {
            let slot = char_ptr(&self.n.state, i);
            if slot != 0 && slot != active[i] && !(i == me && t[0] == 2 && slot == t[3]) {
                let item = 1 + self.n.state.players[i].characters[slot as usize - 1].def_idx as i32;
                self.shared(i, [14, item, 0, slot, slot, 0, 0, now], false);
            }
            for j in 0..3 {
                let c = &self.n.state.players[i].characters[j];
                let delta = c.hp - hp[i][j];
                if delta != 0 {
                    let kind = if !c.alive {
                        13
                    } else if delta < 0 {
                        11
                    } else {
                        12
                    };
                    self.shared(
                        i,
                        [
                            kind,
                            1 + c.def_idx as i32,
                            0,
                            j as i32 + 1,
                            c.hp.clamp(0, 255),
                            delta.abs().min(16),
                            0,
                            now,
                        ],
                        false,
                    );
                }
            }
            self.draws(i, &hands[i]);
        }
        true
    }
}

fn for_view(mut row: Token, observer: usize) -> Token {
    if row[6] as usize == observer {
        row[6] = 1;
    } else {
        row[6] = 2;
        for slot in &mut row[2..4] {
            if *slot != 0 {
                *slot += 3;
            }
        }
    }
    row
}

pub struct Batch(Vec<Game>);

#[cfg(ice)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ice_start(
    ice_code: *const std::ffi::c_char,
    lyney_code: *const std::ffi::c_char,
    seeds: *const u32,
    ice_seat: *const u8,
    n: usize,
) -> *mut Batch {
    let mut decks = Vec::with_capacity(2);
    for code in [ice_code, lyney_code] {
        let Ok(s) = (unsafe { std::ffi::CStr::from_ptr(code) }).to_str() else {
            return std::ptr::null_mut();
        };
        let Ok((chars, cards)) = retaim_core::share_code::decode_share_code(&REG, s) else {
            return std::ptr::null_mut();
        };
        if retaim_core::deck_pool::verify_deck_parts(&REG, &chars, &cards).is_err() {
            return std::ptr::null_mut();
        }
        decks.push((chars,cards));
    }
    let mut batch = Vec::with_capacity(n);
    for i in 0..n {
        let seat = unsafe { *ice_seat.add(i) } as usize;
        if seat > 1 { return std::ptr::null_mut(); }
        let (a, b) = (&decks[seat], &decks[seat ^ 1]);
        let seed = unsafe { *seeds.add(i) };
        let Ok(g) = GameV2::new_game(&REG, a.0, &a.1, b.0, &b.1, Default::default(), seed) else {
            return std::ptr::null_mut();
        };
        batch.push(Game::new(g));
    }
    Box::into_raw(Box::new(Batch(batch)))
}

#[cfg(not(ice))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn batch_start(
    code: *const std::ffi::c_char,
    seeds: *const u32,
    n: usize,
) -> *mut Batch {
    let code = unsafe { std::ffi::CStr::from_ptr(code) }.to_str().unwrap();
    let (ch, cd) = retaim_core::share_code::decode_share_code(&REG, code).unwrap();
    let mut batch = Vec::with_capacity(n);
    for &seed in unsafe { std::slice::from_raw_parts(seeds, n) } {
        let g = GameV2::new_game(&REG, ch, &cd, ch, &cd, Default::default(), seed).unwrap();
        batch.push(Game::new(g));
    }
    Box::into_raw(Box::new(Batch(batch)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(g: *mut Batch) {
    drop(unsafe { Box::from_raw(g) })
}

#[unsafe(no_mangle)]
// Version the symbol so a wrapper with shorter buffers cannot load this ABI.
pub unsafe extern "C" fn observe_192(
    batch: &Batch,
    meta: *mut [i32; 5],
    obs: *mut [f32; 2448],
    ids: *mut [i32; 96],
    eq: *mut [i32; 24],
    mask: *mut [f32; 122],
    deck: *mut [i32; 30],
    played: *mut [f32; 30],
    history: *mut History,
    actions: *mut Actions,
    dedup: *mut [f32; 122],
    truth: *mut [i32; 26],
    #[cfg(ice)] foe_deck: *mut [i32; 30],
    #[cfg(ice)] equivalents: *mut [i32; 122],
) -> i32 {
    let mut count = 0;
    for (i, g) in batch.0.iter().enumerate() {
        let s = &g.n.state;
        let m = unsafe { &mut *meta.add(i) };
        *m = [-1, s.winner as i32, g.steps, 0, s.round as i32];
        let (hist, act, filtered) =
            unsafe { (&mut *history.add(i), &mut *actions.add(i), &mut *dedup.add(i)) };
        #[cfg(ice)]
        let mapping = unsafe { &mut *equivalents.add(i) };
        #[cfg(ice)]
        for (j, dst) in mapping.iter_mut().enumerate() { *dst = j as i32; }
        if s.is_terminal() {
            hist.fill(ZERO);
            act.fill(ZERO);
            filtered.fill(0.);
            continue;
        }
        let me = s.current_actor().unwrap() as usize;
        m[0] = me as i32;
        m[3] = if matches!(s.waiting, Wait::Action { .. }) { if g.first { 1 } else { 2 } } else { 0 };
        let bits = describe(&g.n, act);
        if bits == 0 || g.steps >= 512 {
            return -2;
        }
        let (x, id, e, a, d, p) = unsafe {
            (
                &mut *obs.add(i),
                &mut *ids.add(i),
                &mut *eq.add(i),
                &mut *mask.add(i),
                &mut *deck.add(i),
                &mut *played.add(i),
            )
        };
        encoder::encode_actor_f32_mask_with_bits(&REG, &g.n, bits, x, id, e, a);
        encoder::encode_my_deck_ids(&g.n, d);
        #[cfg(ice)]
        {
            // Both decklists are known before shuffling. Never expose draw order.
            let sorted = unsafe { &mut *foe_deck.add(i) };
            for (dst, &id) in sorted.iter_mut().zip(s.players[me ^ 1].initial_pile_defs.iter()) {
                *dst = 200 + i32::from(id);
            }
            sorted.sort_unstable();
        }
        if g.steps == 1 && matches!(s.waiting, Wait::SwitchHands { .. }) {
            x[133] = 1.;
            x[138] = 0.;
        }
        for j in 0..30 {
            p[j] = g.played[me ^ 1][j] as f32;
        }
        g.views[me].write(hist);
        *filtered = *a;
        if matches!(s.waiting, Wait::RerollDice { .. }) {
            // Within a fixed dice pool each present lane is rerolled in full.
            let mut seen = 0u128;
            for j in 100..116 {
                let key = 1u128 << act[j][4];
                if seen & key != 0 {
                    filtered[j] = 0.;
                    #[cfg(ice)]
                    {
                        mapping[j] = (100..j).find(|&k| act[k][4] == act[j][4]).unwrap() as i32;
                    }
                }
                seen |= key;
            }
        }
        if !truth.is_null() {
            let y = unsafe { &mut *truth.add(i) };
            let mut h = [0; 10];
            encoder::encode_opp_hand_ids(&g.n, &mut h);
            y.fill(0);
            y[..10].copy_from_slice(&h);
            let mut k = 10;
            for j in 0..8 {
                for _ in 0..s.players[me ^ 1].dice.count_lane(j) {
                    y[k] = j as i32 + 1;
                    k += 1;
                }
            }
        }
        count += 1;
    }
    count
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn advance(batch: &mut Batch, actions: *const i32) -> i32 {
    for (i, g) in batch.0.iter_mut().enumerate() {
        if !g.n.state.is_terminal() && !g.act(unsafe { *actions.add(i) } as usize) {
            return -(i as i32) - 1;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn replay(batch: &mut Batch, lengths: *const i64, actions: *const i32) -> i32 {
    let mut offset = 0;
    for (i, g) in batch.0.iter_mut().enumerate() {
        let len = unsafe { *lengths.add(i) };
        if g.steps != 0 || !(0..512).contains(&len) {
            return -(i as i32) - 1;
        }
        for _ in 0..len {
            if !g.act(unsafe { *actions.add(offset) } as usize) {
                return -(i as i32) - 1;
            }
            offset += 1;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fork_exact(
    batch: &Batch,
    indices: *const i32,
    seeds: *const u32,
    n: usize,
) -> *mut Batch {
    let mut games = Vec::with_capacity(n);
    for i in 0..n {
        let mut g = batch.0[unsafe { *indices.add(i) } as usize].clone();
        let seed = unsafe { *seeds.add(i) };
        if seed != 0 {
            g.n.state.rng = RngV2::new_exact(seed);
        }
        games.push(g);
    }
    Box::into_raw(Box::new(Batch(games)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn branch(
    batch: &Batch,
    indices: *const i32,
    seeds: *const u32,
    n: usize,
    targets: *const [i32; 26],
) -> *mut Batch {
    let mut res = Vec::with_capacity(n);
    for i in 0..n {
        let g = &batch.0[unsafe { *indices.add(i) } as usize];
        if !matches!(g.n.state.waiting, Wait::Action { .. }) {
            return std::ptr::null_mut();
        }
        let seed = unsafe { *seeds.add(i) };
        let me = g.n.state.current_actor().unwrap() as usize;
        let guess = if !targets.is_null() {
            worlds::latent::reconstruct(&g.n, &g.played[me ^ 1], &g.spent[me], seed, unsafe {
                &*targets.add(i)
            })
        } else if g.first {
            worlds::sample(&g.n, seed)
        } else {
            worlds::later(&g.n, &g.played[me ^ 1], &g.spent[me], seed)
        };
        let Some(w) = guess else {
            return std::ptr::null_mut();
        };
        if w.legal_action_bits(&REG) != g.n.legal_action_bits(&REG) {
            return std::ptr::null_mut();
        }
        let mut spent = [[0; 30]; 2];
        spent[me] = g.spent[me];
        let mut views = [Log::new(), Log::new()];
        views[me] = g.views[me].clone();
        views[me ^ 1] = g.public.clone();
        for row in &mut views[me ^ 1].rows {
            if row[0] != 0 {
                *row = for_view(*row, me ^ 1);
            }
        }
        res.push(Game {
            n: w,
            steps: g.steps,
            first: g.first,
            played: g.played,
            spent,
            views,
            public: g.public.clone(),
        });
    }
    Box::into_raw(Box::new(Batch(res)))
}

#[unsafe(no_mangle)]
pub extern "C" fn extras(batch: &Batch, i: usize, out: &mut [i32; 24]) -> i32 {
    let g = &batch.0[i];
    let Some(actor) = g.n.state.current_actor() else {
        return -1;
    };
    let opp = actor as usize ^ 1;
    // Like obs[133], hide any pending response to the simultaneous mulligan.
    let retained = if g.n.state.phase == PhaseKind::InitHands {
        0
    } else {
        g.n.state.opp_pub.init_slot0_slot[opp] as usize
    };
    out[0] = if retained < g.n.state.players[opp].hands.len() { retained as i32 } else { -1 };
    #[cfg(not(ice))]
    let (legend, extra) = (REG.find_entity(330012).unwrap(), worlds::latent::EXTRA.as_slice());
    #[cfg(ice)]
    let (legend, extra) = {
        let player = &g.n.state.players[opp];
        let Some(id) = worlds::tagged(player, retaim_core::v2::types::tag_bit::LEGEND) else {
            return -1;
        };
        (id, worlds::latent::ice_extras(player))
    };
    out[1] = 200 + i32::from(legend);
    out[2..].fill(0);
    for (t, &id) in out[2..].iter_mut().zip(extra.iter()) {
        *t = REG.find_entity(id).map_or(0, |d| 200 + d as i32);
    }
    0
}
