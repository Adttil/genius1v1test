fn target(s: &GameStateV2, who: usize, uid: Uid) -> i32 {
    if uid.is_none() {
        return 0;
    }
    for (side, c, support, summon) in [(who, 1, 22, 38), (who ^ 1, 4, 42, 26)] {
        let p = &s.players[side];
        if let Some(j) = p.characters.iter().position(|x| x.uid == uid) {
            return c + j as i32;
        }
        if let Some(j) = p.supports.iter().position(|x| x.uid == uid) {
            return support + j as i32;
        }
        if let Some(j) = p.summons.iter().position(|x| x.uid == uid) {
            return summon + j as i32;
        }
    }
    0
}

fn char_ptr(s: &GameStateV2, who: usize) -> i32 {
    s.players[who].active_slot().map_or(0, |i| i as i32 + 1)
}

fn battle(s: &GameStateV2, who: usize, idx: usize, legal: Legal) -> Token {
    let (mut t, cost, fast) = match legal {
        Legal::UseSkill {
            is_technique,
            skill_slot,
            skill_idx,
            targets,
            target_len,
            cost,
            is_fast,
            ..
        } => {
            let slot = if is_technique { 4 } else { skill_slot as i32 };
            let dst = if target_len > 0 { target(s, who, targets[0]) } else { 0 };
            (
                [3, 1600 + skill_idx as i32, 17 + slot, dst, 1 + slot, 0, 0, (is_technique as i32) << 2],
                cost,
                is_fast,
            )
        }
        Legal::PlayCard {
            hand_idx,
            card_def_idx,
            targets,
            target_len,
            will_be_effectless,
            cost,
            is_fast,
            ..
        } => {
            let dst = if target_len > 0 { target(s, who, targets[0]) } else { 0 };
            (
                [
                    4,
                    200 + card_def_idx as i32,
                    7 + hand_idx as i32,
                    dst,
                    ((idx - 7) % 5) as i32,
                    0,
                    0,
                    (will_be_effectless as i32) << 1,
                ],
                cost,
                is_fast,
            )
        }
        Legal::ElementalTuning { hand_idx, card_def_idx, target_dice, cost, is_fast, .. } => (
            [
                5,
                200 + card_def_idx as i32,
                7 + hand_idx as i32,
                char_ptr(s, who),
                target_dice as i32,
                0,
                target_dice as i32,
                0,
            ],
            cost,
            is_fast,
        ),
        Legal::SwitchActive { target_slot, char_def_idx, cost, is_fast, .. } => (
            [
                2,
                1 + char_def_idx as i32,
                char_ptr(s, who),
                target_slot as i32 + 1,
                target_slot as i32 + 1,
                0,
                0,
                0,
            ],
            cost,
            is_fast,
        ),
        Legal::DeclareEnd { cost, is_fast } => ([6, 0, 0, 0, 0, 0, 0, 0], cost, is_fast),
    };
    t[5] = cost.dice_total().min(16) as i32;
    if t[6] == 0 {
        t[6] = (1..=8).find(|&k| cost.counts[k] != 0).unwrap_or(0) as i32;
    }
    t[7] |= fast as i32 | (i32::from(cost.counts[9].min(15)) << 4);
    t
}

fn prompt(s: &GameStateV2, me: usize, idx: usize) -> Token {
    let p = &s.players[me];
    match s.waiting {
        Wait::ChooseActive { is_init, .. } => [
            1,
            1 + p.characters[idx].def_idx as i32,
            0,
            idx as i32 + 1,
            idx as i32 + 1,
            0,
            0,
            if is_init { 0 } else { 8 },
        ],
        Wait::SwitchHands { .. } => {
            [7, 0, 0, 0, (idx - 68) as i32, (idx - 68).count_ones() as i32, 0, 0]
        }
        Wait::RerollDice { who, .. } => {
            let keep = reroll_preset_to_keep_mask_v2(&REG, s, who, (idx - 100) as u8);
            let pool = reroll_keep_mask_to_pool(p.dice, keep);
            let mut bits = 0;
            for i in 1..=7 {
                if pool.count_lane(i) > 0 {
                    bits |= 1 << (i - 1);
                }
            }
            [8, 0, 0, 0, bits, pool.total() as i32, 0, 0]
        }
        Wait::SelectCard { count, candidates, .. } => {
            let slot = idx - 116;
            let def = candidates[slot] as usize;
            let item =
                if slot < count as usize && def < REG.entities.len() { 200 + def as i32 } else { 0 };
            [9, item, 33 + slot as i32, 0, 1 + slot as i32, 0, 0, 0]
        }
        Wait::SelectOption { .. } => [9, 0, 33 + (idx - 116) as i32, 0, (idx - 115) as i32, 0, 0, 0],
        _ => ZERO,
    }
}

// Enumerate only once for both the original mask and action descriptors.
// The engine prefers the first non-self target for ambiguous innate skills.
fn describe(g: &GameV2, out: &mut Actions) -> u128 {
    out.fill(ZERO);
    let s = &g.state;
    let me = s.current_actor().unwrap() as usize;
    if let Wait::Action { who } = s.waiting {
        let mut legal = FixedVec::<Legal, 128>::new();
        g.legal_actions_into(&REG, &mut legal);
        let mut bits = 0;
        let mut fallback = 0u128;
        for &la in legal.as_slice() {
            let Some(i) = legal_action_v2_to_rl_index(s, who, &la) else { continue };
            let bit = 1u128 << i;
            if bits & bit != 0 && fallback & bit == 0 {
                continue;
            }
            let is_self = matches!(la, Legal::UseSkill {is_technique:false, target_len:1, targets,..}
                if targets[0] == s.players[me].active_char_uid);
            if is_self && bits & bit != 0 {
                continue;
            }
            if is_self {
                fallback |= bit;
            } else {
                fallback &= !bit;
            }
            out[i] = battle(s, me, i, la);
            bits |= bit;
        }
        bits
    } else {
        let bits = g.legal_action_bits(&REG);
        let mut rest = bits;
        while rest != 0 {
            let i = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            out[i] = prompt(s, me, i);
        }
        bits
    }
}
