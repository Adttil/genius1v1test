//! Approximate posterior simulation for known decklists. All opponent identities,
//! discarded cards and hidden modifiers here are reconstructed hypotheses.
use super::*;
use retaim_core::v2::{primitives::effective_card_cost, state::AttachmentInst};

#[cfg(not(ice))]
pub const EXTRA:[u32;22]=[113154,113155,113156,116121,116143,116144,116146,116147,116149,
    303071,303072,323001,323002,323003,323004,323005,323006,323007,323008,332033,332034,332035];

#[cfg(ice)]
pub fn ice_extras(p: &PlayerStateV2) -> &'static [u32] {
    if p.initial_char_ids == [2104, 1707, 1106] {
        &[303081, 303082, 323001, 323002, 323003, 323004, 323005, 323006, 323007, 323008]
    } else {
        &[116121, 116143, 116144, 116146, 116147, 116149, 303071, 303072]
    }
}

#[cfg(tactical)]
#[path="tactical_pile.rs"] mod tactical_pile;

fn mark(s:&mut GameStateV2, who:usize, c:CardInst, def_idx:u16){
    let uid=s.alloc_uid();
    s.players[who].attachments.push(AttachmentInst{uid,host_uid:c.uid,def_idx,layer:1,
        entry_status:EntryStatusKind::Settled});
}

pub fn reconstruct(g:&GameV2,played:&[u8;30],mine:&[u8;30],seed:u32,y:&[i32;26])->Option<GameV2>{
    rebuild(g,played,Some(mine),seed,y)
}

// The live ShadowSession has already reconciled our pile from our initial
// list and the visible message history. Use only its multiset, never its
// ordering. Offline games must continue using the spending ledger above.
#[allow(dead_code)]
pub fn from_shadow(g:&GameV2,played:&[u8;30],seed:u32,y:&[i32;26])->Option<GameV2>{
    rebuild(g,played,None,seed,y)
}

fn rebuild(g:&GameV2,played:&[u8;30],mine:Option<&[u8;30]>,seed:u32,y:&[i32;26])->Option<GameV2>{
    let real=&g.state;
    let WaitingV2::Action{who}=real.waiting else{return None;};
    if real.current_turn!=who || real.round==0 || !g.stack.is_empty() || g.stack.pending_request.is_some(){return None;}
    let me=who as usize;
    let opp=me^1;
    let us=&real.players[me];
    let them=&real.players[opp];
    let n=them.hands.len();
    let total=them.dice.total() as usize;
    if n>10 || total>16 || them.hands.iter().any(|c| c.is_revealed) {return None;}
    #[cfg(ice)]
    let (ours, defs) = (&deck_defs(us)?, &deck_defs(them)?);
    #[cfg(not(ice))]
    let (ours, defs) = (DEFS.as_ref()?, DEFS.as_ref()?);
    let mut s=public_board(g,me,defs);
    let mut rng=MinStdRng::new(seed.wrapping_add(1));
    #[cfg(ice)]
    let (our_blessing, blessing, legend, extra) = (tagged(us, tag_bit::BLESSING)?,
        tagged(them, tag_bit::BLESSING)?, tagged(them, tag_bit::LEGEND)?, ice_extras(them));
    #[cfg(not(ice))]
    let (our_blessing, blessing, legend, extra) = (REG.find_entity(BLESSING)?,
        REG.find_entity(BLESSING)?, REG.find_entity(LEGEND)?, EXTRA.as_slice());
    let mut own=if mine.is_some() {ours.to_vec()} else {
        let mut ids:Vec<u16>=us.pile.iter().map(|c|c.def_idx).collect();
        ids.sort_unstable();
        ids
    };
    let mut pool=defs.to_vec();
    if mine.is_some() {take(&mut own,our_blessing)?;}
    take(&mut pool,blessing)?;
    for (i,&d) in defs.iter().enumerate(){
        if let Some(counts)=mine {for _ in 0..counts[i]{let _=take(&mut own,ours[i]);}}
        for _ in 0..played[i]{let _=take(&mut pool,d);}
    }
    for c in us.hands.iter(){
        copy_hand_card(&mut s,me,us,c);
        if mine.is_some() && !c.not_initial {let _=take(&mut own,c.def_idx);}
    }
    // The independent tactical arena may fill gaps using actor-visible counts.
    #[cfg(tactical)]
    let prefix=if mine.is_some() {
        tactical_pile::reconcile(real,&mut s,me,&mut own,&mut rng)?
    } else {own.len()};
    #[cfg(not(tactical))]
    let prefix=own.len();
    if own.len()!=us.pile.len(){return None;}
    let retained=usize::from(real.opp_pub.init_slot0_slot[opp]);
    for (i,&token) in y[..n].iter().enumerate(){
        let id=u16::try_from(token-200).ok()?;
        let def=REG.entities.get(id as usize)?;
        if (i==retained && id!=legend) || id==blessing || (id==legend && them.legend_used){return None;}
        let generated=take(&mut pool,id).is_none();
        if generated && !extra.contains(&def.official_id){return None;}
        let mut c=make_card(&mut s,opp,id,true);
        c.not_initial=generated;
        s.players[opp].hands.push(c);
    }
    for &lane in &y[10..10+total]{
        if !(1..=8).contains(&lane){return None;}
        s.players[opp].dice.add(if lane==1{DiceKind::OmniOrAligned}else{DiceKind::from_u8((lane-1) as u8)},1);
    }
    let used=|official|->usize{
        let id=REG.find_entity(official).unwrap();
        defs.iter().position(|&d|d==id).map_or(0,|j|played[j] as usize)
    };
    let mut priced:Vec<_>=s.players[opp].hands.iter().map(|&c|
      (effective_card_cost(&REG,&s,opp as u8,c.uid,c.def_idx).0.dice_total(),c)).collect();
    priced.sort_by_key(|x|std::cmp::Reverse(x.0));
    // Public plays constrain which statuses are possible. The original targets
    // and persistence are unknown, so sample survivors. Never read their effects.
    if used(332060)>0 {
        for &(_,c) in priced.iter().take(2*used(332060)){
            if rng.next_bound(2)==0{mark(&mut s,opp,c,REG.find_entity(206)?);}
        }
    }
    if used(332065)>0 {
        if let Some(&(_,c))=priced.iter().find(|(_,c)|matches!(REG.entities[c.def_idx as usize].official_id,216141|213151|216121)){
            if rng.next_bound(2)==0{mark(&mut s,opp,c,REG.common_defs.cost_reduction);}
        }
    }
    for _ in 0..used(331721){
        if !priced.is_empty() && rng.next_bound(2)==0 {
            let (_,c)=priced[rng.next_bound(priced.len())];
            mark(&mut s,opp,c,REG.common_defs.cost_reduction);
        }
    }
    rng.shuffle(&mut own[..prefix]);
    rng.shuffle(&mut pool);
    // Generated cards can be put back by the Legend. Unknown tail and hidden
    // tuning identities are only proposals, never taken from the real state.
    let tuned=usize::from(real.opp_pub.tuned_count[opp]);
    let need=them.pile.len()+tuned;
    if pool.len()<need && !(us.legend_used||them.legend_used||tuned>0){return None;}
    while pool.len()<need {
        let generated=extra[rng.next_bound(extra.len())];
        pool.push(REG.find_entity(generated)?);
    }
    for (side,pile) in [(me,&own[..]),(opp,&pool[..them.pile.len()])]{
        for &id in pile{
            let mut c=make_card(&mut s,side,id,false);
            c.not_initial=if side==me {!ours.contains(&id)} else {!defs.contains(&id)};
            s.players[side].pile.push(c);
        }
    }
    complete(g,s,opp,rng,&mut pool[them.pile.len()..].iter())
}
