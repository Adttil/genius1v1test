#[path="../src/worlds.rs"] mod worlds;
use retaim_core::{
    REGISTRY_V2 as R,deck_pool::DeckPool,encoder::*,
    v2::{game::GameV2,state::{GameConfigV2,RngV2,DicePoolV2}},
    action::{Action,ACTION_SPACE_SIZE}
};
fn obs(g: &GameV2)->(u128,[f32; ACTOR_OBS_DIM],[i32;NUM_ENTITY_TOKENS],[i32; CHAR_EQUIP_SLOTS]){
    let mut obs=[0f32;ACTOR_OBS_DIM];let mut tok=[0;NUM_ENTITY_TOKENS];let mut eq=[0;CHAR_EQUIP_SLOTS];
    let mut action=[0f32;ACTION_SPACE_SIZE];
    let bits=encode_actor_f32_mask(&R,g,&mut obs,&mut tok,&mut eq,&mut action);
    (bits,obs,tok,eq)
}

use retaim_core::v2::{state::WaitingV2,rl::history_kind};
use retaim_core::rng::MinStdRng;
fn main(){
 let d=&DeckPool::from_toml_str(&R,"linnea",include_str!("../assets/linnea.toml")).unwrap().decks[0];
 let mut all=[0usize;2];let mut pass=[0usize;2];let mut rounds=[0usize;16];let mut played_cards=0;let mut tuned_cards=0;let mut tested=0;let mut mismatches=0;
 let mut rng=MinStdRng::new(1028);
 for seed in 1..=500{
  let mut g=GameV2::new_game(&R,d.characters,&d.cards,d.characters,&d.cards,GameConfigV2::default(),seed*30301).unwrap();
  let mut plays=[[0u8;30];2];let mut uses=plays;
  for turn in 0..400{
    if g.state.is_terminal(){break;}
    let me=g.state.current_actor().unwrap() as usize;let opp=me^1;
    let sid=rng.next_u32();
    // Freeze one hypothesis for both games, then destroy the actual private state.
    let mut h=[0;10]; encode_opp_hand_ids(&g,&mut h);
    let mut y=[0;26];y[..10].copy_from_slice(&h);
    let mut k=10;
    for j in 0..8{for _ in 0..g.state.players[opp].dice.count_lane(j){y[k]=j as i32+1;k+=1;}}
    let target=worlds::latent::reconstruct(&g,&plays[opp],&uses[me],sid,&y);
    let mut acts=retaim_core::action::ActionBuf::new();g.legal_rl_actions(&R,&mut acts);
    let mut action = acts.as_slice()[rng.next_bound(acts.len())];
    if matches!(g.state.waiting,WaitingV2::Action{..}){
        all[me]+=1;
        let mut poison=g;
        poison.state.rng=RngV2::new_exact(0);
        poison.state.next_uid=5812;poison.state.extensions.non_initial_played[opp].clear();poison.state.extensions.non_initial_played[opp].push(65535);
        poison.search_round_rng_salt=Some(93185);
        for p in &mut poison.state.players {
            for c in p.pile.iter_mut(){ c.def_idx=65535; c.uid.0=65535;c.vars=[9008;4];c.not_initial=true; }
            for d in p.initial_pile_defs.iter_mut(){*d=65535;}
            p.removed_entities.clear();p.listen_mask=0;p.hand_pile_listen_mask=0;
        }
        for c in poison.state.players[opp].hands.iter_mut(){
            if !c.is_revealed { c.def_idx=65535; c.uid.0=65535;c.vars=[777;4]; c.not_initial=true;}
        }
        let dice=&mut poison.state.players[opp].dice;
        let t=dice.total(); *dice=DicePoolV2::EMPTY;dice.add(retaim_core::v2::types::DiceKind::Dendro,t);
        poison.state.players[opp].attachments.clear();
        for e in &mut poison.history.entries{
            if e.kind==history_kind::ELEMENTAL_TUNING && e.actor as usize==opp {e.def_idx=65535;}
        }
        assert!(worlds::latent::reconstruct(&poison,&plays[opp],&uses[me],sid,&y)==target,"poison changed at {seed}/{turn}");
        if let Some(w)=target {
            let a=obs(&g);let b=obs(&w);
            if a!=b {
                // Mirror search.py's visible observation check; the game goes on unchanged.
                mismatches+=1;
            } else {
            pass[me]+=1; rounds[g.state.round as usize]+=1;
            if plays[opp].iter().sum::<u8>()>0{played_cards+=1;}
            if g.state.opp_pub.tuned_count[opp]>0{tuned_cards+=1;}
            let mut uids=std::collections::HashSet::new();
            for side in 0..=1{
                let p=&w.state.players[side];let real=&g.state.players[side];
                assert_eq!(p.dice.total(),real.dice.total());
                assert_eq!(p.hands.len(),real.hands.len());assert_eq!(p.pile.len(),real.pile.len());
                for uid in p.characters.iter().map(|c|c.uid)
                    .chain(p.characters.iter().flat_map(|c|c.entities.iter().map(|e|e.uid)))
                    .chain(p.combat_statuses.iter().map(|e|e.uid)).chain(p.supports.iter().map(|e|e.uid))
                    .chain(p.summons.iter().map(|e|e.uid)).chain(p.attachments.iter().map(|e|e.uid))
                    .chain(p.hands.iter().map(|e|e.uid)).chain(p.pile.iter().map(|e|e.uid)){
                    assert!(uid.0>0 && uid.0<=w.state.next_uid && uids.insert(uid.0));
                }
            }
            let mut sim=w;
            for _ in 0..6 {
                if sim.state.is_terminal(){break;}
                let mut alt=retaim_core::action::ActionBuf::new();sim.legal_rl_actions(&R,&mut alt);
                sim.step_rl(&R,alt.as_slice()[rng.next_bound(alt.len())]);tested+=1;
            }
        }
        }
        if seed%2==0 {if let Some(a)=acts.as_slice().iter().find(|a|matches!(a,Action::UseSkill(_))){action=*a;}}
        let idx=action.to_index().unwrap();
        if (7..67).contains(&idx){
            let id=g.state.players[me].hands.as_slice()[if idx<57{(idx-7)/5}else{idx-57}].def_idx;
            let mut dd=[0i32;30]; encode_my_deck_ids(&g,&mut dd);
            if let Some(i)=dd.iter().position(|&v|v==id as i32+200){
                uses[me][i]+=1;if idx<57 {plays[me][i]+=1;}
            }
        }
    }else{assert!(target.is_none());}
    g.step_rl(&R,action);
  }
 }
 assert!(tested>10000);
 println!("PASS real roots {all:?}; accepted {pass:?}; round splits {rounds:?}; opponent played {played_cards}, tuned {tuned_cards}, observation rejections {mismatches}, simulated actions {tested}");
}
