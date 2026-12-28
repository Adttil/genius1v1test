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
 let mut all=[0usize;2];let mut pass=[0usize;2];let mut rounds=[0usize;16];let mut played_cards=0;let mut tuned_cards=0;let mut changed=0;let mut tested=0;
 let mut rng=MinStdRng::new(1028);
 for seed in 1..=3500{
  let mut g=GameV2::new_game(&R,d.characters,&d.cards,d.characters,&d.cards,GameConfigV2::default(),seed*30301).unwrap();
  let mut plays=[[0u8;30];2];let mut uses=plays;
  for turn in 0..400{
    if g.state.is_terminal(){break;}
    let me=g.state.current_actor().unwrap() as usize;let opp=me^1;
    let sid=rng.next_u32();
    let target=worlds::later(&g,&plays[opp],&uses[me],sid);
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
        assert!(worlds::later(&poison,&plays[opp],&uses[me],sid)==target,"poison changed at {seed}/{turn}");
        if let Some(w)=target {
            let a=obs(&g);let b=obs(&w);
            if a!=b {println!("mismatch seed={seed} turn={turn} bits={} obs {:?}, tok {:?}, eq {:?}",a.0==b.0,(0..a.1.len()).filter(|i|a.1[*i]!=b.1[*i]).map(|k|(k,a.1[k],b.1[k])).collect::<Vec<_>>(),(0..a.2.len()).filter(|i|a.2[*i]!=b.2[*i]).collect::<Vec<_>>(),(0..a.3.len()).filter(|i|a.3[*i]!=b.3[*i]).collect::<Vec<_>>());panic!("obs mismatch");}
            pass[me]+=1; rounds[g.state.round as usize]+=1;
            if plays[opp].iter().sum::<u8>()>0{played_cards+=1;}
            if g.state.opp_pub.tuned_count[opp]>0{tuned_cards+=1;}
            let ow=worlds::later(&g,&plays[opp],&uses[me],rng.next_u32()).unwrap();
            if w.state.players[opp].hands!=ow.state.players[opp].hands{changed+=1;}
            let mut uids=std::collections::HashSet::new();
            for side in 0..=1{
                let p=&w.state.players[side];let real=&g.state.players[side];
                assert_eq!(p.dice.total(),real.dice.total());
                assert_eq!(p.hands.len(),real.hands.len());assert_eq!(p.pile.len(),real.pile.len());
                let mut rem=p.initial_pile_defs.as_slice().to_vec();
                for id in [R.find_entity(331007).unwrap()].into_iter().chain(p.hands.iter().chain(p.pile.iter()).filter(|c|!c.not_initial).map(|c|c.def_idx)){
                    let idx=rem.iter().position(|&v|v==id).unwrap();rem.swap_remove(idx);
                }
                for (i,&n) in if side==me {uses[side].iter()}else{plays[side].iter()}.enumerate(){
                    for _ in 0..n{
                        let id=p.initial_pile_defs.as_slice()[i];
                        let idx=rem.iter().position(|&v|v==id).unwrap();rem.swap_remove(idx);
                    }
                }
                assert_eq!(rem.len(),if side==me {0}else{g.state.opp_pub.tuned_count[opp] as usize});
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
 println!("PASS real roots {all:?}; accepted {pass:?}; round splits {rounds:?}; opponent played {played_cards}, tuned {tuned_cards}, different hands {changed}, simulated actions {tested}");
}
