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
fn main(){
    let d=&DeckPool::from_toml_str(&R,"linnea",include_str!("../assets/linnea.toml")).unwrap().decks[0];
    let mut orig=d.cards;orig.sort();
    let mut counts=[[0usize;2];2];
    let mut diversity=[0usize;3];let mut seen=0usize;
    for seed in 1u32..=6144 {
        let mut g=GameV2::new_game(&R,d.characters,&d.cards,d.characters,&d.cards,GameConfigV2::default(),seed*3449).unwrap();
        let actions=[Action::SwitchHands((seed%32) as u8),Action::SwitchHands((seed/32%32) as u8),Action::ChooseActive((seed%3) as u8),Action::ChooseActive(((seed/3)%3) as u8),Action::RerollPreset((seed%16) as u8),Action::RerollPreset(((seed/16)%16) as u8)];
        for a in actions {assert!(worlds::sample(&g,seed).is_none());g.step_rl(&R,a);}
        counts[g.state.players[0].hands.len()-4][g.state.players[1].hands.len()-4]+=1;
        let sid=0xdeadbeefu32.wrapping_add(seed*3527);
        let w=worlds::sample(&g,sid).unwrap_or_else(||panic!("sample failed seed={seed}, actions={actions:?}, o={:?}, hand={:?}, opp pile={}",g.state.opp_pub,g.state.players[0].hands.as_slice(),g.state.players[1].pile.len()));
        let a=obs(&g);let b=obs(&w);
        if a!=b {println!("mismatch seed={seed} bits={} obs {:?}, tok {:?}, eq {:?}",a.0==b.0,(0..a.1.len()).filter(|i|a.1[*i]!=b.1[*i]).collect::<Vec<_>>(),(0..a.2.len()).filter(|i|a.2[*i]!=b.2[*i]).collect::<Vec<_>>(),(0..a.3.len()).filter(|i|a.3[*i]!=b.3[*i]).collect::<Vec<_>>());panic!("obs mismatch");}
        let mut altered=g;
        altered.state.rng=RngV2::new_exact(0);
        for p in &mut altered.state.players{
            for c in p.pile.iter_mut(){c.def_idx=65535;}
            for v in p.initial_pile_defs.iter_mut(){*v=65535;}
        }
        altered.state.players[1].hands.clear();
        altered.state.players[1].dice=DicePoolV2::EMPTY;
        altered.state.players[1].hand_pile_listen_mask=0;
        assert!(worlds::sample(&altered,sid)==Some(w),"leak at {seed}");
        for i in 0..=1 {
            let p=&w.state.players[i];let mut uids=vec![];let mut ids=vec![];
            for c in p.hands.iter().chain(p.pile.iter()){
                assert!(!c.not_initial);uids.push(c.uid.0);ids.push(R.entities[c.def_idx as usize].official_id);
                let idx=c.uid.0 as usize - (4+33*i);assert_eq!(p.initial_pile_defs.as_slice()[idx],c.def_idx);
            }
            ids.extend(p.supports.iter().map(|c|R.entities[c.def_idx as usize].official_id));
            ids.sort();assert_eq!(ids,orig);uids.sort();uids.dedup();assert_eq!(uids.len(),29);
            assert_eq!(p.hands.len(),g.state.players[i].hands.len());
        }
        assert_eq!(w.state.players[0].dice,g.state.players[0].dice);
        let mut other = worlds::sample(&g,sid.wrapping_add(12232492)).unwrap();
        for (j, changed) in [
            w.state.players[0].pile!=other.state.players[0].pile,
            w.state.players[1].hands!=other.state.players[1].hands,
            w.state.players[1].dice!=other.state.players[1].dice,
        ].iter().enumerate(){if *changed {diversity[j]+=1;}}
        other.step_rl(&R,Action::DeclareEnd);assert!(worlds::sample(&other,sid).is_none());
        seen+=1;
    }
    println!("PASS {seen} real roots. hand sizes 4 or 5: {counts:?}; diversity: {diversity:?}");
}
