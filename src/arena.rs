use retaim_core as cur;
use old_core as old;
use cur::{REGISTRY_V2 as REG,v2::{game::GameV2,state::WaitingV2}};
use old::REGISTRY_V2 as OLD;
#[cfg(search)] mod worlds;
struct Game {
    n:GameV2,
    o:Option<Box<old::v2::game::GameV2>>,
    steps:i32,
    first:bool,
    played:[[u8;30];2],
    spent:[[u8;30];2],
}
pub struct Batch(Vec<Game>);
impl Game {
    fn act(&mut self,idx:usize) {
        let me=self.n.state.current_actor().unwrap() as usize;
        if matches!(self.n.state.waiting,WaitingV2::Action{..}) {self.first=false;}
        if (7..67).contains(&idx) {
            let p=&self.n.state.players[me];
            let id=p.hands.as_slice()[if idx<57{(idx-7)/5}else{idx-57}].def_idx;
            let mut deck=[0i32;30];
            cur::encoder::encode_my_deck_ids(&self.n,&mut deck);
            if let Some(i)=deck.iter().position(|&d|d==200+id as i32){self.spent[me][i]+=1;if idx<57{self.played[me][i]+=1;}}
        }
        let a=cur::action::Action::from_index(idx,self.n.state.waiting.is_choose_active()).unwrap();
        self.n.step_rl_sub(&REG,a,0);
        if let Some(o)=self.o.as_mut(){
            let b=old::action::Action::from_index(idx,o.state.waiting.is_choose_active()).unwrap();
            o.step_rl(&OLD,b);
        }
        self.steps+=1;
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn batch_start(code:*const std::ffi::c_char,seeds:*const u32,n:usize,legacy:i32)->*mut Batch{
 let code=unsafe{std::ffi::CStr::from_ptr(code)}.to_str().unwrap();
 let (ch,cd)=cur::share_code::decode_share_code(&REG,code).unwrap();
 if legacy!=0 {assert_eq!((ch,cd),old::share_code::decode_share_code(&OLD,code).unwrap());}
 let mut batch=Vec::with_capacity(n);
 for &seed in unsafe{std::slice::from_raw_parts(seeds,n)} {
    let g=GameV2::new_game(&REG,ch,&cd,ch,&cd,Default::default(),seed).unwrap();
    let o=if legacy!=0 {Some(Box::new(old::v2::game::GameV2::new_game(&OLD,ch,&cd,ch,&cd,Default::default(),seed).unwrap()))}else{None};
    batch.push(Game{n:g,o,steps:0,first:true,played:[[0;30];2],spent:[[0;30];2]});
 }
 Box::into_raw(Box::new(Batch(batch)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(g:*mut Batch){drop(unsafe{Box::from_raw(g)})}
// Rows preserve game index. meta = actor (-1 terminal), winner, steps, first battle, round.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn observe(batch:&Batch, meta:*mut [i32;5], obs:*mut [f32;2448], ids:*mut [i32;96],
 eq:*mut [i32;24], mask:*mut [f32;122], deck:*mut [i32;30], played:*mut [f32;30], truth:*mut [i32;26],
 obs7:*mut [f32;2436], ids7:*mut [i32;96], eq7:*mut [i32;24])->i32{
 let mut count=0;
 for (i,g) in batch.0.iter().enumerate(){
    let s=&g.n.state;
    let m=unsafe{&mut *meta.add(i)};
    *m=[-1,s.winner as i32,g.steps,0,s.round as i32];
    if let Some(o)=&g.o {
        let t=&o.state;
        if s.round!=t.round || s.current_actor()!=t.current_actor() || s.rng.raw_state()!=t.rng.raw_state() || s.is_terminal()!=t.is_terminal() || s.winner!=t.winner || s.current_turn!=t.current_turn{return -1;}
    }
    if s.is_terminal(){continue;}
    let me=s.current_actor().unwrap() as usize;
    m[0]=me as i32;
    m[3]=if matches!(s.waiting,WaitingV2::Action{..}){if g.first{1}else{2}}else{0};
    let bits=g.n.legal_action_bits(&REG);
    if bits==0 || g.steps>=512{return -2;}
    let (x,id,e,a,d,p)=unsafe{(&mut *obs.add(i),&mut *ids.add(i),&mut *eq.add(i),&mut *mask.add(i),&mut *deck.add(i),&mut *played.add(i))};
    cur::encoder::encode_actor_f32_mask_with_bits(&REG,&g.n,bits,x,id,e,a);
    cur::encoder::encode_my_deck_ids(&g.n,d);
    if g.steps==1 && matches!(s.waiting,WaitingV2::SwitchHands{..}){x[133]=1.;x[138]=0.;}
    for j in 0..30 {p[j]=g.played[me^1][j] as f32;}
    if !truth.is_null(){
        let y=unsafe{&mut *truth.add(i)};
        let mut h=[0;10];
        cur::encoder::encode_opp_hand_ids(&g.n,&mut h);
        y.fill(0); y[..10].copy_from_slice(&h);
        let mut k=10;
        for j in 0..8{for _ in 0..s.players[me^1].dice.count_lane(j){y[k]=j as i32+1;k+=1;}}
    }
    if let Some(o)=&g.o{
        if bits!=o.legal_action_bits(&OLD){return -3;}
        unsafe{old::encoder::encode_actor_f32_mask_with_bits(&OLD,o,bits,&mut *obs7.add(i),&mut *ids7.add(i),&mut *eq7.add(i),a);}
    }
    count+=1;
 }
 count
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn advance(batch:&mut Batch,actions:*const i32)->i32{
 for(i,g) in batch.0.iter_mut().enumerate(){
    if g.n.state.is_terminal(){continue;}
    let a=unsafe{*actions.add(i)} as usize;
    if a>=122 || (g.n.legal_action_bits(&REG)>>a)&1==0{return -(i as i32)-1;}
    g.act(a);
 }
 0
}
#[cfg(search)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn branch(batch:&Batch,indices:*const i32,seeds:*const u32,n:usize,targets:*const [i32;26])->*mut Batch{
 let mut res=Vec::with_capacity(n);
 for i in 0..n{
    let g=&batch.0[unsafe{*indices.add(i)} as usize];
    if !matches!(g.n.state.waiting,WaitingV2::Action{..}){return std::ptr::null_mut();}
    let seed=unsafe{*seeds.add(i)};
    let me=g.n.state.current_actor().unwrap() as usize;
    let guess=if !targets.is_null(){worlds::latent::reconstruct(&g.n,&g.played[me^1],&g.spent[me],seed,unsafe{&*targets.add(i)})} else if g.first {worlds::sample(&g.n,seed)} else {worlds::later(&g.n,&g.played[me^1],&g.spent[me],seed)};
    let Some(w)=guess else{return std::ptr::null_mut();};
    if w.legal_action_bits(&REG)!=g.n.legal_action_bits(&REG){return std::ptr::null_mut();}
    let played=g.played;
    let mut spent=[[0;30];2];
    spent[me]=g.spent[me];
    res.push(Game{n:w,o:None,steps:g.steps,first:false,played,spent});
 }
 Box::into_raw(Box::new(Batch(res)))
}

#[unsafe(no_mangle)]
pub extern "C" fn extras(batch:&Batch,i:usize,out:&mut [i32;24]){
    let g=&batch.0[i];
    let opp=g.n.state.current_actor().unwrap() as usize^1;
    let retained=g.n.state.opp_pub.init_slot0_slot[opp] as usize;
    out[0]=if retained<g.n.state.players[opp].hands.len(){retained as i32}else{-1};
    out[1]=200+REG.find_entity(330012).unwrap() as i32;
    for (t,&id) in out[2..].iter_mut().zip(worlds::latent::EXTRA.iter()){
        *t=REG.find_entity(id).map_or(0,|d|200+d as i32);
    }
}
