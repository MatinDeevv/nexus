fn scratch_slots(intervals: &[(usize, usize, u64)]) -> Vec<usize> {
    let mut slots: Vec<(usize, u64)> = Vec::new();
    intervals.iter().map(|&(first,last,bytes)| {
        let best = slots.iter().enumerate()
            .filter(|(_, entry)| entry.0 < first && entry.1 >= bytes)
            .min_by_key(|(_, entry)| entry.1).map(|(i,_)| i);
        if let Some(i) = best { slots[i].0 = last; i }
        else { slots.push((last, bytes)); slots.len()-1 }
    }).collect()
}

fn alias_graph(body: &mut [GxOp], head: &mut [GxOp], keep: &[Buffer], output: &Buffer) {
    use std::collections::HashSet;
    let pinned: HashSet<_> = keep.iter().chain([output]).map(|b| b.as_ptr()).collect();
    let mut lives = HashMap::new();
    for (i, op) in body.iter().chain(head.iter()).enumerate() {
        for b in &op.writes {
            if !pinned.contains(&b.as_ptr()) {
                lives.entry(b.as_ptr()).or_insert((i,i,b.clone()));
            }
        }
        for (b,_) in &op.args {
            if let Some(life) = lives.get_mut(&b.as_ptr()) { life.1=i; }
        }
    }
    let mut lives:Vec<_> = lives.into_values().collect();
    lives.sort_by_key(|(first,_,b)| (*first,std::cmp::Reverse(b.length()),b.as_ptr()));
    let intervals:Vec<_>=lives.iter().map(|(a,z,b)|(*a,*z,b.length())).collect();
    let mut backing=Vec::new();
    let mut remap=HashMap::new();
    for ((_,_,b),slot) in lives.into_iter().zip(scratch_slots(&intervals)) {
        if slot==backing.len() { backing.push(b.clone()); }
        remap.insert(b.as_ptr(),backing[slot].clone());
    }
    eprintln!("HYPERCACHE scratch {} logical buffers -> {} physical buffers",remap.len(),backing.len());
    for op in body.iter_mut().chain(head.iter_mut()) {
        for b in op.args.iter_mut().map(|(b,_)|b).chain(op.writes.iter_mut()) {
            if let Some(replacement)=remap.get(&b.as_ptr()) { *b=replacement.clone(); }
        }
    }
}

#[test]
fn scratch_reuse_excludes_live_inputs_and_undersized_slots() {
    assert_eq!(scratch_slots(&[(0,2,16),(2,3,8),(3,4,12),(4,5,20),(5,6,8)]),[0,1,0,2,1]);
}
