//! Development aid: lists all regions of a mesh, largest first.
//!
//! cargo run --release --example regions -- part.stl [tolerance]
use stl2step::{convert, step::describe, stl, Options};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let tri = stl::parse(&std::fs::read(&a[1]).map_err(|e| e.to_string())?)?;
    let opt = Options { tolerance: a.get(2).and_then(|t| t.parse().ok()), ..Default::default() };
    let r = convert(&tri, &opt, "x")?;
    let mut n = vec![(0usize, 0.0); r.surfaces.len()];
    for (i, &k) in r.region.iter().enumerate() {
        n[k as usize].0 += 1;
        n[k as usize].1 += r.mesh.area[i];
    }
    let mut order: Vec<usize> = (0..n.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(n[i].0));
    println!("{:?}", r.report);
    for i in order.into_iter().take(60) {
        let s = &r.surfaces[i];
        let v = |x: stl2step::linalg::V3| format!("{:.4} {:.4} {:.4}", x[0], x[1], x[2]);
        let l = r.brep.faces[i].loops.len();
        println!("{:7} area {:9.4} loops {l:3} {} {} | c {} | z {}", n[i].0, n[i].1, s.kind.name(), describe(s), v(s.c), v(s.z));
    }
    Ok(())
}
