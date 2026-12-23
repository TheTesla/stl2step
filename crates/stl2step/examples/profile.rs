//! Development aid: profile curve and section points of the largest swept faces.
use stl2step::{convert, stl, Options};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = stl::parse(&std::fs::read(&a[1]).unwrap()).unwrap();
    let r = convert(&t, &Options::default(), "x").unwrap();
    let mut n = vec![0; r.surfaces.len()];
    r.region.iter().for_each(|&k| n[k as usize] += 1);
    let k = (0..n.len()).filter(|&k| r.surfaces[k].kind.name() == "helical").max_by_key(|&k| n[k]).unwrap();
    let f = &r.surfaces[k];
    let g = f.profile.as_ref().unwrap();
    for s in 0..g.nodes.len() - 1 {
        for j in 0..20 { let p = g.point(s, j as f64 / 20.0); println!("c {} {} {}", p[0], p[1], j); }
    }
    for i in 0..r.region.len() {
        let own = r.region[i] as usize == k;
        if !own && !(n[r.region[i] as usize] == 1 && r.mesh.adj[i].iter().any(|&j| r.region[j as usize] as usize == k)) { continue; }
        for p in r.mesh.tri(i) {
            let q = f.local(p);
            let (sn, cs) = (f.s[0] * q[2]).sin_cos();
            println!("{} {} {} 0", if own { "p" } else { "x" }, cs * q[0] + sn * q[1], cs * q[1] - sn * q[0]);
        }
    }
}
