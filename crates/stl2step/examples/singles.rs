//! Development aid: single triangles enclosed by a helical face and the profile next to them.
use stl2step::{convert, stl, Options};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = stl::parse(&std::fs::read(&a[1]).unwrap()).unwrap();
    let r = convert(&t, &Options::default(), "x").unwrap();
    let m = &r.mesh;
    let mut n = vec![0; r.surfaces.len()];
    r.region.iter().for_each(|&k| n[k as usize] += 1);
    let mut c = 0;
    for i in 0..m.t.len() {
        if n[r.region[i] as usize] != 1 { continue; }
        c += 1;
        if c % 16 != 0 { continue; }
        let f = &r.surfaces[r.region[m.adj[i][0] as usize] as usize];
        if f.kind.name() != "helical" { continue; }
        let q = f.local(m.centroid[i]);
        let (sn, cs) = (f.s[0] * q[2]).sin_cos();
        let (x, y) = (cs * q[0] + sn * q[1], cs * q[1] - sn * q[0]);
        let g = f.profile.as_ref().unwrap();
        let (d, u, v) = g.distance(x, y);
        // brute force foot point
        let mut b = (1e9, 0, 0.0);
        for s in 0..g.nodes.len() - 1 { for j in 0..=200 { let w = j as f64 / 200.0; let p = g.point(s, w); let e = (p[0] - x).hypot(p[1] - y); if e < b.0 { b = (e, s, w); } } }
        let tl = g.slope(b.1, b.2);
        let l = tl[0].hypot(tl[1]);
        let len: Vec<String> = (b.1.saturating_sub(2)..(b.1 + 3).min(g.nodes.len() - 1)).map(|s| format!("{:.4}", (g.nodes[s + 1].p[0] - g.nodes[s].p[0]).hypot(g.nodes[s + 1].p[1] - g.nodes[s].p[1]))).collect();
        println!("{i} r {:.3} phi {:.3} d {d:.5} n {u:.2} {v:.2} | brute {:.5} seg {}/{} w {:.2} n {:.2} {:.2} speed {l:.2} | lengths {len:?}", x.hypot(y), y.atan2(x), b.0, b.1, g.nodes.len() - 1, b.2, tl[1] / l, -tl[0] / l);
    }
}
