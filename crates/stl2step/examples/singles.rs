//! Development aid: crumbs of one or two triangles and how well the neighbouring surfaces would take them.
use stl2step::{convert, stl, Options};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = stl::parse(&std::fs::read(&a[1]).unwrap()).unwrap();
    let every: usize = a.get(2).map_or(1, |s| s.parse().unwrap());
    let r = convert(&t, &Options::default(), "x").unwrap();
    let m = &r.mesh;
    let mut n = vec![0; r.surfaces.len()];
    r.region.iter().for_each(|&k| n[k as usize] += 1);
    let crumbs = (0..m.t.len()).filter(|&i| n[r.region[i] as usize] <= 2);
    for i in crumbs.step_by(every) {
        let mut s = String::new();
        for (k, &j) in m.adj[i].iter().enumerate() {
            let Some(&b) = r.region.get(j as usize) else { continue };
            let f = &r.surfaces[b as usize];
            let edge = m.normal[i].dot(m.normal[j as usize]);
            s += &format!(" [{b} {} x{} {:.4} n {:.2} edge {edge:.2}]", f.kind.name(), n[b as usize], f.max_dist(&m.tri(i)), f.sign * f.eval(m.centroid[i]).1.dot(m.normal[i]));
            let _ = k;
        }
        println!("{i} h {:.4}{s}", m.height[i]);
    }
}
