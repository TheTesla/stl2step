//! Development aid: largest distance of the vertices to the surface of their region.
use stl2step::{convert, stl, Options};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = stl::parse(&std::fs::read(&a[1]).unwrap()).unwrap();
    let r = convert(&t, &Options::default(), "x").unwrap();
    let m = &r.mesh;
    for (k, f) in r.surfaces.iter().enumerate() {
        let mut v: Vec<(f64, usize)> = (0..m.t.len()).filter(|&i| r.region[i] as usize == k).map(|i| (f.max_dist(&m.tri(i)), i)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        if v.len() < 12 { continue; }
        println!("{k} {} n {} nodes {} max {:.2e} median {:.2e} at {:?}", f.kind.name(), v.len(), f.profile.as_ref().map_or(0, |p| p.nodes.len()), v[0].0, v[v.len() / 2].0, m.centroid[v[0].1].0);
    }
}
