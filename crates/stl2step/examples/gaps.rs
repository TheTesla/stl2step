//! Development aid: lists the contours farthest away from their surfaces.
use stl2step::{convert, stl, Options};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let tri = stl::parse(&std::fs::read(&a[1]).map_err(|e| e.to_string())?)?;
    let opt = Options { tolerance: a.get(2).and_then(|t| t.parse().ok()), ..Default::default() };
    let r = convert(&tri, &opt, "x")?;
    let mut out = Vec::new();
    for f in &r.brep.faces {
        let s = &r.surfaces[f.surface];
        for &(e, _) in f.loops.iter().flatten() {
            let ed = &r.brep.edges[e];
            let (g, at) = (0..=40)
                .map(|i| (s.dist(ed.curve.at(i as f64 / 40.0)), i))
                .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
            let v = ed.ends.map(|v| s.dist(r.brep.vertices[v]));
            let l = (ed.curve.at(1.0) - ed.curve.at(0.0)).norm();
            out.push((g, format!("edge {e} {} len {l:.3} on {} {} at {at}/40 ends {:.4} {:.4}", ed.curve.name(), f.surface, s.kind.name(), v[0], v[1])));
        }
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("tolerance {:.4}, edges above 3x: {} of {}", r.report.tolerance, out.iter().filter(|o| o.0 > 3.0 * r.report.tolerance).count(), out.len());
    out.iter().take(25).for_each(|o| println!("{:.4} {}", o.0, o.1));
    Ok(())
}
