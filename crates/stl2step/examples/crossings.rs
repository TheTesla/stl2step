//! Development aid: contours that still cross each other in the result.
use stl2step::{convert, stl, Options};
fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let r = convert(&stl::parse(&std::fs::read(&a[1]).map_err(|e| e.to_string())?)?, &Options::default(), "x")?;
    let bad = r.brep.crossings(&r.brep.faces.iter().collect::<Vec<_>>(), &r.surfaces);
    for (k, f) in r.brep.faces.iter().enumerate() {
        let hit: Vec<_> = f.loops.iter().flatten().filter(|e| bad.contains(&e.0)).map(|e| (e.0, r.brep.edges[e.0].curve.name())).collect();
        if !hit.is_empty() {
            println!("face {} {} loops {} crossing {hit:?}", k + 1, r.surfaces[f.surface].kind.name(), f.loops.len());
        }
    }
    println!("{} edges", bad.len());
    Ok(())
}
