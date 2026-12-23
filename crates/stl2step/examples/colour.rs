//! Development aid: writes "x y z" vertices, triangles and region kinds for
//! rendering.  cargo run --release --example colour -- part.stl out.txt [tol]
use std::fmt::Write;
use stl2step::{convert, stl, Options};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let tri = stl::parse(&std::fs::read(&a[1]).map_err(|e| e.to_string())?)?;
    let opt = Options { tolerance: a.get(3).and_then(|t| t.parse().ok()), ..Default::default() };
    let r = convert(&tri, &opt, "x")?;
    let mut s = format!("{} {}\n", r.mesh.v.len(), r.mesh.t.len());
    r.mesh.v.iter().for_each(|p| writeln!(s, "{} {} {}", p[0], p[1], p[2]).unwrap());
    for (i, t) in r.mesh.t.iter().enumerate() {
        let k = r.region[i];
        writeln!(s, "{} {} {} {} {}", t[0], t[1], t[2], k, r.surfaces[k as usize].kind as usize).unwrap();
    }
    std::fs::write(&a[2], s).map_err(|e| e.to_string())
}
