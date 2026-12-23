//! Edges and faces around a point: `near part.stl x y z radius`.
use stl2step::{linalg::V3, pipeline::{convert, Options}, stl};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<f64>().unwrap();
    let c = V3([n(2), n(3), n(4)]);
    let r = convert(&stl::parse(&std::fs::read(&a[1]).unwrap()).unwrap(), &Options::default(), "x").unwrap();
    let b = &r.brep;
    for (i, &v) in b.vertices.iter().enumerate() {
        if (v - c).norm() < n(5) {
            println!("vertex {i} {:?}", v.0);
        }
    }
    for (i, e) in b.edges.iter().enumerate() {
        if e.ends.iter().any(|&v| (b.vertices[v] - c).norm() < n(5)) {
            let f: Vec<_> = b.faces.iter().enumerate().flat_map(|(k, f)| f.loops.iter().map(move |l| (k, l)))
                .filter(|(_, l)| l.iter().any(|x| x.0 == i)).map(|(k, l)| (k, l.len(), r.surfaces[b.faces[k].surface].kind.name())).collect();
            println!("edge {i} {:?} {} {:?}", e.ends, e.curve.name(), f);
        }
    }
}
