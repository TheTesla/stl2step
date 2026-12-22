//! STL input (binary and ASCII).

use crate::linalg::{v3, V3};

/// Parses an STL file into triangles.
pub fn parse(data: &[u8]) -> Result<Vec<[V3; 3]>, String> {
    let ascii = data.trim_ascii_start().get(..5).is_some_and(|s| s.eq_ignore_ascii_case(b"solid"));
    let mut tri = Vec::new();
    // Binary files may start with "solid" too, so the size decides first.
    if data.len() >= 84 {
        let n = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
        let need = 84 + 50 * n;
        if n > 0 && (data.len() == need || (!ascii && data.len() > need)) {
            tri.reserve(n);
            for rec in data[84..need].chunks_exact(50) {
                let f = |i: usize| f32::from_le_bytes(rec[i..i + 4].try_into().unwrap()) as f64;
                tri.push([0, 1, 2].map(|k| v3(f(12 + 12 * k), f(16 + 12 * k), f(20 + 12 * k))));
            }
        }
    }
    if tri.is_empty() && ascii {
        let text = String::from_utf8_lossy(data);
        let mut pts = Vec::new();
        let mut it = text.split_ascii_whitespace();
        while let Some(w) = it.next() {
            if w.eq_ignore_ascii_case("vertex") {
                let mut p = V3::ZERO;
                for k in 0..3 {
                    p[k] = it.next().and_then(|s| s.parse().ok()).ok_or("invalid vertex in ASCII STL")?;
                }
                pts.push(p);
            }
        }
        if pts.len() % 3 != 0 {
            return Err("ASCII STL is incomplete".into());
        }
        tri = pts.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    }
    if tri.is_empty() {
        return Err("not a valid STL file, or it contains no triangles".into());
    }
    if tri.iter().flatten().any(|p| !p.is_finite()) {
        return Err("file contains non-finite coordinates".into());
    }
    Ok(tri)
}
