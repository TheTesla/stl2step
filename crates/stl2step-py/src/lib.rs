//! Python module `stl2step._core`.
//!
//! Arrays cross the border as raw bytes, `numpy.frombuffer` turns them into
//! arrays.  This keeps the binary independent of the numpy version.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use stl2step::linalg::V3;
use stl2step::mesh::NONE;
use stl2step::step::describe;
use stl2step::surface::Kind;

fn floats(data: &[u8], group: usize) -> PyResult<Vec<f64>> {
    if data.len() % (8 * group) != 0 {
        return Err(PyValueError::new_err("array has the wrong size"));
    }
    Ok(data.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap())).collect())
}

fn points(data: &[u8]) -> PyResult<Vec<V3>> {
    Ok(floats(data, 3)?.chunks_exact(3).map(|p| V3([p[0], p[1], p[2]])).collect())
}

fn triangles(data: &[u8]) -> PyResult<Vec<[V3; 3]>> {
    let p = points(data)?;
    if p.len() % 3 != 0 {
        return Err(PyValueError::new_err("array has the wrong size"));
    }
    Ok(p.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect())
}

fn bytes<'py, const N: usize>(py: Python<'py>, it: impl Iterator<Item = [u8; N]>) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &it.flatten().collect::<Vec<u8>>())
}

/// Names of all surface kinds, the most special first.
#[pyfunction]
fn kinds() -> Vec<&'static str> {
    Kind::ALL.iter().map(|k| k.name()).collect()
}

/// Converts triangles (float64, shape n x 3 x 3, as bytes).
#[pyfunction]
fn convert<'py>(
    py: Python<'py>,
    data: &[u8],
    tolerance: Option<f64>,
    max_angle: f64,
    kinds: Vec<String>,
    construction: bool,
    name: &str,
    time: String,
) -> PyResult<Bound<'py, PyDict>> {
    let tri = triangles(data)?;
    let kinds = kinds
        .iter()
        .map(|n| Kind::ALL.into_iter().find(|k| k.name() == n).ok_or(format!("unknown surface kind: {n}")))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyValueError::new_err)?;
    let opt = stl2step::Options { tolerance, max_angle, kinds, construction, time };
    let r = py.detach(|| stl2step::convert(&tri, &opt, name)).map_err(PyValueError::new_err)?;

    let report = PyDict::new(py);
    let p = &r.report;
    report.set_item("triangles", p.triangles)?;
    report.set_item("closed", p.closed)?;
    report.set_item("volume", p.volume)?;
    report.set_item("area", p.area)?;
    report.set_item("tolerance", p.tolerance)?;
    report.set_item("single_triangles", p.single_triangles)?;
    report.set_item("max_deviation", p.max_deviation)?;
    let dict = |items: Vec<(&str, f64)>, whole: bool| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in items {
            if whole {
                d.set_item(k, v as u64)?;
            } else {
                d.set_item(k, v)?;
            }
        }
        Ok(d)
    };
    report.set_item("surfaces", dict(p.surfaces.iter().map(|s| (s.0, s.1 as f64)).collect(), true)?)?;
    report.set_item("curves", dict(p.curves.iter().map(|s| (*s.0, *s.1 as f64)).collect(), true)?)?;
    report.set_item("seconds", dict(p.seconds.clone(), false)?)?;

    let surfaces = r
        .surfaces
        .iter()
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("kind", s.kind.name())?;
            d.set_item("label", describe(s))?;
            d.set_item("origin", s.c.0)?;
            d.set_item("axis", s.z.0)?;
            d.set_item("x_axis", s.x.0)?;
            d.set_item("parameters", s.s)?;
            d.set_item("outward", s.sign > 0.0)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;

    let patterns = p
        .patterns
        .iter()
        .map(|x| {
            let d = PyDict::new(py);
            d.set_item("kind", x.kind)?;
            d.set_item("label", &x.label)?;
            d.set_item("count", x.count)?;
            d.set_item("origin", x.c.0)?;
            d.set_item("axis", x.z.0)?;
            d.set_item("values", dict(x.values.clone(), false)?)?;
            d.set_item("surfaces", x.surfaces.clone())?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;

    let m = &r.mesh;
    let out = PyDict::new(py);
    out.set_item("patterns", patterns)?;
    out.set_item("step", &r.step)?;
    out.set_item("report", report)?;
    out.set_item("surfaces", surfaces)?;
    out.set_item("vertices", bytes(py, m.v.iter().flat_map(|p| p.0).map(f64::to_ne_bytes)))?;
    out.set_item("triangles", bytes(py, m.t.iter().flatten().map(|&i| (i as i64).to_ne_bytes())))?;
    let open = |i: u32| if i == NONE { -1 } else { i as i64 };
    out.set_item("adjacency", bytes(py, m.adj.iter().flatten().map(|&i| open(i).to_ne_bytes())))?;
    out.set_item("body", bytes(py, m.body.iter().map(|&i| (i as i64).to_ne_bytes())))?;
    out.set_item("region", bytes(py, r.region.iter().map(|&i| (i as i64).to_ne_bytes())))?;
    Ok(out)
}

/// Distance of points (n x 3) to the nearest of the triangles (n x 3 x 3).
#[pyfunction]
fn distance<'py>(py: Python<'py>, pts: &[u8], data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let (p, t) = (points(pts)?, triangles(data)?);
    let d = py.detach(|| stl2step::distance::to_triangles(&p, &t));
    Ok(bytes(py, d.into_iter().map(f64::to_ne_bytes)))
}

/// One byte per point: inside the closed triangle mesh?
#[pyfunction]
fn inside<'py>(py: Python<'py>, pts: &[u8], data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let (p, t) = (points(pts)?, triangles(data)?);
    let r = py.detach(|| stl2step::distance::inside(&p, &t));
    Ok(bytes(py, r.into_iter().map(|b| [b as u8])))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(kinds, m)?)?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(distance, m)?)?;
    m.add_function(wrap_pyfunction!(inside, m)?)?;
    Ok(())
}
