//! Reverse engineering of STL meshes into compact, meaningful STEP files.
//!
//! See [`pipeline::convert`] for the entry point.

pub mod blend;
pub mod brep;
pub mod coaxial;
pub mod curve;
pub mod distance;
pub mod general;
pub mod linalg;
pub mod merge;
pub mod mesh;
pub mod pair;
pub mod pattern;
pub mod pipeline;
pub mod segment;
pub mod spline;
pub mod step;
pub mod stl;
pub mod surface;

pub use pipeline::{convert, Options, Output, Report};
