//! The complete conversion: triangles in, STEP text and report out.

use crate::brep::{self, Brep};
use crate::general::{cost, freeform, refit, sweeps, FACET};
use crate::linalg::V3;
use crate::merge::{merge, Candidate};
use crate::mesh::{Mesh, NONE};
use crate::pattern::{self, Pattern};
use crate::segment::{is_member, fit_patch, flatten, grow, has_evidence, segment, smooth_components, Facets, Params, Patch};
use crate::step::{self, describe, Extra};
use crate::surface::{Surface, *};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::time::Instant;

/// Conversion settings.
#[derive(Clone, Debug)]
pub struct Options {
    /// Largest accepted deviation in file units.  None: only the rounding
    /// noise of the file.  Larger values merge small details into fewer and
    /// more meaningful surfaces.
    pub tolerance: Option<f64>,
    /// Largest angle (degrees) between facets of one smooth surface.
    pub max_angle: f64,
    /// Kinds to look for.
    pub kinds: Vec<Kind>,
    /// Write axes and centre points.
    pub construction: bool,
    /// Time stamp for the file header.
    pub time: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            tolerance: None,
            max_angle: 31.0,
            kinds: Kind::ALL.to_vec(),
            construction: true,
            time: String::new(),
        }
    }
}

/// What was found and how well it fits the mesh.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub triangles: usize,
    pub closed: bool,
    pub volume: f64,
    pub area: f64,
    pub tolerance: f64,
    pub surfaces: Vec<(&'static str, usize)>,
    pub single_triangles: usize,
    pub curves: BTreeMap<&'static str, usize>,
    /// Largest distance of a mesh vertex from its surface.
    pub max_deviation: f64,
    /// Seconds per stage.
    pub seconds: Vec<(&'static str, f64)>,
    /// Threads, toothed profiles, circular and linear arrays.
    pub patterns: Vec<Pattern>,
}

/// Everything the conversion produces.
pub struct Output {
    pub step: String,
    pub report: Report,
    pub mesh: Mesh,
    /// Surface number per triangle.
    pub region: Vec<u32>,
    pub surfaces: Vec<Surface>,
    pub brep: Brep,
}

/// Converts a triangle soup.
pub fn convert(tri: &[[V3; 3]], opt: &Options, name: &str) -> Result<Output, String> {
    if opt.tolerance.is_some_and(|t| !(t > 0.0)) {
        return Err("tolerance must be positive".into());
    }
    if !(opt.max_angle > 0.0 && opt.max_angle < 90.0) {
        return Err("max_angle must be between 0 and 90 degrees".into());
    }
    let mut clock = Instant::now();
    let mut seconds = Vec::new();
    let mut lap = |name| {
        let t = clock.elapsed().as_secs_f64();
        match seconds.iter_mut().find(|x: &&mut (&'static str, f64)| x.0 == name) {
            Some(x) => x.1 += t,
            None => seconds.push((name, t)),
        }
        clock = Instant::now();
    };
    let (mut lo, mut hi) = (V3([f64::INFINITY; 3]), V3([f64::NEG_INFINITY; 3]));
    for &p in tri.iter().flatten() {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let far = lo.0.iter().chain(&hi.0).fold(0.0, |a: f64, b| a.max(b.abs()));
    // rounding error of float32 coordinates and of six digit ASCII files
    let noise = 3e-7 * (hi - lo).norm().max(0.5 * far);
    let max_angle = opt.max_angle.to_radians();
    let mut enabled = [false; 12];
    opt.kinds.iter().for_each(|&k| enabled[k as usize] = true);
    // Genuine surfaces fit within the rounding noise, whatever the user allows
    // in addition.  So they are searched first and exactly.
    let user = opt.tolerance.map(|t| t.max(noise));
    let tol = user.map_or(10.0 * noise, |t| t.min(10.0 * noise));
    let mut p = Params { noise, tol, loose: false, max_angle, enabled };

    let mut m = Mesh::build(tri, noise, max_angle)?;
    lap("mesh");
    let fac = Facets::find(&m, 2.0 * noise);
    let (special, planes) = segment(&m, &fac, &p);
    lap("special surfaces");
    let mut seg = Segmentation::new(&m, special, planes);
    seg.join_planes(&m, &p);
    seg.certify(&m, &p);
    seg.coaxial(&m, &p);
    seg.join_equal(&m, &p);
    seg.sharpen(&m, &p);
    // the profile of a sweep is only an approximation, more digits than the mesh
    // can tell would break it into pieces
    p.tol = p.tol.max(0.002 * m.grid);
    seg.sweep(&m, &fac, &p);
    if m.grid > 0.0 {
        seg.join_equal(&m, &p);
    }
    lap("swept surfaces");
    seg.roundings(&m, &p);
    seg.sharpen(&m, &p);
    seg.blend(&mut m, &fac, &p);
    lap("sharp edges");
    if let Some(t) = user.or_else(|| seg.automatic(&m, &fac, &p)).filter(|&t| t > 12.0 * noise) {
        (p.tol, p.loose) = (t, true);
        seg.dissolve(&m, &fac, &p);
        seg.blend(&mut m, &fac, &p);
        // facets as they are; merging decides what belongs together
        let exact = Params { loose: false, tol: 10.0 * noise, ..p };
        let rest = flatten(&m, &fac, &mut seg.free(), &exact);
        seg.unite(&m, rest, &p);
        lap("merging");
        seg.sweep(&m, &fac, &p);
        seg.absorb(&m, &p);
        seg.specialise(&m, &p);
        lap("tolerant sweeps");
        for g in flatten(&m, &fac, &mut seg.free(), &exact) {
            seg.put(g);
        }
        seg.close_creases(&m, &p);
        seg.sweep_crumbs(&m, &p);
        seg.close_creases(&m, &p);
        seg.tidy(&m, &p);
        for _ in 0..4 {
            let bad = brep::misfits(&m, &seg.region, &seg.surf, &p);
            let bad: Vec<u32> = bad.into_iter().filter(|&i| !seg.fixed[seg.region[i as usize] as usize]).collect();
            if bad.is_empty() {
                break;
            }
            bad.iter().for_each(|&i| seg.region[i as usize] = NONE);
            for g in flatten(&m, &fac, &mut seg.free(), &exact) {
                seg.put(g);
            }
        }
    } else {
        seg.dissolve(&m, &fac, &p);
        for g in freeform(&m, &fac, &seg.free(), &p) {
            seg.put(g);
        }
        for g in flatten(&m, &fac, &mut seg.free(), &p) {
            seg.put(g);
        }
        lap("freeform surfaces");
        // contours move onto the true edges and are checked like tolerant ones
        p.loose = m.grid > 0.0;
    }
    let tol = p.tol;
    let mut round = 0;
    type Round = (Vec<u32>, Vec<Surface>, Vec<Vec<u32>>, Vec<Vec<V3>>, brep::Brep);
    let mut best: Option<((usize, usize), Round)> = None;
    let mut before: Vec<u32> = Vec::new();
    let (region, mut surf, groups, points, brep) = loop {
        if p.loose {
            // what a round has released must not come back in the next one
            if round == 0 {
                seg.islands(&m, &p);
            }
            seg.swallow(&m, &p, if round == 0 { 8.0 } else { 3.0 });
        }
        let (region, mut surf) = connected(&m, seg.region.clone(), seg.surf.clone());
        let mut groups = vec![Vec::new(); surf.len()];
        region.iter().enumerate().for_each(|(i, &r)| groups[r as usize].push(i as u32));
        let mut points: Vec<Vec<V3>> = groups.iter().map(|g| m.points(g)).collect();
        if m.grid > 0.0 {
            // facets that cut off an edge also have vertices of the other surface
            for (s, q) in surf.iter().zip(&mut points) {
                let on: Vec<V3> = q.iter().copied().filter(|&q| s.dist(q) <= 2.0 * p.tol).collect();
                if on.len() >= 3 && 2 * on.len() >= q.len() {
                    *q = on;
                }
            }
        }
        if p.loose {
            surf.par_iter_mut().zip(&groups).zip(&points).for_each(|((s, g), q)| {
                if let Some(n) = refit(s, &m, g, q, p.tol) {
                    *s = n;
                }
            });
        }
        clean(&mut surf, &points, &groups, &p);
        lap("clean-up");
        let (brep, bad, broken) = brep::build(&m, &region, &surf, &p);
        lap("contours");
        round += 1;
        // Taking a surface apart does not always help: the best round counts.
        // Faces and triangles in question are both pieces that are too many.
        let score = (broken, brep.faces.len() + bad.len());
        let done = bad.is_empty() || bad == before || round > 5;
        if best.as_ref().is_none_or(|b| score < b.0) {
            best = Some((score, (region.clone(), surf, groups.clone(), points, brep)));
        }
        if done {
            break best.unwrap().1;
        }
        // small surfaces that fail twice are accidental
        before = bad.clone();
        let mut bad = bad;
        if round > 1 {
            let fail: std::collections::HashSet<u32> = bad.iter().map(|&i| region[i as usize]).collect();
            bad.extend(fail.iter().map(|&r| &groups[r as usize]).filter(|g| g.len() <= 60).flatten());
        }
        // a neighbour may take them, the last resort are facets
        for &i in &bad {
            let i = i as usize;
            let own = seg.region[i];
            let fits = |r: u32| {
                let s = &seg.surf[r as usize];
                s.max_dist(&m.tri(i)) <= 3.0 * p.tol
                    && (m.height[i] < 4.0 * p.tol || s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.8)
            };
            let mut near = m.adj[i].iter().filter(|&&j| j != NONE).map(|&j| seg.region[j as usize]);
            seg.region[i] = near.find(|&r| r != NONE && r != own && fits(r)).unwrap_or(NONE);
        }
        // what was released together may well be one patch
        if round < 3 && m.grid > 0.0 {
            for g in freeform(&m, &fac, &seg.free(), &p) {
                seg.put(g);
            }
        }
        for g in flatten(&m, &fac, &mut seg.free(), &Params { loose: false, tol: 10.0 * noise, ..p }) {
            seg.put(g);
        }
    };
    let (patterns, sketches) = pattern::find(&m, &surf, &groups, &points, tol);
    let mut extra = Vec::new();
    if opt.construction {
        extra = construction(&surf, &points, tol);
        extra.extend(sketches);
    }
    lap("patterns");
    // surfaces have to reach their contours, not only their mesh points
    let mut points = points;
    for f in &brep.faces {
        for &(e, _) in f.loops.iter().flatten() {
            points[f.surface].extend(brep.edges[e].curve.sample(16));
        }
    }
    for f in &brep.faces {
        let edge = |&(e, fwd): &(usize, bool)| {
            let mut q = brep.edges[e].curve.sample(8);
            if !fwd {
                q.reverse();
            }
            q
        };
        let loops: Vec<Vec<V3>> = f.loops.iter().map(|l| l.iter().flat_map(edge).collect()).collect();
        turn_poles(&mut surf[f.surface], &loops);
    }
    for (s, q) in surf.iter_mut().zip(&points) {
        turn_seam(s, q);
        if s.kind == Extrusion {
            // the profile may lie anywhere along the direction
            let [a, b] = range(q, s.c, s.z);
            s.c += s.z * (0.5 * (a + b));
        }
        if let Some(f) = s.field.clone() {
            let q: Vec<[f64; 2]> = q.iter().map(|&q| s.params(q)).collect();
            let ext = |k: usize| q.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |r, q| [r[0].min(q[k]), r[1].max(q[k])]);
            let (x, y) = (ext(0), ext(1));
            let mut f = (*f).clone();
            f.cover([x[0] - tol, y[0] - tol], [x[1] + tol, y[1] + tol]);
            s.field = Some(std::sync::Arc::new(f));
        }
        if s.kind == Extrusion && s.profile.as_ref().is_some_and(|f| !f.closed) {
            let q: Vec<[f64; 2]> = q.iter().map(|&q| s.local(q)).map(|q| [q[0], q[1]]).collect();
            let mut f = (**s.profile.as_ref().unwrap()).clone();
            f.cover(&q, 5.0 * tol);
            s.profile = Some(std::sync::Arc::new(f));
        }
    }
    let spans: Vec<step::Span> = surf.iter().zip(&points).map(|(s, p)| step::Span::new(s, p, tol)).collect();
    let step = step::write(&brep, &surf, &m, &extra, tol, name, &spans, &opt.time);
    lap("step");

    let mut curves = BTreeMap::new();
    brep.edges.iter().for_each(|e| *curves.entry(e.curve.name()).or_insert(0) += 1);
    let report = Report {
        triangles: m.t.len(),
        closed: m.closed(),
        volume: m.volume(),
        area: m.area.iter().sum(),
        tolerance: tol,
        surfaces: Kind::ALL
            .iter()
            .map(|&k| (k.name(), surf.iter().filter(|s| s.kind == k).count()))
            .filter(|x| x.1 > 0)
            .collect(),
        single_triangles: groups.iter().zip(&surf).filter(|(g, s)| g.len() == 1 && s.kind == Plane).count(),
        curves,
        max_deviation: surf.iter().zip(&points).map(|(s, p)| s.max_dist(p)).fold(0.0, f64::max),
        seconds,
        patterns,
    };
    Ok(Output { step, report, mesh: m, region, surfaces: surf, brep })
}

fn range(p: &[V3], c: V3, z: V3) -> [f64; 2] {
    p.iter().map(|&q| (q - c).dot(z)).fold([f64::INFINITY, f64::NEG_INFINITY], |r, h| [r[0].min(h), r[1].max(h)])
}

/// Assignment of triangles to surfaces while it is still changing.
struct Segmentation {
    region: Vec<u32>,
    surf: Vec<Surface>,
    /// Certain planes, which nothing may replace.
    fixed: Vec<bool>,
}

impl Segmentation {
    /// The first `planes` patches are certain planes.
    fn new(m: &Mesh, patches: Vec<Patch>, planes: usize) -> Self {
        let mut s = Segmentation { region: vec![NONE; m.t.len()], surf: Vec::new(), fixed: Vec::new() };
        patches.into_iter().for_each(|g| s.put(g));
        s.fixed[..planes].fill(true);
        s
    }

    /// Marks closed form surfaces of an iso-surface mesh as certain.
    ///
    /// Its vertices are exact and numerous, so a cylinder that fits many of them
    /// within the rounding noise is genuine.  Kinds with more parameters also
    /// follow a part of any smooth surface; those patches end in the middle of it.
    fn certify(&mut self, m: &Mesh, p: &Params) {
        if m.grid == 0.0 {
            return;
        }
        let c_max = (0.7 * p.max_angle).cos();
        let mut groups = vec![Vec::new(); self.surf.len()];
        self.region.iter().enumerate().filter(|x| *x.1 != NONE).for_each(|(i, &r)| groups[r as usize].push(i as u32));
        for (r, g) in groups.iter().enumerate() {
            let kind = self.surf[r].kind;
            if self.fixed[r] || kind >= Extrusion {
                continue;
            }
            // Rounding is spread evenly up to the noise, its mean square is a
            // third of that.  A patch that approximates another surface has
            // grown until it reached the tolerance, which is far more.
            let q = m.inner(g, |j| self.region[j] == r as u32);
            let mean = q.iter().map(|&q| self.surf[r].dist(q).powi(2)).sum::<f64>() / q.len().max(1) as f64;
            // more points than the seven parameters of the most general kind
            if q.len() > 7 && mean > p.noise.powi(2) / 3.0 {
                g.iter().for_each(|&i| self.region[i as usize] = NONE);
                continue;
            }
            if q.len() < 20 {
                continue;
            }
            let (mut all, mut open) = (0.0, 0.0);
            for &i in g {
                let t = m.tri(i as usize);
                for k in 0..3 {
                    let j = m.adj[i as usize][k];
                    if j != NONE && self.region[j as usize] == r as u32 {
                        continue;
                    }
                    let l = (t[(k + 1) % 3] - t[k]).norm();
                    all += l;
                    if j != NONE && self.region[j as usize] == NONE && m.normal[i as usize].dot(m.normal[j as usize]) > c_max {
                        open += l;
                    }
                }
            }
            self.fixed[r] = kind <= Sphere || open <= 0.35 * all;
        }
    }

    /// Freeform surfaces around the axes of the surfaces found so far.
    fn axes(&self, m: &Mesh, ok: impl Fn(usize) -> bool) -> Vec<Surface> {
        let size = self.sizes();
        let mut order: Vec<usize> = (0..self.surf.len()).filter(|&r| size[r] > 0 && ok(r)).collect();
        order.sort_by_key(|&r| std::cmp::Reverse(size[r]));
        crate::coaxial::axes(order.into_iter().map(|r| &self.surf[r]), m.size, 8)
    }

    /// One surface found in several areas becomes one patch.  A sweep or an
    /// uncertain patch that lies on a certain surface is a part of it as well.
    fn join_equal(&mut self, m: &Mesh, p: &Params) {
        let mut groups = vec![Vec::new(); self.surf.len()];
        self.region.iter().enumerate().filter(|x| *x.1 != NONE).for_each(|(i, &r)| groups[r as usize].push(i as u32));
        let mut order: Vec<usize> = (0..groups.len()).filter(|&r| !groups[r].is_empty()).collect();
        order.sort_by_key(|&r| (!self.fixed[r], std::cmp::Reverse(groups[r].len()), r));
        let points: Vec<Vec<V3>> = groups.iter().map(|g| m.points(g)).collect();
        for (k, &b) in order.iter().enumerate() {
            let t = &self.surf[b];
            // A sweep that lies mostly on something larger is no surface.  Points
            // of a CAD mesh tell nothing here, they are all on the borders.
            let guess = m.grid > 0.0 && !self.fixed[b] && t.kind >= Extrusion;
            let on = |a: usize| {
                let s = &self.surf[a];
                if !guess {
                    self.fixed[a] && self.fixed[b] && s.kind < Extrusion && s.kind == t.kind && points[b].iter().all(|&q| s.dist(q) <= p.tol)
                } else {
                    let tol = if s.kind < Extrusion { p.tol } else { 3.0 * p.tol.max(s.slack) };
                    2 * points[b].iter().filter(|&&q| s.dist(q) <= tol).count() > points[b].len()
                }
            };
            if let Some(&a) = order[..k].iter().find(|&&a| on(a)) {
                let to = if guess { NONE } else { a as u32 };
                groups[b].iter().for_each(|&i| self.region[i as usize] = to);
            }
        }
    }

    /// Surfaces of closed form around the axes that are certain.
    fn coaxial(&mut self, m: &Mesh, p: &Params) {
        let axes = self.axes(m, |r| self.fixed[r]);
        let known: Vec<Surface> = self.surf.iter().zip(&self.fixed).filter(|x| *x.1).map(|x| x.0.clone()).collect();
        // what follows from certain surfaces takes precedence over guesses
        for guesses in [false, true] {
            let open = |&r: &u32| r == NONE || guesses && !self.fixed[r as usize];
            let mut free: Vec<bool> = self.region.iter().map(open).collect();
            let mut found = crate::coaxial::coaxial(m, &axes, &mut free, p);
            found.extend(crate::coaxial::corners(m, &known, &mut free, p));
            for g in found {
                self.put(g);
                *self.fixed.last_mut().unwrap() = true;
            }
        }
    }

    /// Certain surfaces go on behind whatever interrupts them.
    ///
    /// A thread between two flats consists of separate patches, and the points
    /// of the second one lie on the first one's surface.
    fn elsewhere(&mut self, m: &Mesh, p: &Params) {
        let size = self.sizes();
        let sure = |r: usize| size[r] > 0 && self.surf[r].kind < Blend && (self.fixed[r] || size[r] >= 300);
        let mut order: Vec<usize> = (0..self.surf.len()).filter(|&r| sure(r)).collect();
        order.sort_by_key(|&r| (self.surf[r].kind >= Extrusion, !self.fixed[r], std::cmp::Reverse(size[r]), r));
        let mut region = self.region.clone();
        let mut open: Vec<bool> = region.iter().map(|&r| r == NONE || !self.fixed[r as usize]).collect();
        for r in order {
            if self.surf[r].kind >= Extrusion {
                let own: Vec<u32> = (0..m.t.len() as u32).filter(|&i| region[i as usize] == r as u32).collect();
                if own.is_empty() {
                    continue; // a larger surface has taken all of it
                }
                let wide = crate::general::spread(&self.surf[r], m, &own, &open, p);
                if let Some(s) = crate::general::repeated(wide.as_ref().unwrap_or(&self.surf[r]), m, &own, p).or(wide) {
                    // triangles on the border may belong to a rounding instead
                    for i in own {
                        if !is_member(&s, m, i as usize, p.tol, p.max_angle) {
                            region[i as usize] = NONE;
                            open[i as usize] = true;
                        }
                    }
                    self.surf[r] = s;
                }
            }
            let s = &self.surf[r];
            let tol = p.tol.max(s.slack);
            // smaller guesses give way, larger ones do not
            let gives = |i: usize| open[i] && region[i] != r as u32 && (region[i] == NONE || 2 * size[region[i] as usize] < size[r]);
            let on: Vec<bool> = (0..m.t.len()).into_par_iter().map(|i| gives(i) && is_member(s, m, i, tol, p.max_angle)).collect();
            let mut seen = vec![false; m.t.len()];
            let mut more = 0;
            for i in 0..m.t.len() {
                if !on[i] || seen[i] {
                    continue;
                }
                let c = m.flood(i as u32, usize::MAX, |_, j| on[j]);
                c.iter().for_each(|&j| seen[j as usize] = true);
                if c.len() >= 30 && crate::segment::has_evidence(s, m, &c, tol) {
                    for &j in &c {
                        (region[j as usize], open[j as usize]) = (r as u32, false);
                    }
                    more += c.len();
                }
            }
            // what fits in places it was not made for is no guess any more
            self.fixed[r] |= 4 * more > size[r];
        }
        self.region = region;
    }

    /// Roundings along the edges between known surfaces.
    fn roundings(&mut self, m: &Mesh, p: &Params) {
        if m.grid == 0.0 {
            return;
        }
        self.elsewhere(m, p);
        // a rounding may be one of the sides of the next one
        for _ in 0..2 {
            let size = self.sizes();
            let sure = |r: usize| self.fixed[r] || size[r] >= 300 && self.surf[r].kind < Freeform;
            let known: Vec<(u32, Surface)> =
                (0..self.surf.len()).filter(|&r| size[r] > 0 && sure(r)).map(|r| (r as u32, self.surf[r].clone())).collect();
            let open: Vec<bool> = self.region.iter().map(|&r| r == NONE || !sure(r as usize)).collect();
            let found = crate::pair::roundings(m, &known, &self.region, &open, p);
            if found.is_empty() {
                break;
            }
            for g in found {
                self.put(g);
                *self.fixed.last_mut().unwrap() = true;
            }
        }
    }

    fn blend(&mut self, m: &mut Mesh, fac: &Facets, p: &Params) {
        // Small patches in a blend are accidental, larger ones may be as well.
        for most in [20, usize::MAX] {
            self.blend_over(most, m, fac, p);
        }
    }

    /// Blends over free triangles and uncertain patches with less than `most`
    /// inner vertices.
    fn blend_over(&mut self, most: usize, m: &mut Mesh, fac: &Facets, p: &Params) {
        if !self.region.contains(&NONE) {
            return;
        }
        let axes = self.axes(m, |_| true);
        let mut groups = vec![Vec::new(); self.surf.len()];
        self.region.iter().enumerate().filter(|x| *x.1 != NONE).for_each(|(i, &r)| groups[r as usize].push(i as u32));
        let small: Vec<bool> = (groups.iter().enumerate())
            .map(|(r, g)| {
                !self.fixed[r] && (self.surf[r].kind < Extrusion || most < usize::MAX)
                    && (most == usize::MAX || m.inner(g, |j| self.region[j] == r as u32).len() < most)
            })
            .collect();
        let open: Vec<bool> = (self.region.iter())
            .map(|&r| r == NONE || small[r as usize])
            .collect();
        for g in crate::blend::blends(m, fac, &axes, &open, p) {
            // that would only join patches that are described already
            if !g.1.iter().any(|&i| self.region[i as usize] == NONE) {
                continue;
            }
            // single defects of the mesh are put onto the surface
            let own: HashSet<u32> = g.1.iter().copied().collect();
            for v in m.vertex_ids(&g.1) {
                let q = m.v[v as usize];
                let (d, n) = g.0.eval(q);
                if d.abs() > p.tol && m.around(v as usize).iter().all(|i| own.contains(i) || open[*i as usize]) {
                    m.shift(v as usize, q - n * d);
                }
            }
            self.put(g);
            *self.fixed.last_mut().unwrap() = true;
        }
    }

    /// Divides the triangles across truncated edges and corners.
    ///
    /// Two patches may only meet where their surfaces meet.  In a corner with
    /// thin wedges the mesh connects surfaces that have nothing to do with each
    /// other there.  Every triangle takes the surface out of its neighbourhood
    /// for which its own distance and the distances of its borders from the
    /// intersection curves are least.
    fn settle(&mut self, m: &Mesh, free: &[usize]) {
        // distance of a point from the intersection curve of two surfaces
        let gap = |a: u32, b: u32, q: V3| {
            let [(d, n), (e, o)] = [a, b].map(|r| self.surf[r as usize].eval(q)).map(|(d, g)| (d, g.unit()));
            let c = n.dot(o);
            ((d * d + e * e - 2.0 * c * d * e).max(0.0) / (1.0 - c * c).max(1e-2)).sqrt()
        };
        let cost = |region: &[u32], i: usize, r: u32| {
            let t = m.tri(i);
            let border = |k: usize| {
                let j = m.adj[i][k];
                let o = if j == NONE { NONE } else { region[j as usize] };
                if o == NONE || o == r {
                    0.0
                } else {
                    gap(r, o, (t[k] + t[(k + 1) % 3]) * 0.5)
                }
            };
            self.surf[r as usize].dist(m.centroid[i]) + (0..3).map(border).sum::<f64>()
        };
        let mut region = self.region.clone();
        for _ in 0..20 {
            let mut changed = false;
            for &i in free {
                let old = region[i];
                let mut best = (cost(&region, i, old), old);
                for j in m.adj[i].iter().filter(|&&j| j != NONE) {
                    let r = region[*j as usize];
                    if r != NONE && r != old && r != best.1 {
                        let c = cost(&region, i, r);
                        // strictly less, or it might go on for ever
                        if c < best.0 * (1.0 - 1e-9) {
                            best = (c, r);
                        }
                    }
                }
                changed |= best.1 != old;
                region[i] = best.1;
            }
            if !changed {
                break;
            }
        }
        self.region = region;
    }

    /// Closes the edges an iso-surface mesh has truncated.
    ///
    /// The grid lines of such a mesh cut the true surfaces, so every vertex lies
    /// exactly on one of them, even in the facets that cut off an edge.  Patches
    /// without any vertex of their own are therefore no surfaces: a genuine
    /// chamfer would be cut by grid lines, too.  Their triangles go to the larger
    /// one of the surfaces that meet there.  As the rule is the same all along an
    /// edge, the new border is the last row of vertices of the smaller surface.
    fn sharpen(&mut self, m: &Mesh, p: &Params) {
        if m.grid == 0.0 {
            return;
        }
        let around = |v: usize| &m.vt[m.vs[v] as usize..m.vs[v + 1] as usize];
        let n = self.surf.len();
        let mut own = vec![0usize; n];
        for v in 0..m.v.len() {
            if let Some((&a, rest)) = around(v).split_first() {
                let r = self.region[a as usize];
                if r != NONE && rest.iter().all(|&j| self.region[j as usize] == r) {
                    own[r as usize] += 1;
                }
            }
        }
        let size = self.sizes();
        let real = |r: u32| r != NONE && own[r as usize] >= 3;
        let rank = |r: u32| (size[r as usize], r);
        // surfaces through every vertex, spreading from the recognised patches
        let mut on: Vec<Vec<u32>> = vec![Vec::new(); m.v.len()];
        for (v, on) in on.iter_mut().enumerate() {
            on.extend(around(v).iter().map(|&j| self.region[j as usize]).filter(|&r| real(r)));
            on.sort_unstable();
            on.dedup();
        }
        // Which surfaces are near spreads through all the open vertices, whether
        // they are on them or not: a chamfer narrower than the mesh shows up in
        // single vertices only.
        let open: Vec<bool> = (0..m.v.len()).map(|v| around(v).iter().any(|&j| !real(self.region[j as usize]))).collect();
        let mut open = open;
        for _ in 0..2 {
            let old = open.clone();
            (0..m.v.len()).for_each(|v| open[v] |= around(v).iter().any(|&j| m.t[j as usize].iter().any(|&w| old[w as usize])));
        }
        let mut near = on.clone();
        for _ in 0..8 {
            let old = near.clone();
            near.par_iter_mut().enumerate().filter(|x| open[x.0]).for_each(|(v, near)| {
                for &w in around(v).iter().flat_map(|&j| &m.t[j as usize]) {
                    near.extend(&old[w as usize]);
                }
                near.sort_unstable();
                near.dedup();
            });
        }
        on.par_iter_mut().zip(&near).enumerate().filter(|x| open[x.0]).for_each(|(v, (on, near))| {
            for &r in near {
                let s = &self.surf[r as usize];
                // profiles are approximations
                let tol = if s.kind < Extrusion { p.tol } else { 3.0 * p.tol.max(s.slack) };
                if !on.contains(&r) && s.dist(m.v[v]) <= tol {
                    on.push(r);
                }
            }
            on.sort_unstable();
        });
        // At a corner that ends in a thin wedge other surfaces lie in between.
        // The vertex tells by itself where it belongs, it is exact.
        if on.iter().any(|o| o.is_empty()) {
            let mut start: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (v, near) in near.iter().enumerate() {
                let mut r: Vec<u32> = around(v).iter().map(|&j| self.region[j as usize]).collect();
                r.sort_unstable();
                r.dedup();
                // vertices inside of the patch lead nowhere
                if near.len() > 1 || r.len() > 1 {
                    r.into_iter().filter(|&r| real(r)).for_each(|r| start[r as usize].push(v as u32));
                }
            }
            // every surface spreads over the mesh around it
            let hits: Vec<(u32, u32)> = (0..n as u32)
                .into_par_iter()
                .filter(|&r| real(r))
                .map_init(
                    || vec![u32::MAX; m.v.len()],
                    |seen, r| {
                        let mut out = Vec::new();
                        let mut ring: Vec<u32> = start[r as usize].clone();
                        ring.iter().for_each(|&v| seen[v as usize] = r);
                        for _ in 0..12 {
                            let mut next = Vec::new();
                            for &w in ring.iter().flat_map(|&v| around(v as usize)).flat_map(|&j| &m.t[j as usize]) {
                                if seen[w as usize] != r {
                                    seen[w as usize] = r;
                                    next.push(w);
                                    if on[w as usize].is_empty() && self.surf[r as usize].dist(m.v[w as usize]) <= p.tol {
                                        out.push((w, r));
                                    }
                                }
                            }
                            ring = next;
                        }
                        out
                    },
                )
                .flatten()
                .collect();
            hits.into_iter().for_each(|(v, r)| on[v as usize].push(r));
            on.iter_mut().for_each(|o| o.sort_unstable());
        }
        let mut todo = Vec::new();
        for i in 0..m.t.len() {
            if real(self.region[i]) {
                continue;
            }
            let at = m.t[i].map(|v| &on[v as usize]);
            if at.iter().any(|a| a.is_empty()) {
                continue;
            }
            let facing = |r: u32| {
                let s = &self.surf[r as usize];
                s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i])
            };
            let whole = at[0].iter().copied().filter(|r| at[1].contains(r) && at[2].contains(r) && facing(*r) > 0.7);
            let to = whole.max_by(|&a, &b| facing(a).total_cmp(&facing(b))).or_else(|| {
                // The nearest one.  This divides a truncated edge along its
                // bisector and leaves a strip for a chamfer hardly wider than
                // a cell, no matter how large the surfaces are.
                let far = |r: u32| self.surf[r as usize].dist(m.centroid[i]);
                at.iter().flat_map(|a| a.iter().copied()).min_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)))
            });
            todo.push((i, to.unwrap()));
        }
        let mut core: Vec<bool> = self.region.iter().map(|&r| real(r)).collect();
        for &(i, r) in &todo {
            self.region[i] = r;
        }
        self.settle(m, &todo.iter().map(|x| x.0).collect::<Vec<_>>());
        // splinters without connection to their surface go to a neighbour
        for _ in 0..6 {
            let mut reached = core.clone();
            let mut stack: Vec<usize> = (0..m.t.len()).filter(|&i| core[i]).collect();
            while let Some(i) = stack.pop() {
                for j in m.adj[i] {
                    if j != NONE && !reached[j as usize] && self.region[j as usize] == self.region[i] {
                        reached[j as usize] = true;
                        stack.push(j as usize);
                    }
                }
            }
            let lost: Vec<usize> = todo.iter().map(|x| x.0).filter(|&i| !reached[i]).collect();
            if lost.is_empty() {
                break;
            }
            for &(i, _) in &todo {
                core[i] = reached[i];
            }
            let mut change = Vec::new();
            for i in lost {
                let near = m.adj[i].iter().filter(|&&j| j != NONE && reached[j as usize]).map(|&j| self.region[j as usize]);
                let count = |r: u32| m.t[i].iter().filter(|&&v| on[v as usize].contains(&r)).count();
                // without a single common vertex it is a piece of its own
                if let Some(r) = near.filter(|&r| count(r) > 0).max_by_key(|&r| (count(r), rank(r))) {
                    change.push((i, r));
                }
            }
            change.into_iter().for_each(|(i, r)| self.region[i] = r);
        }
        // release accidental patches that lost some of their triangles
        let left = self.sizes();
        for r in &mut self.region {
            if *r != NONE && !real(*r) && left[*r as usize] < size[*r as usize] {
                *r = NONE;
            }
        }
    }

    /// Joins neighbouring certain planes that rounding has separated.
    fn join_planes(&mut self, m: &Mesh, p: &Params) {
        for _ in 0..4 {
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for i in 0..m.t.len() {
                for j in m.adj[i] {
                    let (a, b) = (self.region[i], if j == NONE { NONE } else { self.region[j as usize] });
                    let plane = |r: u32| r != NONE && self.surf[r as usize].kind == Plane;
                    let sure = a != b && plane(a) && plane(b) && (self.fixed[a as usize] || self.fixed[b as usize]);
                    if a < b && sure && m.normal[i].dot(m.normal[j as usize]) > 0.99 {
                        pairs.push((a, b));
                    }
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            let mut used = std::collections::HashSet::new();
            let mut changed = false;
            for (a, b) in pairs {
                if used.contains(&a) || used.contains(&b) {
                    continue;
                }
                let tris: Vec<u32> = (0..m.t.len() as u32).filter(|&i| [a, b].contains(&self.region[i as usize])).collect();
                let pts = m.points(&tris);
                let mut s = crate::surface::plane(&pts);
                if s.max_dist(&pts) <= 0.4 * p.tol {
                    s.sign = (s.z.dot(m.normal[tris[0] as usize])).signum();
                    self.surf[a as usize] = s;
                    self.fixed[a as usize] = true;
                    tris.iter().for_each(|&i| self.region[i as usize] = a);
                    used.extend([a, b]);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn put(&mut self, g: Patch) {
        g.1.iter().for_each(|&i| self.region[i as usize] = self.surf.len() as u32);
        self.surf.push(g.0);
        self.fixed.push(false);
    }

    /// Merges freeform patches, planes and the left-over facets `rest`.
    fn unite(&mut self, m: &Mesh, rest: Vec<Patch>, p: &Params) {
        let fixed = self.fixed.clone();
        let part = |k: usize, s: &Surface| fixed[k] || matches!(s.kind, Plane | Freeform);
        let mut own: Vec<Vec<u32>> = vec![Vec::new(); self.surf.len()];
        for (i, r) in self.region.iter_mut().enumerate() {
            if *r != NONE && part(*r as usize, &self.surf[*r as usize]) {
                own[*r as usize].push(i as u32);
                *r = NONE;
            }
        }
        let mut start: Vec<Candidate> = own
            .into_iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(k, t)| Candidate { patch: (self.surf[k].clone(), t), exact: fixed[k] })
            .collect();
        start.extend(rest.into_iter().map(|patch| Candidate { patch, exact: false }));
        for c in merge(m, start, p) {
            self.put(c.patch);
            *self.fixed.last_mut().unwrap() = c.exact;
        }
    }

    fn free(&self) -> Vec<bool> {
        self.region.iter().map(|&r| r == NONE).collect()
    }

    fn sizes(&self) -> Vec<usize> {
        let mut n = vec![0; self.surf.len()];
        self.region.iter().filter(|&&r| r != NONE).for_each(|&r| n[r as usize] += 1);
        n
    }

    /// Replaces or completes the special surfaces by swept and freeform ones.
    ///
    /// A swept surface wins if its description is shorter than that of all the
    /// surfaces and left-over facets it replaces (minimum description length).
    /// Directions of the certain surfaces, those of the largest first.
    fn directions(&self, m: &Mesh, certain: &[bool]) -> Vec<V3> {
        let mut area = vec![0.0; self.surf.len()];
        for (i, &r) in self.region.iter().enumerate().filter(|x| *x.1 != NONE) {
            area[r as usize] += m.area[i];
        }
        let mut order: Vec<usize> =
            (0..self.surf.len()).filter(|&r| (certain[r] || self.fixed[r]) && self.surf[r].kind != Sphere && area[r] > 0.0).collect();
        order.sort_by(|&a, &b| area[b].total_cmp(&area[a]));
        let mut out: Vec<V3> = Vec::new();
        for r in order {
            let z = self.surf[r].z;
            if out.len() < 12 && out.iter().all(|o| o.cross(z).norm() > 1e-3) {
                out.push(z);
            }
        }
        out
    }

    fn sweep(&mut self, m: &Mesh, fac: &Facets, p: &Params) {
        let certain = self.certain(m, p);
        let open: Vec<bool> = self.region.iter().map(|&r| r == NONE || !self.fixed[r as usize]).collect();
        let mut busy = vec![false; m.t.len()];
        for c in smooth_components(m, &open, p.max_angle) {
            let left: Vec<u32> = c.iter().copied().filter(|&i| self.region[i as usize] == NONE).collect();
            let mut r: Vec<u32> = c.iter().map(|&i| self.region[i as usize]).collect();
            r.sort_unstable();
            r.dedup();
            let swept = r.iter().filter(|&&r| r != NONE && self.surf[r as usize].kind >= Extrusion).count();
            if fac.count(&left) >= 4 || r.len() > 30 || swept > 1 {
                c.iter().for_each(|&i| busy[i as usize] = true);
            }
        }
        let known = self.directions(m, &certain);
        let mut found = sweeps(m, &busy, &known, p);
        // A sweep that mostly consists of one certain surface would be shorter,
        // but give away what is known exactly.  Sweep only what is around it.
        let mut around = vec![false; m.t.len()];
        let area = |t: &mut dyn Iterator<Item = u32>| t.map(|i| m.area[i as usize]).sum::<f64>();
        found.retain(|(_, tris)| {
            let sure = |i: u32| self.region[i as usize] != NONE && certain[self.region[i as usize] as usize];
            let mut share: HashMap<u32, f64> = HashMap::new();
            for &i in tris.iter().filter(|&&i| sure(i)) {
                *share.entry(self.region[i as usize]).or_default() += m.area[i as usize];
            }
            let most = share.values().fold(0.0, |a: f64, &b| a.max(b));
            let good = most < 0.5 * area(&mut tris.iter().copied());
            if !good {
                tris.iter().filter(|&&i| !sure(i)).for_each(|&i| around[i as usize] = true);
            }
            good
        });
        if around.contains(&true) {
            found.extend(sweeps(m, &around, &known, p));
        }
        for (s, tris) in found {
            let size = self.sizes();
            let mut hit: HashMap<u32, usize> = HashMap::new();
            tris.iter().for_each(|&i| *hit.entry(self.region[i as usize]).or_default() += 1);
            let left: Vec<u32> = tris.iter().copied().filter(|&i| self.region[i as usize] == NONE).collect();
            let mut old = FACET * fac.count(&left);
            hit.retain(|&r, n| r != NONE && 2 * *n > size[r as usize]);
            hit.retain(|&r, _| !self.fixed[r as usize]);
            old += hit.keys().map(|&r| cost(&self.surf[r as usize])).sum::<usize>();
            // What the sweep leaves over of them has to be described as well.
            // Triangles close to it will join it later.
            let off = |i: u32| s.max_dist(&m.tri(i as usize)) > 4.0 * p.tol;
            let mut own = vec![false; m.t.len()];
            tris.iter().for_each(|&i| own[i as usize] = true);
            let rest: Vec<u32> = (0..m.t.len() as u32)
                .filter(|&i| !own[i as usize] && hit.contains_key(&self.region[i as usize]) && off(i))
                .collect();
            // An outline of lines and arcs is a sweep as well, but planes and
            // cylinders say more.  A circle passes through any three points of a
            // profile, so it takes twice as many to tell.
            let mut parts: HashMap<u32, (f64, Vec<u32>)> = HashMap::new();
            for &i in &tris {
                let e = parts.entry(self.region[i as usize]).or_default();
                *e = (e.0 + m.area[i as usize], std::mem::take(&mut e.1));
                e.1.push(i);
            }
            parts.remove(&NONE);
            let whole: f64 = parts.values().map(|x| x.0).sum();
            let genuine = |r: u32, g: &[u32]| {
                let kind = self.surf[r as usize].kind;
                kind == Plane || kind <= Sphere && crate::general::positions(&s, &m.points(g), p.tol) >= 6
            };
            parts.retain(|&r, x| genuine(r, &x.1));
            let told: f64 = parts.values().map(|x| x.0).sum();
            // single facets between the arcs are the lines
            if m.grid == 0.0 && !p.loose && told > 0.9 * whole && fac.count(&left) <= parts.len() + 1 {
                continue;
            }
            if cost(&s) + FACET * fac.count(&rest) < old {
                let mut s = s;
                if m.grid > 0.0 && s.profile.as_ref().is_some_and(|c| !c.closed) {
                    // The true edge lies up to about a cell beyond the last
                    // triangles that are whole.  A step along the axis of a
                    // screw motion is a much longer way in the section.
                    let reach = m.points(&tris).iter().map(|&q| s.local(q)).map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
                    let helical = s.kind == Helical;
                    let stretch = if helical { (1.0 + (s.s[0] * reach).powi(2)).sqrt() } else { 1.0 };
                    let c = std::sync::Arc::make_mut(s.profile.as_mut().unwrap());
                    c.prolong((1.5 * m.grid * stretch).min(std::f64::consts::PI * reach), helical, s.kind == Revolution);
                }
                self.region.iter_mut().filter(|r| hit.contains_key(r)).for_each(|r| *r = NONE);
                self.put((s, tris));
            }
        }
    }

    /// Large special surfaces that fit within the rounding noise although the
    /// stage is a tolerant one.
    fn certain(&self, m: &Mesh, p: &Params) -> Vec<bool> {
        let mut keep = vec![false; self.surf.len()];
        if !p.loose {
            return keep;
        }
        let mut area = vec![[0.0; 2]; self.surf.len()];
        for (i, &r) in self.region.iter().enumerate() {
            if r != NONE && self.surf[r as usize].kind < Extrusion {
                let a = &mut area[r as usize];
                a[0] += m.area[i];
                if self.surf[r as usize].max_dist(&m.tri(i)) <= 10.0 * p.noise {
                    a[1] += m.area[i];
                }
            }
        }
        let size = self.sizes();
        let whole: f64 = m.area.iter().sum();
        for (k, a) in area.iter().enumerate() {
            keep[k] = size[k] >= 300 && a[0] > 0.005 * whole && a[1] > 0.9 * a[0];
        }
        keep
    }

    /// Tolerance for meshes with unrecognised smooth areas.
    ///
    /// The flat facets miss the smooth surface they approximate by the chord
    /// height, so describing the surface much more precisely is pointless.
    fn automatic(&self, m: &Mesh, fac: &Facets, p: &Params) -> Option<f64> {
        let mut sag = Vec::new();
        for c in smooth_components(m, &self.free(), p.max_angle) {
            if fac.count(&c) < 20 {
                continue;
            }
            for i in c {
                for j in m.adj[i as usize] {
                    if j != NONE && self.region[j as usize] == NONE {
                        let (i, j) = (i as usize, j as usize);
                        let turn = m.normal[i].dot(m.normal[j]).min(1.0).acos();
                        if turn < p.max_angle {
                            sag.push(turn * (m.centroid[i] - m.centroid[j]).norm() / 8.0);
                        }
                    }
                }
            }
        }
        if sag.is_empty() {
            return None;
        }
        let k = sag.len() * 9 / 10;
        Some(*sag.select_nth_unstable_by(k, f64::total_cmp).1)
    }

    /// Special patches that end in the middle of an unrecognised smooth area
    /// are accidental, unless they are large.
    fn dissolve(&mut self, m: &Mesh, fac: &Facets, p: &Params) {
        if p.enabled[..Extrusion as usize].contains(&false) {
            return; // the neighbour may just be of an unwanted kind
        }
        let mut rough = vec![false; m.t.len()];
        for c in smooth_components(m, &self.free(), p.max_angle) {
            if fac.count(&c) >= 4 {
                c.iter().for_each(|&i| rough[i as usize] = true);
            }
        }
        let c_max = (1.05 * p.max_angle).cos();
        let size = self.sizes();
        let small = |s: &Surface, n: usize| s.curved() && n < if s.kind < Extrusion { 300 } else { 60 };
        for _ in 0..10 {
            // contour length in total and towards unrecognised smooth areas
            let mut border = vec![[0.0; 2]; self.surf.len()];
            for i in 0..m.t.len() {
                let r = self.region[i];
                if r == NONE || !small(&self.surf[r as usize], size[r as usize]) {
                    continue;
                }
                let t = m.tri(i);
                for k in 0..3 {
                    let j = m.adj[i][k];
                    if j != NONE && self.region[j as usize] == r {
                        continue;
                    }
                    let l = (t[(k + 1) % 3] - t[k]).norm();
                    border[r as usize][0] += l;
                    if j != NONE && rough[j as usize] && m.normal[i].dot(m.normal[j as usize]) > c_max {
                        border[r as usize][1] += l;
                    }
                }
            }
            let drop: Vec<bool> = border
                .iter()
                .zip(&size)
                .map(|(b, &n)| b[1] > b[0] * if n < 40 { 0.02 } else { 0.3 })
                .collect();
            if !drop.contains(&true) {
                break;
            }
            for i in 0..m.t.len() {
                if self.region[i] != NONE && drop[self.region[i] as usize] {
                    self.region[i] = NONE;
                    rough[i] = true;
                }
            }
        }
    }

    /// Curved surfaces take over neighbours that lie on them completely.
    fn absorb(&mut self, m: &Mesh, p: &Params) {
        for _ in 0..4 {
            let size = self.sizes();
            // regions that violate a neighbouring surface
            let mut near: BTreeMap<(u32, u32), bool> = BTreeMap::new();
            let good = |s: &Surface, i: usize| {
                m.tri(i).iter().all(|&q| s.dist(q) <= p.tol)
                    && (m.height[i] < 4.0 * p.tol || s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.8)
            };
            for i in 0..m.t.len() {
                for j in m.adj[i] {
                    if j == NONE || self.region[i] == NONE || self.region[j as usize] == NONE {
                        continue;
                    }
                    let (a, b) = (self.region[i], self.region[j as usize]);
                    if a != b && !self.fixed[b as usize] && size[a as usize] >= size[b as usize] {
                        let ok = near.entry((b, a)).or_insert(true);
                        *ok = *ok && good(&self.surf[a as usize], j as usize);
                    }
                }
            }
            near.retain(|_, ok| *ok);
            for i in 0..m.t.len() {
                let b = self.region[i];
                if b == NONE {
                    continue;
                }
                for (&(_, a), ok) in near.range_mut((b, 0)..=(b, NONE)) {
                    *ok = *ok && good(&self.surf[a as usize], i);
                }
            }
            let mut into: Vec<u32> = (0..self.surf.len() as u32).collect();
            for (&(b, a), _) in near.iter().filter(|(_, ok)| **ok) {
                // no chains: a target stays where it is in this round
                if into[a as usize] == a && into[b as usize] == b && !into.iter().enumerate().any(|(k, &x)| x == b && k != b as usize) {
                    into[b as usize] = a;
                }
            }
            if into.iter().enumerate().all(|(k, &x)| k as u32 == x) {
                break;
            }
            self.region.iter_mut().filter(|r| **r != NONE).for_each(|r| *r = into[*r as usize]);
        }
    }

    /// Large extrusions that are walls with rounded edges become planes and
    /// cylinders.  This takes more faces, but the special description is the
    /// one a designer expects.
    fn specialise(&mut self, m: &Mesh, p: &Params) {
        const LEAST: usize = 100;
        for k in 0..self.surf.len() {
            let own: Vec<u32> = (0..m.t.len() as u32).filter(|&i| self.region[i as usize] == k as u32).collect();
            if self.surf[k].kind != Extrusion || self.fixed[k] || own.len() < 2 * LEAST {
                continue;
            }
            let area = |t: &[u32]| t.iter().map(|&i| m.area[i as usize]).sum::<f64>();
            let whole = area(&own);
            // planes may also take over planes and extrusions around
            let mut free: Vec<bool> = self
                .region
                .iter()
                .map(|&r| r != NONE && !self.fixed[r as usize] && matches!(self.surf[r as usize].kind, Plane | Extrusion))
                .collect();
            let mut left = own.clone();
            let mut found: Vec<Patch> = Vec::new();
            let (x, y) = (self.surf[k].x, self.surf[k].y);
            let mut failed: Vec<usize> = Vec::new();
            for _ in 0..12 {
                // most frequent direction of the normals
                const BINS: usize = 180;
                let bin = |i: u32| {
                    let n = m.normal[i as usize];
                    ((n.dot(y).atan2(n.dot(x)) / (2.0 * PI)).rem_euclid(1.0) * BINS as f64) as usize % BINS
                };
                let mut sum = [0.0; BINS];
                left.iter().for_each(|&i| sum[bin(i)] += m.area[i as usize]);
                failed.iter().for_each(|&b| sum[b] = 0.0);
                let best = (0..BINS).max_by(|&a, &b| sum[a].total_cmp(&sum[b])).unwrap();
                let near = |i: u32| (bin(i) + BINS + 1 - best) % BINS <= 2;
                let Some(&seed) = left.iter().filter(|&&i| bin(i) == best).nth(left.iter().filter(|&&i| bin(i) == best).count() / 2)
                else {
                    break;
                };
                if sum[best] < 0.02 * whole {
                    break;
                }
                let start = m.flood(seed, usize::MAX, |_, j| self.region[j] == k as u32 && free[j] && near(j as u32));
                let mut s = crate::surface::plane(&m.points(&start));
                s.sign = s.z.dot(m.normal[seed as usize]).signum();
                let g = grow(s, m, seed, &free, p);
                if g.1.len() < LEAST || area(&g.1) < 0.1 * whole {
                    failed.push(best);
                    continue;
                }
                g.1.iter().for_each(|&i| free[i as usize] = false);
                left.retain(|&i| free[i as usize]);
                found.push(g);
            }
            if found.is_empty() {
                continue;
            }
            // the rounded parts grow from their core
            let flat: Vec<V3> = found.iter().map(|g| g.0.z * g.0.sign).collect();
            let core = |i: usize| flat.iter().all(|n| n.dot(m.normal[i]) < 0.92);
            let mut rest = vec![false; m.t.len()];
            left.iter().filter(|&&i| core(i as usize)).for_each(|&i| rest[i as usize] = true);
            for &i in &left {
                if !p.enabled[Cylinder as usize] || !rest[i as usize] {
                    continue;
                }
                let c = m.flood(i, usize::MAX, |_, j| rest[j]);
                c.iter().for_each(|&j| rest[j as usize] = false);
                // single vertices may stray, growing sorts them out
                let rough = Params { tol: 8.0 * p.tol, ..*p };
                if let Some(s) = fit_patch(Cylinder, m, &c, &rough) {
                    let near = |i: &&u32| m.tri(**i as usize).iter().all(|&q| s.dist(q) <= p.tol);
                    let Some(&seed) = c.iter().filter(near).nth(c.iter().filter(near).count() / 2) else { continue };
                    let g = grow(s.clone(), m, seed, &free, p);
                    if g.1.len() >= LEAST / 2 && 2 * g.1.len() >= c.len() && has_evidence(&g.0, m, &g.1, p.tol) {
                        g.1.iter().for_each(|&i| free[i as usize] = false);
                        found.push(g);
                    }
                }
            }
            let own: std::collections::HashSet<u32> = own.into_iter().collect();
            let special: f64 = found.iter().flat_map(|g| &g.1).filter(|i| own.contains(i)).map(|&i| m.area[i as usize]).sum();
            if special > 0.35 * whole {
                let first = self.surf.len() as u32;
                found.into_iter().for_each(|g| self.put(g));
                self.bridge(m, p, k as u32, first);
            }
        }
    }

    /// Triangles of region `k` across a tangential contour go to the closer one
    /// of the new surfaces from `first` on.
    fn bridge(&mut self, m: &Mesh, p: &Params, k: u32, first: u32) {
        for _ in 0..4 {
            let mut next = Vec::new();
            for i in (0..m.t.len()).filter(|&i| self.region[i] == k) {
                let near = m.adj[i].iter().filter(|&&j| j != NONE).map(|&j| self.region[j as usize]).filter(|&r| r != NONE && r != k);
                // the surfaces around may be older ones of an earlier split
                let near: Vec<u32> = near.filter(|&r| r >= first || matches!(self.surf[r as usize].kind, Plane | Cylinder)).collect();
                let off = |r: u32| self.surf[r as usize].dist(m.centroid[i]);
                let fits = |r: &u32| self.surf[*r as usize].sign * self.surf[*r as usize].eval(m.centroid[i]).1.dot(m.normal[i]) > 0.9;
                if let Some(&r) = near.iter().filter(|r| fits(r)).min_by(|&&a, &&b| off(a).total_cmp(&off(b))) {
                    if off(r) <= 4.0 * p.tol {
                        next.push((i, r));
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.into_iter().for_each(|(i, r)| self.region[i] = r);
        }
    }

    /// Gives crumbs of a few small triangles to the neighbour with the longest
    /// common contour, as long as the deviation stays negligible.
    fn sweep_crumbs(&mut self, m: &Mesh, p: &Params) {
        for _ in 0..3 {
            let size = self.sizes();
            let mut small: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for (i, &r) in self.region.iter().enumerate() {
                if r != NONE && size[r as usize] <= 6 && !self.fixed[r as usize] {
                    small.entry(r).or_default().push(i as u32);
                }
            }
            let mut changed = false;
            for (r, tris) in small {
                let mut near: BTreeMap<u32, f64> = BTreeMap::new();
                for &i in &tris {
                    for k in 0..3 {
                        let j = m.adj[i as usize][k];
                        if j != NONE && self.region[j as usize] != r && size[self.region[j as usize] as usize] > tris.len() {
                            let t = m.tri(i as usize);
                            *near.entry(self.region[j as usize]).or_default() += (t[(k + 1) % 3] - t[k]).norm();
                        }
                    }
                }
                let pts = m.points(&tris);
                let mut order: Vec<(u32, f64)> = near.into_iter().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                // islands are mesh defects rather than features
                let slack = if order.len() == 1 { 12.0 } else { 4.0 };
                let fits = |s: &Surface| {
                    // border vertices may lie on another neighbour
                    let far = s.max_dist(&pts);
                    far <= slack * p.tol
                        && tris.iter().all(|&i| {
                            let i = i as usize;
                            m.height[i] < 1.5 * slack * p.tol || s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.6
                        })
                };
                if let Some(&(to, _)) = order.iter().find(|o| fits(&self.surf[o.0 as usize])) {
                    tris.iter().for_each(|&i| self.region[i as usize] = to);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Triangles that merely truncate a sharp edge are given to one of the
    /// adjacent surfaces; the contour is later moved to their intersection.
    fn close_creases(&mut self, m: &Mesh, p: &Params) {
        for _ in 0..10 {
            // single facets are nothing but unrecognised triangles
            let size = self.sizes();
            let crumb = |r: u32| r == NONE || size[r as usize] <= 2 && !self.fixed[r as usize];
            let mut change = Vec::new();
            for i in 0..m.t.len() {
                if !crumb(self.region[i]) {
                    continue;
                }
                let mut near: Vec<u32> = m.t[i]
                    .iter()
                    .flat_map(|&v| &m.vt[m.vs[v as usize] as usize..m.vs[v as usize + 1] as usize])
                    .map(|&j| self.region[j as usize])
                    .filter(|&r| !crumb(r))
                    .collect();
                near.sort_unstable();
                near.dedup();
                let on = m.tri(i).iter().all(|&q| near.iter().any(|&r| self.surf[r as usize].dist(q) <= 2.0 * p.tol));
                if near.is_empty() || !on {
                    continue;
                }
                let fit = |r: u32| {
                    let s = &self.surf[r as usize];
                    s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i])
                };
                // the contour needs a nearby intersection of both surfaces
                let t = m.tri(i);
                let reach = ((t[1] - t[0]).norm() + (t[2] - t[1]).norm() + (t[0] - t[2]).norm()) / 3.0;
                let meets = |r: u32| {
                    let s = &self.surf[r as usize];
                    t.iter().all(|&q| {
                        s.dist(q) <= 2.0 * p.tol
                            || near.iter().any(|&o| {
                                let o = &self.surf[o as usize];
                                if o.dist(q) > 2.0 * p.tol {
                                    return false;
                                }
                                let (x, rest) = crate::brep::project(q, &[s, o], p.noise);
                                rest <= p.tol && (x - q).norm() <= 0.7 * reach
                            })
                    })
                };
                let best = m.adj[i]
                    .iter()
                    .filter(|&&j| j != NONE && !crumb(self.region[j as usize]))
                    .map(|&j| self.region[j as usize])
                    .filter(|&r| meets(r))
                    .max_by(|&a, &b| fit(a).total_cmp(&fit(b)));
                if let Some(r) = best.filter(|&r| fit(r) > 0.5) {
                    change.push((i, r));
                }
            }
            if change.is_empty() {
                break;
            }
            change.into_iter().for_each(|(i, r)| self.region[i] = r);
        }
    }

    /// Small areas inside of a large surface that practically lie on it join it,
    /// even planes recognised exactly.
    ///
    /// Narrow strips along the profile of a sweep are flat within the rounding
    /// noise by chance, but their contour nearly touches itself.
    fn islands(&mut self, m: &Mesh, p: &Params) {
        const LEAST: usize = 2000;
        let size = self.sizes();
        for a in (0..self.surf.len()).filter(|&a| size[a] >= LEAST) {
            let r = a as u32;
            let s = self.surf[a].clone();
            let mut seen = vec![false; m.t.len()];
            for i in 0..m.t.len() {
                let border = self.region[i] != r && !seen[i] && m.adj[i].iter().any(|&j| j != NONE && self.region[j as usize] == r);
                if !border {
                    continue;
                }
                // everything else reachable without crossing the surface
                let limit = size[a] / 100 + 1;
                let c = m.flood(i as u32, limit, |_, j| self.region[j] != r);
                c.iter().for_each(|&j| seen[j as usize] = true);
                let inside = c.len() < limit && c.iter().all(|&j| !m.adj[j as usize].contains(&NONE));
                let on = |j: u32| {
                    let j = j as usize;
                    s.max_dist(&m.tri(j)) <= 6.0 * p.tol
                        && (m.height[j] < 12.0 * p.tol || s.sign * s.eval(m.centroid[j]).1.dot(m.normal[j]) > 0.8)
                };
                if inside && c.iter().all(|&j| on(j)) {
                    c.iter().for_each(|&j| self.region[j as usize] = r);
                }
            }
            self.strips(m, r, size[a] / 100 + 1, &s, p);
        }
    }

    /// Strips that cut a large surface from one side to the other join it.
    /// Unlike islands they touch other surfaces with their short ends.
    fn strips(&mut self, m: &Mesh, r: u32, limit: usize, s: &Surface, p: &Params) {
        // small regions that lie on the surface completely
        let mut on: HashMap<u32, (usize, bool)> = HashMap::new();
        for (i, &k) in self.region.iter().enumerate() {
            if k == NONE || k == r {
                continue;
            }
            let e = on.entry(k).or_insert((0, true));
            e.0 += 1;
            e.1 = e.1
                && e.0 < limit
                && s.max_dist(&m.tri(i)) <= 6.0 * p.tol
                && (m.height[i] < 12.0 * p.tol || s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.8);
        }
        let mut open: Vec<bool> = self.region.iter().map(|k| on.get(k).is_some_and(|x| x.1)).collect();
        for i in 0..m.t.len() {
            if !open[i] {
                continue;
            }
            let c = m.flood(i as u32, usize::MAX, |_, j| open[j]);
            let part: std::collections::HashSet<u32> = c.iter().copied().collect();
            let mut border = [0.0; 2];
            for &j in &c {
                open[j as usize] = false;
                let t = m.tri(j as usize);
                for k in 0..3 {
                    let n = m.adj[j as usize][k];
                    if n == NONE || !part.contains(&n) {
                        let l = (t[(k + 1) % 3] - t[k]).norm();
                        border[usize::from(n != NONE && self.region[n as usize] == r)] += l;
                    }
                }
            }
            if c.len() < limit && border[1] > 0.9 * (border[0] + border[1]) {
                c.iter().for_each(|&j| self.region[j as usize] = r);
            }
        }
    }

    /// Surrounded crumbs of a few facets join the surface around them.
    fn swallow(&mut self, m: &Mesh, p: &Params, slack: f64) {
        let mut own: Vec<Vec<u32>> = vec![Vec::new(); self.surf.len()];
        let regions = connected(m, self.region.clone(), self.surf.clone()).0;
        own.resize(regions.iter().max().map_or(0, |&r| r as usize + 1), Vec::new());
        regions.iter().enumerate().for_each(|(i, &r)| own[r as usize].push(i as u32));
        for g in own.iter().filter(|g| (1..=4).contains(&g.len())) {
            let r = self.region[g[0] as usize];
            if self.fixed[r as usize] {
                continue;
            }
            let mut around: Vec<u32> = g
                .iter()
                .flat_map(|&i| m.adj[i as usize])
                .map(|j| if j == NONE { NONE } else { self.region[j as usize] })
                .filter(|&x| x != r)
                .collect();
            around.sort_unstable();
            around.dedup();
            let &[a] = &around[..] else { continue };
            if a != NONE && m.points(g).iter().all(|&q| self.surf[a as usize].dist(q) <= slack * p.tol) {
                g.iter().for_each(|&i| self.region[i as usize] = a);
            }
        }
    }

    /// Straightens jagged borders and removes splinters where the tolerance
    /// allows it.
    fn tidy(&mut self, m: &Mesh, p: &Params) {
        for _ in 0..4 {
            let mut changed = 0;
            for i in 0..m.t.len() {
                let own = self.region[i];
                let nb = m.adj[i].map(|j| if j == NONE { NONE } else { self.region[j as usize] });
                let Some(&r) = nb.iter().find(|&&r| {
                    r != NONE && r != own && nb.iter().filter(|&&x| x == r).count() >= 2
                }) else {
                    continue;
                };
                let s = &self.surf[r as usize];
                if m.tri(i).iter().all(|&q| s.dist(q) <= p.tol)
                    && s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.7
                {
                    self.region[i] = r;
                    changed += 1;
                }
            }
            if changed == 0 {
                break;
            }
        }
    }
}

/// Lets the contours of an ellipsoid run around its poles, if they can.
///
/// The surface is a spline in STEP.  Beside the poles a contour does not tell
/// a kernel which side of it is meant.
fn turn_poles(s: &mut Surface, loops: &[Vec<V3>]) {
    if s.kind != Kind::Ellipsoid || loops.is_empty() {
        return;
    }
    let turned = |s: &Surface| {
        let mut s = s.clone();
        (s.x, s.y, s.z) = (s.y, s.z, s.x);
        s.s = [s.s[1], s.s[2], s.s[0]];
        s
    };
    let around = |s: &Surface| {
        let turns = |l: &Vec<V3>| {
            let q: Vec<[f64; 2]> = l.iter().map(|&p| s.local(p)).map(|q| [q[0] / s.s[0], q[1] / s.s[1]]).collect();
            let step = |i: usize| {
                let (a, b) = (q[i], q[(i + 1) % q.len()]);
                (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1])
            };
            (0..q.len()).map(step).sum::<f64>().abs() > PI
        };
        loops.iter().filter(|l| turns(l)).count()
    };
    let second = turned(s);
    let third = turned(&second);
    // the first one of equals, so nothing turns without need
    let best = [s.clone(), second, third].into_iter().rev().max_by_key(around);
    *s = best.unwrap();
}

/// Turns the seam of a rotational surface into the gap its points leave.
fn turn_seam(s: &mut Surface, points: &[V3]) {
    if !matches!(s.kind, Cylinder | Cone | Torus | Revolution) || points.is_empty() {
        return;
    }
    let mut a: Vec<f64> = points.iter().map(|&p| s.local(p)).map(|q| q[1].atan2(q[0]).rem_euclid(2.0 * PI)).collect();
    a.sort_by(f64::total_cmp);
    let last = a[a.len() - 1];
    let least = 0.05;
    if a[0] > least && last < 2.0 * PI - least {
        return;
    }
    let (mut wide, mut mid) = (a[0] + 2.0 * PI - last, 0.5 * (a[0] + last) + PI);
    for w in a.windows(2) {
        if w[1] - w[0] > wide {
            (wide, mid) = (w[1] - w[0], 0.5 * (w[0] + w[1]));
        }
    }
    if wide > 2.0 * least {
        s.x = (s.x * mid.cos() + s.y * mid.sin()).unit();
        s.y = s.z.cross(s.x);
    }
}

/// Splits disconnected regions, removes empty ones.
fn connected(m: &Mesh, region: Vec<u32>, surf: Vec<Surface>) -> (Vec<u32>, Vec<Surface>) {
    let mut new = vec![NONE; region.len()];
    let mut out = Vec::new();
    for i in 0..region.len() {
        if new[i] == NONE {
            let c = m.flood(i as u32, usize::MAX, |_, j| region[j] == region[i]);
            c.iter().for_each(|&j| new[j as usize] = out.len() as u32);
            out.push(surf[region[i] as usize].clone());
        }
    }
    (new, out)
}

/// Shortest decimal number within `tol` of `x`.
fn nice(x: f64, tol: f64) -> f64 {
    for d in -3..12 {
        let f = 10f64.powi(d);
        let r = (x * f).round() / f;
        if (r - x).abs() <= tol {
            return r + 0.0;
        }
    }
    x
}

/// Snaps axes and dimensions to round values, lets separate patches of one
/// surface share the same model and normalises cones.
fn clean(surf: &mut [Surface], points: &[Vec<V3>], groups: &[Vec<u32>], p: &Params) {
    let mut seen: HashMap<(Kind, [i64; 6]), Vec<usize>> = HashMap::new();
    for i in 0..surf.len() {
        if groups[i].len() > 1 && surf[i].kind < Extrusion {
            surf[i] = snapped(&surf[i], &points[i], p);
            let s = &surf[i];
            let q = |x: f64, d: f64| (x.abs() / d).round() as i64;
            let ax = if s.kind == Sphere { [0; 3] } else { s.z.0.map(|x| q(x, 0.01)) };
            let sh = if s.kind == Plane { [q(s.c.dot(s.z), 0.1), 0, 0] } else { s.s.map(|x| q(x, 0.1)) };
            let list = seen.entry((s.kind, [ax[0], ax[1], ax[2], sh[0], sh[1], sh[2]])).or_default();
            match list.iter().take(50).find(|&&o| surf[o].max_dist(&points[i]) <= p.tol) {
                Some(&o) => {
                    let mut n = surf[o].clone();
                    n.sign = s.sign * if s.kind == Plane { s.z.dot(n.z).signum() } else { 1.0 };
                    surf[i] = n;
                }
                None => list.push(i),
            }
        }
        place_seam(&mut surf[i], &points[i]);
        if surf[i].kind == Cone {
            // reference radius at the narrow end, never negative
            let s = &mut surf[i];
            let t = s.s[1].tan();
            let h = range(&points[i], s.c, s.z)[0].max(-s.s[0] / t);
            s.c += s.z * h;
            s.s[0] = (s.s[0] + h * t).max(0.0);
        }
    }
}

/// Whether a pole of a sphere lies on the border of the patch: the points close
/// to it leave out more than a third of the directions.
fn pole_on_border(s: &Surface, pts: &[V3]) -> bool {
    [1.0, -1.0].iter().any(|&side| {
        let mut u: Vec<f64> = pts
            .iter()
            .map(|&p| s.local(p))
            .filter(|q| q[2] * side > 0.0 && q[0].hypot(q[1]) < 0.2 * s.s[0])
            .map(|q| q[1].atan2(q[0]))
            .collect();
        u.sort_by(f64::total_cmp);
        let (Some(&a), Some(&b)) = (u.first(), u.last()) else {
            return false;
        };
        u.windows(2).map(|w| w[1] - w[0]).fold(a + 2.0 * PI - b, f64::max) > 2.0 * PI / 3.0
    })
}

/// Turns the local frame so that seam and poles stay outside of the patch;
/// importers have trouble with contours crossing them.
fn place_seam(s: &mut Surface, pts: &[V3]) {
    let gap = |s: &Surface| -> (f64, f64) {
        // widest angular gap: centre and width
        let mut u: Vec<f64> = pts
            .iter()
            .map(|&p| s.local(p))
            .filter(|q| q[0].hypot(q[1]) > 1e-3 * s.s[0].max(s.s[1]))
            .map(|q| q[1].atan2(q[0]))
            .collect();
        u.sort_by(f64::total_cmp);
        let Some(&first) = u.first() else { return (0.0, 0.0) };
        let mut best = (PI, first + 2.0 * PI - u[u.len() - 1]);
        best.0 = first - 0.5 * best.1;
        for w in u.windows(2) {
            if w[1] - w[0] > best.1 {
                best = (0.5 * (w[0] + w[1]), w[1] - w[0]);
            }
        }
        best
    };
    // Parameters degenerate at a pole.  Inside of the patch that is harmless, on
    // its contour kernels fail.  The axis of a sphere is free, so look for one
    // whose poles are off the patch.
    if s.kind == Sphere && pole_on_border(s, pts) {
        let q = 0.5f64.sqrt();
        let axes = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [q, q, 0.0],
            [q, -q, 0.0],
            [q, 0.0, q],
            [q, 0.0, -q],
            [0.0, q, q],
            [0.0, q, -q],
        ];
        let with = |z: V3| {
            let mut n = s.clone();
            n.z = z;
            n.x = z.perpendicular();
            n.y = z.cross(n.x);
            n
        };
        let clear = |n: &Surface| {
            pts.iter().all(|&p| {
                let q = n.local(p);
                q[0].hypot(q[1]) > 0.2 * n.s[0]
            }) && gap(n).1 > 0.5
        };
        if let Some(n) = axes.iter().map(|&z| with(V3(z))).find(clear) {
            *s = n;
        }
    }
    match s.kind {
        Cylinder | Cone | Sphere | Torus => {
            let (u, w) = gap(s);
            if w > 0.5 {
                let (sn, cs) = u.sin_cos();
                (s.x, s.y) = (s.x * cs + s.y * sn, s.y * cs - s.x * sn);
            }
        }
        Ellipsoid => {
            let mut best = (-1.0, s.clone());
            for k in 0..3 {
                let ax = [s.x, s.y, s.z];
                let mut t = s.clone();
                (t.x, t.y, t.z) = (ax[k], ax[(k + 1) % 3], ax[(k + 2) % 3]);
                t.s = [s.s[k], s.s[(k + 1) % 3], s.s[(k + 2) % 3]];
                for _ in 0..4 {
                    // free angle around the seam at +x
                    let clear = pts
                        .iter()
                        .map(|&p| t.local(p))
                        .map(|q| q[1].atan2(q[0]).abs())
                        .fold(f64::INFINITY, f64::min);
                    if clear > best.0 + 1e-6 {
                        best = (clear, t.clone());
                    }
                    (t.x, t.y) = (t.y, -t.x);
                    t.s.swap(0, 1);
                }
            }
            *s = best.1;
        }
        _ => {}
    }
}

fn snapped(s: &Surface, pts: &[V3], p: &Params) -> Surface {
    let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 1500 + 1).collect();
    let limit = (1.2 * s.max_dist(&few)).max(p.tol.min(4.0 * p.noise));
    let mut best = s.clone();
    let mut offer = |n: Surface| {
        if n.max_dist(&few) <= limit {
            best = n;
        }
        best.clone()
    };
    let near = |d: V3| {
        let k = d.major();
        let mut e = V3::ZERO;
        e[k] = d[k].signum();
        ((d - e).norm() < if p.loose { 0.02 } else { 0.004 }).then_some(e)
    };
    let mut cur = s.clone();
    if s.kind != Sphere {
        if let Some(e) = near(s.z) {
            let mut n = s.clone();
            n.z = e;
            n.x = (s.x - e * s.x.dot(e)).unit();
            if matches!(s.kind, EllipticCylinder | Ellipsoid) {
                n.x = near(n.x).unwrap_or(n.x);
            } else {
                n.x = e.perpendicular();
            }
            n.y = e.cross(n.x);
            cur = offer(n);
        }
    }
    let step = limit.max(p.noise);
    let mut n = cur;
    n.c = V3(n.c.0.map(|x| nice(x, step)));
    let mut cur = offer(n);
    for k in 0..3 {
        if cur.s[k] != 0.0 {
            let mut n = cur;
            n.s[k] =
                if n.kind == Cone && k == 1 { nice(n.s[k].to_degrees(), 0.02).to_radians() } else { nice(n.s[k], step) };
            cur = offer(n);
        }
    }
    cur
}

/// Axes of rotational surfaces and centres of spheres and ellipsoids.
///
/// Coaxial surfaces share one axis covering all of them with some overhang, as
/// on a technical drawing.
fn construction(surf: &[Surface], points: &[Vec<V3>], tol: f64) -> Vec<Extra> {
    struct Axis {
        names: Vec<String>,
        c: V3,
        z: V3,
        r: [f64; 2],
    }
    let mut axes: Vec<Axis> = Vec::new();
    let mut centres: Vec<(String, V3)> = Vec::new();
    for (s, p) in surf.iter().zip(points) {
        if matches!(s.kind, Sphere | Ellipsoid) && !centres.iter().any(|c| (c.1 - s.c).norm() <= 2.0 * tol) {
            centres.push((format!("centre of {}", describe(s)), s.c));
        }
        if !matches!(s.kind, Cylinder | Cone | Torus | EllipticCylinder | Ellipsoid | Revolution | Helical) {
            continue;
        }
        let r = range(p, s.c, s.z);
        let ends = r.map(|h| s.c + s.z * h);
        let same = axes
            .iter_mut()
            .find(|a| ends.iter().all(|&q| (q - a.c - a.z * (q - a.c).dot(a.z)).norm() <= 2.0 * tol));
        match same {
            Some(a) => {
                for q in ends {
                    let h = (q - a.c).dot(a.z);
                    a.r = [a.r[0].min(h), a.r[1].max(h)];
                }
                let n = describe(s);
                if a.names.len() < 4 && !a.names.contains(&n) {
                    a.names.push(n);
                }
            }
            None => axes.push(Axis { names: vec![describe(s)], c: s.c, z: s.z, r }),
        }
    }
    let line = axes.into_iter().map(|a| {
        let over = 0.1 * (a.r[1] - a.r[0]) + 10.0 * tol;
        Extra::Axis {
            label: format!("axis of {}", a.names.join(", ")),
            a: a.c + a.z * (a.r[0] - over),
            b: a.c + a.z * (a.r[1] + over),
        }
    });
    line.chain(centres.into_iter().map(|(label, p)| Extra::Point { label, p })).collect()
}

#[cfg(test)]
mod island_tests {
    use super::*;

    #[test]
    fn only_islands_on_the_surface_join_it() {
        // plate with a raised square
        const N: usize = 60;
        let at = |i: usize, j: usize| {
            let up = (20..=22).contains(&i) && (20..=22).contains(&j);
            V3([i as f64, j as f64, if up { 0.5 } else { 0.0 }])
        };
        let mut tri = Vec::new();
        for i in 0..N {
            for j in 0..N {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                tri.extend([[a, b, c], [a, c, d]]);
            }
        }
        let (noise, max_angle) = (1e-6, 0.5);
        let m = Mesh::build(&tri, noise, max_angle).unwrap();
        let mut seg = Segmentation::new(&m, Vec::new(), 0);
        let inside = |c: V3, lo: f64| (lo..lo + 4.0).contains(&c[0]) && (lo..lo + 4.0).contains(&c[1]);
        let part = |k: usize| -> Vec<u32> {
            (0..m.t.len() as u32)
                .filter(|&i| {
                    let c = m.centroid[i as usize];
                    k == if inside(c, 40.0) { 1 } else if inside(c, 19.0) { 2 } else { 0 }
                })
                .collect()
        };
        for k in 0..3 {
            let mut s = Surface::new(Plane, V3::ZERO, V3([0.0, 0.0, 1.0]));
            s.sign = m.normal[0][2].signum();
            seg.put((s, part(k)));
        }
        seg.fixed[1] = true;
        seg.islands(&m, &Params { noise, tol: 0.01, loose: true, max_angle, enabled: [true; 12] });
        assert!(part(1).iter().all(|&i| seg.region[i as usize] == 0));
        assert!(part(2).iter().all(|&i| seg.region[i as usize] == 2));
    }

    #[test]
    fn strips_across_a_surface_join_it() {
        // plate of 80 x 80 with a strip from side to side and a wide band
        const N: usize = 80;
        let mut tri = Vec::new();
        for i in 0..N {
            for j in 0..N {
                let at = |i: usize, j: usize| V3([i as f64, j as f64, 0.0]);
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                tri.extend([[a, b, c], [a, c, d]]);
            }
        }
        let (noise, max_angle) = (1e-6, 0.5);
        let m = Mesh::build(&tri, noise, max_angle).unwrap();
        // the strip is short enough for the limit of one percent
        let kind = |c: V3| if c[0] < 20.0 { 2 } else if c[1] < 1.0 && c[0] < 50.0 { 1 } else { 0 };
        let part = |k: usize| -> Vec<u32> {
            (0..m.t.len() as u32).filter(|&i| kind(m.centroid[i as usize]) == k).collect()
        };
        let mut seg = Segmentation::new(&m, Vec::new(), 0);
        let mut plane = Surface::new(Plane, V3::ZERO, V3([0.0, 0.0, 1.0]));
        plane.sign = m.normal[0][2].signum();
        (0..3).for_each(|k| seg.put((plane.clone(), part(k))));
        let p = Params { noise, tol: 0.01, loose: true, max_angle, enabled: [true; 12] };
        // half of its border belongs to the edge of the plate
        seg.strips(&m, 0, 100, &plane, &p);
        assert!(part(1).iter().all(|&i| seg.region[i as usize] == 1));
        // now it lies in the middle, only its ends touch something else
        let inner = |c: V3| (40.0..41.0).contains(&c[1]) && c[0] > 20.0;
        let mid: Vec<u32> = (0..m.t.len() as u32).filter(|&i| inner(m.centroid[i as usize])).collect();
        seg.put((plane.clone(), mid.clone()));
        seg.strips(&m, 0, 200, &plane, &p);
        assert!(mid.iter().all(|&i| seg.region[i as usize] == 0));
        assert!(part(2).iter().all(|&i| seg.region[i as usize] == 2));
    }
}

#[cfg(test)]
mod pole_tests {
    use super::*;

    fn patch(u: std::ops::Range<i32>, v: std::ops::Range<i32>) -> Vec<V3> {
        let at = |u: i32, v: i32| {
            let ((su, cu), (sv, cv)) = ((u as f64).to_radians().sin_cos(), (v as f64).to_radians().sin_cos());
            V3([2.0 * cu * cv, 2.0 * su * cv, 2.0 * sv])
        };
        u.step_by(5).flat_map(|u| v.clone().step_by(5).map(move |v| at(u, v))).collect()
    }

    #[test]
    fn poles_leave_the_border_but_not_the_middle_of_a_patch() {
        let mut s = Surface::new(Sphere, V3::ZERO, V3([0.0, 0.0, 1.0]));
        s.s[0] = 2.0;
        // one eighth of a sphere has the pole as a corner
        let (eighth, cap) = (patch(0..91, 0..91), patch(0..360, 40..91));
        let mut t = s.clone();
        place_seam(&mut t, &eighth);
        assert!(!pole_on_border(&t, &eighth));
        assert!(t.z.dot(s.z).abs() < 0.9);
        let mut t = s.clone();
        place_seam(&mut t, &cap);
        assert_eq!(t.z, s.z);
    }
}
