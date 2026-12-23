//! View culling and level-of-detail helpers for the globe's static geometry.
//!
//! The planet's mesh, rivers and coastlines are split into small [`Chunk`]s once
//! at startup. Each frame draws only the chunks inside the view and on the near
//! side of the globe, merged into as few index ranges as possible.

use glam::{Mat4, Vec3, Vec4};

/// Highest terrain or overlay radius (see `RELIEF_LIFT`): peaks this tall can
/// show above the horizon.
const PEAK_RADIUS: f32 = 1.03;

/// A run of indices (or vertices) with a bounding sphere.
#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub start: i32,
    pub count: i32,
    pub center: Vec3,
    pub radius: f32,
}

impl Chunk {
    pub fn new(start: usize, count: usize, points: impl Iterator<Item = Vec3> + Clone) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in points.clone() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let center = (lo + hi) * 0.5;
        let radius = points.map(|p| p.distance(center)).fold(0.0, f32::max);
        Self {
            start: start as i32,
            count: count as i32,
            center,
            radius,
        }
    }

    /// Sort key that keeps neighbours on the globe close together in the buffer,
    /// so a view covers a few long ranges instead of many short ones.
    pub fn locality_key(&self) -> u32 {
        let (lat, lon) = crate::continuum::unit_to_latlon(self.center.normalize_or_zero());
        let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
        let spread = |x: f32| {
            let x = (x.clamp(0.0, 0.999) * 64.0) as u32;
            (0..6).fold(0, |acc, b| acc | ((x >> b) & 1) << (2 * b))
        };
        spread(u) | spread(v) << 1
    }
}

/// The camera's frustum and horizon.
pub struct ViewCull {
    planes: [Vec4; 5],
    eye: Vec3,
    /// Angle from the eye axis to the farthest point that can be seen.
    horizon: f32,
}

impl ViewCull {
    pub fn new(vp: Mat4, eye: Vec3) -> Self {
        let r = vp.transpose();
        let (x, y, z, w) = (r.x_axis, r.y_axis, r.z_axis, r.w_axis);
        let planes = [w + x, w - x, w + y, w - y, w + z].map(|p| p / p.truncate().length().max(1e-9));
        let d = eye.length().max(1.0);
        Self {
            planes,
            eye,
            horizon: (1.0 / d).acos() + (1.0 / PEAK_RADIUS).acos(),
        }
    }

    /// Whether any part of `c`, grown by `pad`, can be on screen.
    pub fn sees(&self, c: &Chunk, pad: f32) -> bool {
        let r = c.radius + pad;
        if self.planes.iter().any(|p| p.truncate().dot(c.center) + p.w < -r) {
            return false;
        }
        let dist = c.center.length();
        if dist <= r {
            return true;
        }
        c.center.angle_between(self.eye) - (r / dist).asin() <= self.horizon
    }

    /// Visible `(start, count)` ranges in buffer order. Gaps up to `max_gap`
    /// are drawn through, since a draw call costs more than a few triangles.
    pub fn ranges(&self, chunks: &[Chunk], pad: f32, max_gap: i32) -> Vec<(i32, i32)> {
        let mut out: Vec<(i32, i32)> = Vec::new();
        for c in chunks.iter().filter(|c| self.sees(c, pad)) {
            match out.last_mut() {
                Some((start, count)) if c.start - (*start + *count) <= max_gap => *count = c.start + c.count - *start,
                _ => out.push((c.start, c.count)),
            }
        }
        out
    }
}

/// Douglas-Peucker for ribbons given as `[left bank, right bank]` rows: indices
/// of the rows to keep so that both banks stay within `tol` of where every
/// dropped row had them. The ends are always kept.
pub fn simplify_ribbon(rows: &[[Vec3; 2]], tol: f32) -> Vec<usize> {
    let n = rows.len();
    if n <= 2 || tol <= 0.0 {
        return (0..n).collect();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0, n - 1)];
    while let Some((a, b)) = stack.pop() {
        let [l0, r0] = rows[a];
        let (dl, dr) = (rows[b][0] - l0, rows[b][1] - r0);
        let len2 = (dl.length_squared() + dr.length_squared()).max(1e-20);
        let (mut worst, mut at) = (tol * tol, None);
        for (i, &[l, r]) in rows.iter().enumerate().take(b).skip(a + 1) {
            // Compare against the row the coarse ribbon has at the same progress.
            let t = (((l - l0).dot(dl) + (r - r0).dot(dr)) / len2).clamp(0.0, 1.0);
            let d2 = l.distance_squared(l0 + dl * t).max(r.distance_squared(r0 + dr * t));
            if d2 > worst {
                (worst, at) = (d2, Some(i));
            }
        }
        if let Some(i) = at {
            keep[i] = true;
            stack.push((a, i));
            stack.push((i, b));
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuum::latlon_to_unit;
    use crate::continuum_globe::Camera;

    #[test]
    fn culling_never_drops_a_point_the_camera_can_see() {
        for (lat, lon, distance) in [(0.7, 0.2, 1.85), (0.3, -2.0, 3.8), (1.4, 3.1, 1.07), (-1.0, 1.0, 1.3)] {
            let cam = Camera { lat, lon, distance, ..Camera::default() };
            let (vp, eye) = (cam.view_proj(1.6), cam.eye());
            let cull = ViewCull::new(vp, eye);
            let mut seen = 0;
            for i in 0..180 {
                for j in 0..360 {
                    let dir = latlon_to_unit((i as f32 - 89.5).to_radians(), (j as f32 - 179.5).to_radians());
                    for r in [1.0f32, 1.025] {
                        let p = dir * r;
                        let clip = vp * p.extend(1.0);
                        let on_screen = clip.w > 0.0 && clip.x.abs() <= clip.w && clip.y.abs() <= clip.w;
                        // Unobstructed when the segment to the eye clears the unit sphere.
                        let ray = (eye - p).normalize();
                        let t = (-p.dot(ray)).max(0.0);
                        let clear = (p + ray * t).length() >= 1.0;
                        if on_screen && clear {
                            seen += 1;
                            let chunk = Chunk::new(0, 1, std::iter::once(p));
                            assert!(cull.sees(&chunk, 1e-4), "dropped {p:?} from {lat},{lon},{distance}");
                        }
                    }
                }
            }
            assert!(seen > 10, "camera sees the globe");
            let behind = Chunk::new(0, 1, std::iter::once(-eye.normalize()));
            assert!(!cull.sees(&behind, 0.01), "the far side is skipped");
        }
    }

    #[test]
    fn ranges_merge_neighbours_and_small_gaps() {
        let cam = Camera::default();
        let cull = ViewCull::new(cam.view_proj(1.6), cam.eye());
        let front = cam.eye().normalize();
        let at = |start, p: Vec3| Chunk::new(start, 10, std::iter::once(p));
        let chunks = [at(0, front), at(10, front), at(20, -front), at(30, front), at(40, -front), at(50, -front), at(60, front)];
        assert_eq!(cull.ranges(&chunks, 0.01, 10), vec![(0, 40), (60, 10)]);
        assert_eq!(cull.ranges(&chunks, 0.01, 0), vec![(0, 20), (30, 10), (60, 10)]);
    }

    #[test]
    fn simplified_ribbons_keep_both_banks_within_tolerance() {
        let rows: Vec<[Vec3; 2]> = (0..200)
            .map(|i| {
                let x = i as f32 * 0.01;
                let mid = Vec3::new(x, (x * 3.0).sin() * 0.1, 0.0);
                let side = Vec3::new(-(x * 3.0).cos() * 0.3, 1.0, 0.0).normalize() * 0.02;
                [mid - side, mid + side]
            })
            .collect();
        let tol = 0.002;
        let keep = simplify_ribbon(&rows, tol);
        assert!(keep.len() < 60 && keep[0] == 0 && *keep.last().unwrap() == 199);
        for w in keep.windows(2) {
            for i in w[0]..=w[1] {
                for bank in 0..2 {
                    let (a, b, p) = (rows[w[0]][bank], rows[w[1]][bank], rows[i][bank]);
                    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                    assert!(p.distance(a + (b - a) * t) <= tol * 1.001);
                }
            }
        }
        assert_eq!(simplify_ribbon(&rows, 0.0).len(), 200);
    }
}
