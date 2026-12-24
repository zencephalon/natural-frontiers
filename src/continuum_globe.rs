//! Smooth displaced-relief globe that renders the continuum textures and the
//! live GPU influence fields (sampled straight from [`GpuFieldSim`]'s
//! ping-pong textures, zero CPU copies), plus vector overlays and animated
//! shipping-lane / unit-path ribbons.

use crate::continuum::{
    latlon_to_unit, latlon_to_uv, unit_to_latlon, ContinuumWorld, OverlayPolyline, VisualAtlas, MAX_POLITIES,
};
use crate::gpu_sim::{
    bind_tex, compile_program, create_texture, set_sampler, FULLSCREEN_VERT_SHADER, GpuFieldSim, SavedGlState, ACT_H, ACT_W,
    SIM_H, SIM_W,
};
use crate::view_cull::{simplify_ribbon, Chunk, ViewCull};
use bytemuck::{Pod, Zeroable};
use eframe::glow::{self, HasContext};
use glam::{Mat4, Vec3, Vec4};

/// Sphere tessellation (quads in longitude x latitude): 513 x 257 = 131k
/// vertices for smooth mountain silhouettes and horizons on deep close-ups.
pub const MESH_LON_SEGS: usize = 512;
pub const MESH_LAT_SEGS: usize = 256;
/// Mesh quads along each side of a culling patch.
const MESH_PATCH: usize = 16;
/// Radial lift of the highest land (6500 m) above the unit sphere.
pub const RELIEF_LIFT: f32 = 0.025;
const RELIEF_TOP_M: f32 = 6500.0;
/// Closest camera altitude above the unit sphere (Aegean / Alps close-ups).
pub const MIN_CAMERA_ALT: f32 = 1.065 - 1.0;
/// Hillshade slope exaggeration for the 0.25 deg terrain and the 4K atlas
/// (finer texels resolve steeper real slopes, so 4K needs less boost).
const RELIEF_EXAG_SIM: f32 = 28.0;
const RELIEF_EXAG_4K: f32 = 17.0;

// ---------------------------------------------------------------------------
// Camera (orbit / zoom / raycast / project)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub lat: f32,      // radians, [-1.48, 1.48]
    pub lon: f32,      // radians
    pub distance: f32, // distance from globe centre
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            lat: 38.0_f32.to_radians(),
            lon: 18.0_f32.to_radians(),
            distance: 2.05,
            fov_y: 42.0_f32.to_radians(),
        }
    }
}

impl Camera {
    pub fn eye(&self) -> Vec3 {
        latlon_to_unit(self.lat, self.lon) * self.distance
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), Vec3::ZERO, Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh_gl(self.fov_y, aspect.max(0.1), 0.02, 20.0)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit_drag(&mut self, dx_px: f32, dy_px: f32, viewport_h: f32) {
        let alt = (self.distance - 1.0).max(0.08);
        let sens = (alt * 2.1) / viewport_h.max(200.0);
        self.lon -= dx_px * sens;
        self.lat = (self.lat + dy_px * sens).clamp(-1.48, 1.48);
        if self.lon > std::f32::consts::PI {
            self.lon -= std::f32::consts::TAU;
        } else if self.lon < -std::f32::consts::PI {
            self.lon += std::f32::consts::TAU;
        }
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let alt = (self.distance - 1.0).max(0.05);
        let factor = (-scroll_delta * 0.0022).exp();
        let next_alt = (alt * factor).clamp(MIN_CAMERA_ALT, 2.8);
        self.distance = 1.0 + next_alt;
    }

    /// Raycast screen NDC `(-1..1, -1..1)` onto the globe; returns `(lat_rad, lon_rad)`.
    pub fn pick_sphere(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> Option<(f32, f32)> {
        let inv_vp = self.view_proj(aspect).inverse();
        let near4 = inv_vp * Vec4::new(ndc_x, ndc_y, -1.0, 1.0);
        let far4 = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near4.truncate() / near4.w;
        let far = far4.truncate() / far4.w;
        let dir = (far - near).normalize();
        let orig = self.eye();

        let r = 1.004_f32;
        let b = orig.dot(dir);
        let c = orig.dot(orig) - r * r;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let t = -b - disc.sqrt();
        if t < 0.0 {
            return None;
        }
        Some(unit_to_latlon(orig + dir * t))
    }

    /// Precomputed per-frame projection cache for fast batch screen projection.
    #[inline]
    pub fn projector(&self, rect: eframe::egui::Rect) -> CameraProjector {
        let aspect = rect.width() / rect.height().max(1.0);
        CameraProjector {
            eye: self.eye(),
            vp: self.view_proj(aspect),
            rect,
        }
    }

    /// Project a 3D point into screen coordinates if it faces the camera.
    pub fn project_to_screen(&self, pos: Vec3, rect: eframe::egui::Rect) -> Option<eframe::egui::Pos2> {
        self.projector(rect).project(pos)
    }
}

/// Per-frame cached camera projection (avoids rebuilding `look_at * perspective`
/// thousands of times per frame when projecting places, sites, and units).
#[derive(Clone, Copy, Debug)]
pub struct CameraProjector {
    eye: Vec3,
    vp: Mat4,
    rect: eframe::egui::Rect,
}

impl CameraProjector {
    #[inline]
    pub fn project(&self, pos: Vec3) -> Option<eframe::egui::Pos2> {
        let to_eye = (self.eye - pos).normalize();
        if pos.normalize().dot(to_eye) < 0.12 {
            return None;
        }
        let clip = self.vp * Vec4::new(pos.x, pos.y, pos.z, 1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let inv_w = clip.w.recip();
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        if !(-1.05..=1.05).contains(&ndc_x) || !(-1.05..=1.05).contains(&ndc_y) {
            return None;
        }
        let sx = self.rect.left() + (ndc_x * 0.5 + 0.5) * self.rect.width();
        let sy = self.rect.top() + (0.5 - ndc_y * 0.5) * self.rect.height();
        Some(eframe::egui::pos2(sx, sy))
    }
}

// ---------------------------------------------------------------------------
// Vertex formats
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

/// Static indexed river ribbon vertex (built once at startup, drawn in 2 passes:
/// Pass 0 = dark riverbank casing, Pass 1 = luminous water channel).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RiverVertex {
    /// Centerline point on the displaced globe surface.
    pos: [f32; 3],
    /// Signed offset vector scaled by local half-width multiplier (rank * taper * miter);
    /// end-cap tip vertices also include the outward tangent for circular caps.
    side: [f32; 3],
    /// `[edge (-1|+1), cap (-1|0|+1), rank_norm (0..1), unwrapped map u]`;
    /// `u` runs on past 0 and 1, so ribbons can cross the antimeridian.
    attr: [f32; 4],
}

/// Camera-scaled ribbon vertex (core profile forbids wide `GL_LINES`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RibbonVertex {
    pos: [f32; 3],
    /// Side vector (tangent x up) scaled by the path's `width_scale`; the
    /// shader offsets along it by `u_half_width`.
    side: [f32; 3],
    color: [f32; 4],
    /// `[distance_along_km / 1000, throughput 0..1, edge -1|+1]`
    attr: [f32; 3],
}

/// One lane or path for the dynamic ribbon layers.
#[derive(Clone, Debug)]
pub struct RibbonPath {
    /// Points on (or near) the unit sphere; only their direction is used.
    pub points: Vec<Vec3>,
    pub color: [f32; 4],
    /// 0 = blockaded / starved (amber-red flicker), 1 = healthy (smooth pulse).
    pub throughput: f32,
    /// Sea path: hugs the water surface instead of the terrain.
    pub at_sea: bool,
    /// Ribbon width multiplier: 1.0 for unit paths; shipping lanes scale with
    /// cargo (`~0.55` idle feeder .. `~1.85` imperial trunk artery).
    pub width_scale: f32,
}

impl RibbonPath {
    /// A unit-width path.
    pub fn new(points: Vec<Vec3>, color: [f32; 4], throughput: f32, at_sea: bool) -> Self {
        Self { points, color, throughput, at_sea, width_scale: 1.0 }
    }
}

/// Per-frame render options.
#[derive(Clone, Copy, Debug)]
pub struct GlobePaintOptions {
    pub show_coasts: bool,
    pub show_rivers: bool,
    pub show_borders: bool,
    /// Opacity of the land-influence wash (0 = physical map only).
    pub land_alpha: f32,
    /// Opacity of the maritime-control sheen (0 = hidden).
    pub sea_overlay_alpha: f32,
    /// Seconds, for animation.
    pub time: f32,
    pub suez_open: bool,
    pub panama_open: bool,
    /// Military fog of war: veil terrain and rival washes outside the live
    /// vision mask (see [`ContinuumGlobeRenderer::update_vision`]).
    pub fog_enabled: bool,
    /// Opacity (`0..1`) of the soil arability heatmap overlay (active in Found City mode).
    pub arability_heatmap_alpha: f32,
    /// Polity id (`0..63`) whose >= 16% founding territory is highlighted in the arability
    /// heatmap, or `-1` to shade all land equally (e.g. capital placement).
    pub heatmap_player_id: i32,
}

/// Everything needed to draw one frame of the globe.
#[derive(Clone, Copy, Debug)]
pub struct GlobeView {
    pub camera: Camera,
    /// Width over height of the area the globe is shown in.
    pub aspect: f32,
    /// That area in physical pixels.
    pub size: [i32; 2],
    pub opts: GlobePaintOptions,
}

impl GlobeView {
    /// The view filling `rect` (points) on a display with `pixels_per_point`.
    pub fn new(camera: Camera, rect: eframe::egui::Rect, pixels_per_point: f32, opts: GlobePaintOptions) -> Self {
        // Edges are rounded separately, as egui does for paint callbacks.
        let px = |a: f32, b: f32| ((b * pixels_per_point).round() - (a * pixels_per_point).round()).max(1.0) as i32;
        Self {
            camera,
            aspect: rect.width() / rect.height().max(1.0),
            size: [px(rect.left(), rect.right()), px(rect.top(), rect.bottom())],
            opts,
        }
    }
}

impl Default for GlobePaintOptions {
    fn default() -> Self {
        Self {
            show_coasts: true,
            show_rivers: true,
            show_borders: false,
            land_alpha: 0.72,
            sea_overlay_alpha: 0.55,
            time: 0.0,
            suez_open: false,
            panama_open: false,
            fog_enabled: false,
            arability_heatmap_alpha: 0.0,
            heatmap_player_id: -1,
        }
    }
}

pub fn default_polity_colors() -> [[f32; 3]; MAX_POLITIES] {
    let base: [[f32; 3]; 8] = [
        [0.24, 0.48, 0.92],
        [0.88, 0.25, 0.27],
        [0.16, 0.72, 0.58],
        [0.94, 0.66, 0.18],
        [0.62, 0.34, 0.86],
        [0.36, 0.76, 0.30],
        [0.94, 0.44, 0.20],
        [0.30, 0.74, 0.92],
    ];
    let mut out = [[0.5; 3]; MAX_POLITIES];
    for i in 0..MAX_POLITIES {
        if i < base.len() {
            out[i] = base[i];
        } else {
            let h = ((i as f32) * 137.508) % 360.0;
            let s = match i % 3 {
                0 => 0.72,
                1 => 0.58,
                _ => 0.82,
            };
            let v = match (i / 3) % 3 {
                0 => 0.88,
                1 => 0.74,
                _ => 0.94,
            };
            out[i] = hsv_to_rgb(h, s, v);
        }
    }
    out
}

fn hsv_to_rgb(h_deg: f32, s: f32, v: f32) -> [f32; 3] {
    let c = v * s;
    let x = c * (1.0 - (((h_deg / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match (h_deg as u32 / 60) % 6 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

struct DynamicRibbons {
    vbo: glow::Buffer,
    vao: glow::VertexArray,
    verts: i32,
    capacity: usize,
}

impl DynamicRibbons {
    unsafe fn new(gl: &glow::Context) -> Result<Self, String> {
        let vao = gl.create_vertex_array()?;
        let vbo = gl.create_buffer()?;
        let capacity = 4096;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_size(
            glow::ARRAY_BUFFER,
            (capacity * std::mem::size_of::<RibbonVertex>()) as i32,
            glow::DYNAMIC_DRAW,
        );
        let stride = std::mem::size_of::<RibbonVertex>() as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, stride, 24);
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_f32(3, 3, glow::FLOAT, false, stride, 40);
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        Ok(Self {
            vbo,
            vao,
            verts: 0,
            capacity,
        })
    }

    unsafe fn upload(&mut self, gl: &glow::Context, verts: &[RibbonVertex]) {
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
        if !verts.is_empty() {
            // Fresh storage every time: the last frame may still be drawing the old one.
            self.capacity = self.capacity.max(verts.len().next_power_of_two());
            gl.buffer_data_size(
                glow::ARRAY_BUFFER,
                (self.capacity * std::mem::size_of::<RibbonVertex>()) as i32,
                glow::DYNAMIC_DRAW,
            );
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytemuck::cast_slice(verts));
        }
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        self.verts = verts.len() as i32;
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_buffer(self.vbo);
        gl.delete_vertex_array(self.vao);
    }
}

struct StaticRivers {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    lods: [Vec<RiverRun>; RIVER_LOD_TOL.len()],
}

/// Chunks drawn with one program, in buffer order.
struct RiverRun {
    /// Near water: masked per pixel against the coastline.
    shore: bool,
    chunks: Vec<Chunk>,
}

/// Largest shape error of each river level of detail (globe radii). The
/// coarsest level whose error stays below [`RIVER_LOD_PX`] on screen is drawn.
const RIVER_LOD_TOL: [f32; 4] = [0.0, 0.00006, 0.00014, 0.00030];
const RIVER_LOD_PX: f32 = 0.33;
/// 4K texels that must be land in every direction for a river to skip the
/// shoreline mask (more than the widest ribbon drawn from the farthest camera).
const RIVER_INLAND_TEXELS: usize = 5;
/// Ribbon quads per culling chunk.
const RIVER_CHUNK_QUADS: usize = 32;

/// River ribbon geometry at every level of detail, sharing one vertex and index buffer.
struct RiverMesh {
    verts: Vec<RiverVertex>,
    indices: Vec<u32>,
    lods: [Vec<RiverRun>; RIVER_LOD_TOL.len()],
}

impl StaticRivers {
    unsafe fn new(gl: &glow::Context, mesh: RiverMesh) -> Result<Self, String> {
        let RiverMesh { verts, indices, lods } = mesh;
        let vao = gl.create_vertex_array()?;
        let vbo = gl.create_buffer()?;
        let ebo = gl.create_buffer()?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytemuck::cast_slice(&verts), glow::STATIC_DRAW);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, bytemuck::cast_slice(&indices), glow::STATIC_DRAW);
        let stride = std::mem::size_of::<RiverVertex>() as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, stride, 24);
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        Ok(Self {
            vao,
            vbo,
            ebo,
            lods,
        })
    }

    /// Index ranges to draw for a view whose nearest pixels span `px` globe radii.
    /// Each entry says whether its ranges need the shoreline program.
    fn visible(&self, cull: &ViewCull, px: f32, half_width: f32) -> Vec<(bool, Vec<(i32, i32)>)> {
        let lod = RIVER_LOD_TOL.iter().rposition(|&t| t <= px * RIVER_LOD_PX).unwrap_or(0);
        self.lods[lod]
            .iter()
            .map(|run| (run.shore, cull.ranges(&run.chunks, half_width * 3.0, 2 * (RIVER_CHUNK_QUADS * 6) as i32)))
            .filter(|(_, ranges)| !ranges.is_empty())
            .collect()
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_buffer(self.vbo);
        gl.delete_buffer(self.ebo);
        gl.delete_vertex_array(self.vao);
    }
}

unsafe fn draw_index_ranges(gl: &glow::Context, ranges: &[(i32, i32)]) {
    for &(start, count) in ranges {
        gl.draw_elements(glow::TRIANGLES, count, glow::UNSIGNED_INT, start * 4);
    }
}

struct StaticLines {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    chunks: Vec<Chunk>,
}

/// One-pixel lines drawn as one feathered quad per segment, since `GL_LINES`
/// are jagged without multisampling. Line segments per culling chunk:
const LINE_CHUNK_SEGS: usize = 48;

impl StaticLines {
    unsafe fn new(gl: &glow::Context, data: &[LineVertex]) -> Result<Self, String> {
        // Reorder the segments so each part of the globe is contiguous.
        let bound = |start: usize, segs: &[LineVertex]| {
            Chunk::new(start, segs.len(), segs.iter().map(|v| Vec3::from_array(v.pos)))
        };
        let mut runs: Vec<&[LineVertex]> = data.chunks(LINE_CHUNK_SEGS * 2).collect();
        runs.sort_by_cached_key(|r| bound(0, r).locality_key());
        let data: Vec<LineVertex> = runs.concat();
        let mut chunks = Vec::with_capacity(runs.len());
        let mut start = 0;
        for r in &runs {
            chunks.push(bound(start, r));
            start += r.len();
        }
        let vao = gl.create_vertex_array()?;
        let vbo = gl.create_buffer()?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytemuck::cast_slice(&data), glow::STATIC_DRAW);
        for i in 0..4 {
            gl.enable_vertex_attrib_array(i);
            gl.vertex_attrib_divisor(i, 1);
        }
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        Ok(Self {
            vao,
            vbo,
            chunks,
        })
    }

    unsafe fn draw(&self, gl: &glow::Context, cull: &ViewCull) {
        gl.bind_vertex_array(Some(self.vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
        for (start, count) in cull.ranges(&self.chunks, 0.002, 4 * LINE_CHUNK_SEGS as i32) {
            // Both ends of a segment are attributes of its quad.
            let vertex = std::mem::size_of::<LineVertex>() as i32;
            for end in 0..2 {
                let at = (start + end as i32) * vertex;
                gl.vertex_attrib_pointer_f32(end * 2, 3, glow::FLOAT, false, 2 * vertex, at);
                gl.vertex_attrib_pointer_f32(end * 2 + 1, 4, glow::FLOAT, false, 2 * vertex, at + 12);
            }
            gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, count / 2);
        }
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_buffer(self.vbo);
        gl.delete_vertex_array(self.vao);
    }
}

// ---------------------------------------------------------------------------
// Surface radius model (CPU mirror of the vertex shader's displacement)
// ---------------------------------------------------------------------------

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn relief_radius(elev_m: f32) -> f32 {
    1.0 + RELIEF_LIFT * (elev_m.clamp(0.0, RELIEF_TOP_M) / RELIEF_TOP_M)
}

/// Mesh vertex radii on the `(LON_SEGS+1) x (LAT_SEGS+1)` grid. The same
/// values are uploaded as a vertex attribute, so overlays and markers sit
/// exactly on top of the displaced triangles.
struct RadiusGrid {
    radii: Vec<f32>,
}

impl RadiusGrid {
    /// With the 4K atlas each vertex takes the mean land height over its own
    /// mesh cell footprint (8 x 8 texels: anti-aliased, no spiky peaks);
    /// otherwise bilinear 0.25 deg elevation.
    fn new(world: &ContinuumWorld, visual: Option<&VisualAtlas>) -> Self {
        let mut radii = Vec::with_capacity((MESH_LON_SEGS + 1) * (MESH_LAT_SEGS + 1));
        let (du, dv) = (0.5 / MESH_LON_SEGS as f32, 0.5 / MESH_LAT_SEGS as f32);
        for j in 0..=MESH_LAT_SEGS {
            let v = j as f32 / MESH_LAT_SEGS as f32;
            for i in 0..=MESH_LON_SEGS {
                let u = i as f32 / MESH_LON_SEGS as f32;
                let elev = match visual {
                    Some(a) => a.land_elev_box_mean_uv(u - du, u + du, v - dv, v + dv),
                    None => world.elev_bilinear_uv(u, v),
                };
                radii.push(relief_radius(elev));
            }
        }
        Self { radii }
    }

    /// Upper bound of the mesh surface at a direction (max of the cell corners).
    fn surface_radius(&self, dir: Vec3) -> f32 {
        let (lat, lon) = unit_to_latlon(dir);
        let (u, v) = latlon_to_uv(lat, lon);
        let fi = (u * MESH_LON_SEGS as f32).floor() as usize;
        let fj = (v * MESH_LAT_SEGS as f32).floor() as usize;
        let i0 = fi.min(MESH_LON_SEGS - 1);
        let j0 = fj.min(MESH_LAT_SEGS - 1);
        let row = MESH_LON_SEGS + 1;
        let r = |i: usize, j: usize| self.radii[j * row + i];
        r(i0, j0).max(r(i0 + 1, j0)).max(r(i0, j0 + 1)).max(r(i0 + 1, j0 + 1))
    }

    /// Continuous barycentric radius on the exact displaced globe mesh triangle
    /// (avoids cell-stepped vertical jumps along valley ribbons).
    fn mesh_radius(&self, dir: Vec3) -> f32 {
        let (lat, lon) = unit_to_latlon(dir);
        let (u, v) = latlon_to_uv(lat, lon);
        let gx = u * MESH_LON_SEGS as f32;
        let gy = v * MESH_LAT_SEGS as f32;
        let i0 = (gx.floor() as usize).min(MESH_LON_SEGS - 1);
        let j0 = (gy.floor() as usize).min(MESH_LAT_SEGS - 1);
        let fx = (gx - i0 as f32).clamp(0.0, 1.0);
        let fy = (gy - j0 as f32).clamp(0.0, 1.0);
        let row = MESH_LON_SEGS + 1;
        let r = |i: usize, j: usize| self.radii[j * row + i];
        // Matches globe EBO split: (a, b, c) and (c, b, d) along the b-c diagonal.
        if fx + fy <= 1.0 {
            r(i0, j0) * (1.0 - fx - fy) + r(i0 + 1, j0) * fx + r(i0, j0 + 1) * fy
        } else {
            r(i0 + 1, j0) * (1.0 - fy) + r(i0, j0 + 1) * (1.0 - fx) + r(i0 + 1, j0 + 1) * (fx + fy - 1.0)
        }
    }
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

struct GlobeUniforms {
    u_vp: Option<glow::UniformLocation>,
    u_eye: Option<glow::UniformLocation>,
    u_sun: Option<glow::UniformLocation>,
    u_land_alpha: Option<glow::UniformLocation>,
    u_sea_overlay_alpha: Option<glow::UniformLocation>,
    u_time: Option<glow::UniformLocation>,
    u_has_4k_mask: Option<glow::UniformLocation>,
    u_relief_exag: Option<glow::UniformLocation>,
    u_suez_open: Option<glow::UniformLocation>,
    u_panama_open: Option<glow::UniformLocation>,
    u_fog_enabled: Option<glow::UniformLocation>,
    u_arability_heatmap: Option<glow::UniformLocation>,
    u_heatmap_player: Option<glow::UniformLocation>,
}

struct LineUniforms {
    u_vp: Option<glow::UniformLocation>,
    u_eye: Option<glow::UniformLocation>,
    u_alpha_mul: Option<glow::UniformLocation>,
    u_viewport: Option<glow::UniformLocation>,
}

struct RiverProgram {
    program: glow::Program,
    u_vp: Option<glow::UniformLocation>,
    u_eye: Option<glow::UniformLocation>,
    u_sun: Option<glow::UniformLocation>,
    u_half_width: Option<glow::UniformLocation>,
    u_pass: Option<glow::UniformLocation>,
    u_has_4k_mask: Option<glow::UniformLocation>,
    u_fog_enabled: Option<glow::UniformLocation>,
    u_suez_open: Option<glow::UniformLocation>,
    u_panama_open: Option<glow::UniformLocation>,
    u_tributary_fade: Option<glow::UniformLocation>,
}

impl RiverProgram {
    /// `shore`: mask each pixel against the coastline.
    unsafe fn new(gl: &glow::Context, shore: bool) -> Result<Self, String> {
        let source = |src: &str| if shore { src.replacen("core\n", "core\n#define SHORE\n", 1) } else { src.to_owned() };
        let program = compile_program(gl, &source(RIVER_VERT_SHADER), &source(RIVER_FRAG_SHADER))
            .map_err(|e| format!("river program: {e}"))?;
        gl.use_program(Some(program));
        for (name, unit) in [("u_meta", 1), ("u_albedo", 2), ("u_vision", 7)] {
            crate::gpu_sim::set_sampler(gl, program, name, unit);
        }
        let at = |name| gl.get_uniform_location(program, name);
        Ok(Self {
            program,
            u_vp: at("u_vp"),
            u_eye: at("u_eye"),
            u_sun: at("u_sun"),
            u_half_width: at("u_half_width"),
            u_pass: at("u_pass"),
            u_has_4k_mask: at("u_has_4k_mask"),
            u_fog_enabled: at("u_fog_enabled"),
            u_suez_open: at("u_suez_open"),
            u_panama_open: at("u_panama_open"),
            u_tributary_fade: at("u_tributary_fade"),
        })
    }
}

struct RibbonUniforms {
    u_vp: Option<glow::UniformLocation>,
    u_eye: Option<glow::UniformLocation>,
    u_time: Option<glow::UniformLocation>,
    u_mode: Option<glow::UniformLocation>,
    u_half_width: Option<glow::UniformLocation>,
}

/// The influence field pre-blended for display, one texel per `2x2` quad of field
/// cells. Screen pixels vastly outnumber field cells, so merging the sparse
/// polity lists once per field update beats doing it in every pixel.
///
/// Three textures for land, then the same three for sea:
/// * `RGBA16F`: `(sum of colour * influence, total influence)` of the cell
/// * `RGBA8`: the quad's strongest polity at its four corners, `/ WASH_MAX`
/// * `RGBA8`: the quad's second strongest polity, likewise
struct WashTarget {
    fbo: glow::Framebuffer,
    tex: [glow::Texture; 6],
}

const WASH_BUFFERS: [u32; 6] = [
    glow::COLOR_ATTACHMENT0,
    glow::COLOR_ATTACHMENT1,
    glow::COLOR_ATTACHMENT2,
    glow::COLOR_ATTACHMENT3,
    glow::COLOR_ATTACHMENT4,
    glow::COLOR_ATTACHMENT5,
];

impl WashTarget {
    unsafe fn new(gl: &glow::Context) -> Result<Self, String> {
        let sum = || create_texture(gl, SIM_W, SIM_H, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT, glow::LINEAR, None);
        let top = || create_texture(gl, SIM_W, SIM_H, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, glow::NEAREST, None);
        let tex = [sum()?, top()?, top()?, sum()?, top()?, top()?];
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        for (t, att) in tex.iter().zip(WASH_BUFFERS) {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, att, glow::TEXTURE_2D, Some(*t), 0);
        }
        gl.draw_buffers(&WASH_BUFFERS);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            return Err(format!("wash framebuffer incomplete: 0x{status:04X}"));
        }
        Ok(Self { fbo, tex })
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        for t in self.tex {
            gl.delete_texture(t);
        }
    }
}

/// The image the globe is drawn into (premultiplied alpha). Multisampling it on
/// its own, rather than the whole window, spares the rest of the frame that cost,
/// and averaging the samples while compositing saves a separate resolve pass.
struct GlobeTarget {
    size: [i32; 2],
    /// Inner and outer radius (px) of the ring around the centre the globe's outline is in.
    outline: [f32; 2],
    samples: i32,
    fbo: glow::Framebuffer,
    /// `TEXTURE_2D_MULTISAMPLE` when `samples > 0`, else `TEXTURE_2D`.
    tex: glow::Texture,
    depth: glow::Renderbuffer,
}

impl GlobeTarget {
    unsafe fn new(gl: &glow::Context, size: [i32; 2], samples: i32) -> Result<Self, String> {
        let [w, h] = size;
        let kind = Self::kind(samples);
        let tex = if samples > 0 {
            let tex = gl.create_texture()?;
            gl.bind_texture(kind, Some(tex));
            gl.tex_image_2d_multisample(kind, samples, glow::RGBA8 as i32, w, h, true);
            gl.bind_texture(kind, None);
            tex
        } else {
            create_texture(gl, w as usize, h as usize, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, glow::NEAREST, None)?
        };
        let depth = gl.create_renderbuffer()?;
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth));
        gl.renderbuffer_storage_multisample(glow::RENDERBUFFER, samples, glow::DEPTH_COMPONENT24, w, h);
        gl.bind_renderbuffer(glow::RENDERBUFFER, None);
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, kind, Some(tex), 0);
        gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::DEPTH_ATTACHMENT, glow::RENDERBUFFER, Some(depth));
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        let target = Self { size, outline: [0.0; 2], samples, fbo, tex, depth };
        if status != glow::FRAMEBUFFER_COMPLETE {
            target.destroy(gl);
            return Err(format!("{w}x{h} globe framebuffer ({samples} samples) incomplete: 0x{status:04X}"));
        }
        Ok(target)
    }

    fn kind(samples: i32) -> u32 {
        if samples > 0 { glow::TEXTURE_2D_MULTISAMPLE } else { glow::TEXTURE_2D }
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.delete_framebuffer(self.fbo);
        gl.delete_texture(self.tex);
        gl.delete_renderbuffer(self.depth);
    }
}

/// Radii (px) between which the outline of the globe can lie in an image `height`
/// pixels tall: from a little inside sea level to past the highest relief.
fn outline_ring(camera: &Camera, height: f32) -> [f32; 2] {
    let px = 0.5 * height / (0.5 * camera.fov_y).tan();
    let radius = |r: f32| px * (r / camera.distance).min(0.9999).asin().tan();
    [radius(0.998) - 4.0, radius(1.0 + RELIEF_LIFT) + 4.0]
}

struct CompositeProgram {
    program: glow::Program,
    u_origin: Option<glow::UniformLocation>,
    u_samples: Option<glow::UniformLocation>,
    u_outline: Option<glow::UniformLocation>,
}

impl CompositeProgram {
    unsafe fn new(gl: &glow::Context, multisampled: bool) -> Result<Self, String> {
        let define = if multisampled { "core\n#define MULTISAMPLED\n" } else { "core\n" };
        let program = compile_program(gl, FULLSCREEN_VERT_SHADER, &COMPOSITE_FRAG_SHADER.replacen("core\n", define, 1))
            .map_err(|e| format!("composite program: {e}"))?;
        gl.use_program(Some(program));
        set_sampler(gl, program, "u_globe", 0);
        Ok(Self {
            program,
            u_origin: gl.get_uniform_location(program, "u_origin"),
            u_samples: gl.get_uniform_location(program, "u_samples"),
            u_outline: gl.get_uniform_location(program, "u_outline"),
        })
    }
}

/// What the contents of a [`WashTarget`] were made from.
struct WashKey {
    field: u64,
    colors: [[f32; 3]; MAX_POLITIES],
    /// The part of the globe that was filled in: within `reach` radians of `center`.
    center: Vec3,
    reach: f32,
}

/// How far past the visible cap to fill the wash (radians), so that small camera
/// moves stay covered.
const WASH_MARGIN: f32 = 0.12;

/// Radius (radians) of the cap of the globe a camera at `eye` can see, counting
/// relief that peeks over the horizon.
fn visible_cap(eye: Vec3) -> f32 {
    let over = |r: f32| (1.0 / r.max(1.0)).acos();
    over(eye.length()) + over(1.03)
}

/// Which field cells are land, for each `2x2` quad (RGBA8, corner order
/// `(0,0) (1,0) (0,1) (1,1)`), so washes can stop at the coast.
fn quad_land_mask(world: &ContinuumWorld) -> Vec<u8> {
    let land = |x: usize, y: usize| {
        let class = world.water_class[y.min(SIM_H - 1) * SIM_W + x % SIM_W];
        if class == 0 || class >= 5 { 255u8 } else { 0 }
    };
    let mut out = Vec::with_capacity(SIM_W * SIM_H * 4);
    for y in 0..SIM_H {
        for x in 0..SIM_W {
            out.extend([land(x, y), land(x + 1, y), land(x, y + 1), land(x + 1, y + 1)]);
        }
    }
    out
}

pub struct ContinuumGlobeRenderer {
    wash_program: glow::Program,
    wash_u_colors: Option<glow::UniformLocation>,
    wash_u_cap: Option<glow::UniformLocation>,
    target: Option<GlobeTarget>,
    samples: i32,
    /// `[plain, multisampled]`
    composite_programs: [CompositeProgram; 2],
    wash: WashTarget,
    /// Field version and palette the washes were blended from.
    wash_key: Option<WashKey>,
    quad_land_tex: glow::Texture,

    globe_program: glow::Program,
    globe_uniforms: GlobeUniforms,
    globe_vao: glow::VertexArray,
    globe_vbo: glow::Buffer,
    globe_ebo: glow::Buffer,
    globe_chunks: Vec<Chunk>,

    line_program: glow::Program,
    line_uniforms: LineUniforms,
    coasts: StaticLines,
    borders: StaticLines,

    /// `[inland, shore]`
    river_programs: [RiverProgram; 2],
    rivers: StaticRivers,

    ribbon_program: glow::Program,
    ribbon_uniforms: RibbonUniforms,
    lanes: DynamicRibbons,
    roads: DynamicRibbons,
    paths: DynamicRibbons,

    /// Player's live vision (`VISION_W x VISION_H`, R8, linear).
    /// Rotated on every change: rewriting a texture the GPU is still reading
    /// blocks until the previous frame finishes.
    vision_tex: [glow::Texture; VISION_RING],
    vision_at: usize,
    /// Reusable staging buffer for zero-alloc vision uploads.
    vision_buf: Vec<u8>,
    /// Reusable vertex staging buffer for ribbon builds.
    ribbon_scratch: Vec<RibbonVertex>,
    /// 4K visual atlas textures `(albedo_land_rgba RGBA8, elev R16F m/6000)`,
    /// trilinear-mipmapped; `None` falls back to the 0.25 deg sim textures.
    visual_4k: Option<(glow::Texture, glow::Texture)>,

    radius_grid: RadiusGrid,
}

/// One more than the number of frames that can be in flight.
const VISION_RING: usize = 4;
/// Vision mask resolution (matches the campaign's snapshot grid).
pub const VISION_W: usize = crate::campaign::VISION_W;
pub const VISION_H: usize = crate::campaign::VISION_H;

impl ContinuumGlobeRenderer {
    /// `visual_4k`: optional render-only 4K relief atlas (`data/visual_4k.bin`).
    /// Without it the globe renders from the 0.25 deg simulation textures.
    pub fn new(gl: &glow::Context, world: &ContinuumWorld, visual_4k: Option<&VisualAtlas>) -> Result<Self, String> {
        let globe_program = compile_program(gl, GLOBE_VERT_SHADER, GLOBE_FRAG_SHADER)
            .map_err(|e| format!("globe program: {e}"))?;
        let line_program = compile_program(gl, LINE_VERT_SHADER, LINE_FRAG_SHADER)
            .map_err(|e| format!("line program: {e}"))?;
        let ribbon_program = compile_program(gl, RIBBON_VERT_SHADER, RIBBON_FRAG_SHADER)
            .map_err(|e| format!("ribbon program: {e}"))?;

        let wash_program = compile_program(gl, WASH_VERT_SHADER, WASH_FRAG_SHADER)
            .map_err(|e| format!("wash program: {e}"))?;

        // UV sphere: seam duplicated at u = 0 and u = 1; vertex = (u, v, radius).
        let radius_grid = RadiusGrid::new(world, visual_4k);
        let mut uvs: Vec<[f32; 3]> = Vec::with_capacity((MESH_LON_SEGS + 1) * (MESH_LAT_SEGS + 1));
        for j in 0..=MESH_LAT_SEGS {
            for i in 0..=MESH_LON_SEGS {
                let r = radius_grid.radii[j * (MESH_LON_SEGS + 1) + i];
                uvs.push([i as f32 / MESH_LON_SEGS as f32, j as f32 / MESH_LAT_SEGS as f32, r]);
            }
        }
        let row = (MESH_LON_SEGS + 1) as u32;
        let mut indices: Vec<u32> = Vec::with_capacity(MESH_LON_SEGS * MESH_LAT_SEGS * 6);
        // Emitted in square patches, so off-screen and far-side ones can be skipped.
        let mut globe_chunks = Vec::with_capacity(MESH_LON_SEGS * MESH_LAT_SEGS / (MESH_PATCH * MESH_PATCH));
        for pj in (0..MESH_LAT_SEGS).step_by(MESH_PATCH) {
            for pi in (0..MESH_LON_SEGS).step_by(MESH_PATCH) {
                let start = indices.len();
                for j in pj as u32..(pj + MESH_PATCH) as u32 {
                    for i in pi as u32..(pi + MESH_PATCH) as u32 {
                        let a = j * row + i; // (u, v)
                        let b = a + row; // one row south
                        let c = a + 1; // one column east
                        let d = b + 1;
                        // south x east = up -> CCW seen from outside.
                        indices.extend_from_slice(&[a, b, c, c, b, d]);
                    }
                }
                let corners = indices[start..].iter().map(|&i| {
                    let [u, v, r] = uvs[i as usize];
                    let (lat, lon) = crate::continuum::uv_to_latlon(u, v);
                    latlon_to_unit(lat, lon) * r
                });
                globe_chunks.push(Chunk::new(start, indices.len() - start, corners));
            }
        }

        let coast_data = build_static_lines(&radius_grid, &world.overlays.coastlines, [0.10, 0.14, 0.20, 0.70], 0.0025);
        let river_mesh = build_river_ribbons(&radius_grid, world, visual_4k);
        let border_data = build_static_lines(&radius_grid, &world.overlays.borders, [0.98, 0.80, 0.42, 0.65], 0.0035);

        unsafe {
            let globe_vao = gl.create_vertex_array()?;
            gl.bind_vertex_array(Some(globe_vao));
            let globe_vbo = gl.create_buffer()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(globe_vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytemuck::cast_slice(&uvs), glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 12, 0);
            let globe_ebo = gl.create_buffer()?;
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(globe_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&indices),
                glow::STATIC_DRAW,
            );
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);

            gl.use_program(Some(globe_program));
            for (name, unit) in [
                ("u_elev", 0),
                ("u_meta", 1),
                ("u_albedo", 2),
                ("u_land_ids", 3),
                ("u_land_vals", 4),
                ("u_quad_land", 5),
                ("u_vision", 7),
                ("u_terrain", 8),
                ("u_land_wash", 9),
                ("u_land_top1", 10),
                ("u_land_top2", 11),
                ("u_sea_wash", 12),
                ("u_sea_top1", 13),
                ("u_sea_top2", 14),
            ] {
                crate::gpu_sim::set_sampler(gl, globe_program, name, unit);
            }
            let globe_uniforms = GlobeUniforms {
                u_vp: gl.get_uniform_location(globe_program, "u_vp"),
                u_eye: gl.get_uniform_location(globe_program, "u_eye"),
                u_sun: gl.get_uniform_location(globe_program, "u_sun"),
                u_land_alpha: gl.get_uniform_location(globe_program, "u_land_alpha"),
                u_sea_overlay_alpha: gl.get_uniform_location(globe_program, "u_sea_overlay_alpha"),
                u_time: gl.get_uniform_location(globe_program, "u_time"),
                u_has_4k_mask: gl.get_uniform_location(globe_program, "u_has_4k_mask"),
                u_relief_exag: gl.get_uniform_location(globe_program, "u_relief_exag"),
                u_suez_open: gl.get_uniform_location(globe_program, "u_suez_open"),
                u_panama_open: gl.get_uniform_location(globe_program, "u_panama_open"),
                u_fog_enabled: gl.get_uniform_location(globe_program, "u_fog_enabled"),
                u_arability_heatmap: gl.get_uniform_location(globe_program, "u_arability_heatmap"),
                u_heatmap_player: gl.get_uniform_location(globe_program, "u_heatmap_player"),
            };
            let line_uniforms = LineUniforms {
                u_vp: gl.get_uniform_location(line_program, "u_vp"),
                u_eye: gl.get_uniform_location(line_program, "u_eye"),
                u_alpha_mul: gl.get_uniform_location(line_program, "u_alpha_mul"),
                u_viewport: gl.get_uniform_location(line_program, "u_viewport"),
            };
            gl.use_program(Some(wash_program));
            for (name, unit) in [("u_land_ids", 0), ("u_land_vals", 1), ("u_sea_ids", 2), ("u_sea_vals", 3), ("u_act", 4)] {
                set_sampler(gl, wash_program, name, unit);
            }
            let quad_land_tex = create_texture(
                gl,
                SIM_W,
                SIM_H,
                glow::RGBA8,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::NEAREST,
                Some(&quad_land_mask(world)),
            )?;
            let river_programs = [RiverProgram::new(gl, false)?, RiverProgram::new(gl, true)?];
            let ribbon_uniforms = RibbonUniforms {
                u_vp: gl.get_uniform_location(ribbon_program, "u_vp"),
                u_eye: gl.get_uniform_location(ribbon_program, "u_eye"),
                u_time: gl.get_uniform_location(ribbon_program, "u_time"),
                u_mode: gl.get_uniform_location(ribbon_program, "u_mode"),
                u_half_width: gl.get_uniform_location(ribbon_program, "u_half_width"),
            };

            gl.use_program(None);
            let lit = vec![255u8; VISION_W * VISION_H];
            let vision = || {
                crate::gpu_sim::create_texture(
                    gl, VISION_W, VISION_H, glow::R8, glow::RED, glow::UNSIGNED_BYTE, glow::LINEAR, Some(&lit),
                )
            };
            let vision_tex = [vision()?, vision()?, vision()?, vision()?];
            let visual_4k = match visual_4k {
                Some(a) => Some(upload_visual_4k(gl, a)?),
                None => None,
            };

            let composite_programs = [CompositeProgram::new(gl, false)?, CompositeProgram::new(gl, true)?];
            gl.use_program(None);

            Ok(Self {
                target: None,
                samples: 0,
                composite_programs,
                wash_program,
                wash_u_colors: gl.get_uniform_location(wash_program, "u_polity_colors"),
                wash_u_cap: gl.get_uniform_location(wash_program, "u_cap"),
                wash: WashTarget::new(gl)?,
                wash_key: None,
                quad_land_tex,
                globe_program,
                globe_uniforms,
                globe_vao,
                globe_vbo,
                globe_ebo,
                globe_chunks,
                line_program,
                line_uniforms,
                coasts: StaticLines::new(gl, &coast_data)?,
                borders: StaticLines::new(gl, &border_data)?,
                river_programs,
                rivers: StaticRivers::new(gl, river_mesh)?,
                ribbon_program,
                ribbon_uniforms,
                lanes: DynamicRibbons::new(gl)?,
                roads: DynamicRibbons::new(gl)?,
                paths: DynamicRibbons::new(gl)?,
                vision_tex,
                vision_at: 0,
                vision_buf: vec![255u8; VISION_W * VISION_H],
                ribbon_scratch: Vec::with_capacity(4096),
                visual_4k,
                radius_grid,
            })
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.wash_program);
            self.wash.destroy(gl);
            if let Some(t) = &self.target {
                t.destroy(gl);
            }
            for p in &self.composite_programs {
                gl.delete_program(p.program);
            }
            gl.delete_texture(self.quad_land_tex);
            gl.delete_program(self.globe_program);
            gl.delete_program(self.line_program);
            for p in &self.river_programs {
                gl.delete_program(p.program);
            }
            gl.delete_program(self.ribbon_program);
            gl.delete_vertex_array(self.globe_vao);
            gl.delete_buffer(self.globe_vbo);
            gl.delete_buffer(self.globe_ebo);
            self.coasts.destroy(gl);
            self.rivers.destroy(gl);
            self.borders.destroy(gl);
            self.lanes.destroy(gl);
            self.roads.destroy(gl);
            self.paths.destroy(gl);
            for t in self.vision_tex {
                gl.delete_texture(t);
            }
            if let Some((albedo, elev)) = self.visual_4k {
                gl.delete_texture(albedo);
                gl.delete_texture(elev);
            }
        }
    }

    /// Whether the crisp 4K relief atlas is live (else 0.25 deg sim textures).
    pub fn has_visual_4k(&self) -> bool {
        self.visual_4k.is_some()
    }

    /// Upload the player's live vision (`VISION_W x VISION_H` values in
    /// 0..1, row 0 = north) for the fog-of-war mist.
    pub fn update_vision(&mut self, gl: &glow::Context, vision: &[f32]) {
        if vision.len() != VISION_W * VISION_H {
            return;
        }
        let mut changed = false;
        for (dst, &v) in self.vision_buf.iter_mut().zip(vision.iter()) {
            let q = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            changed |= *dst != q;
            *dst = q;
        }
        if !changed {
            return;
        }
        self.vision_at = (self.vision_at + 1) % VISION_RING;
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.vision_tex[self.vision_at]));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                VISION_W as i32,
                VISION_H as i32,
                glow::RED,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(&self.vision_buf),
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    /// Height of the rendered terrain at a direction (for markers / labels).
    pub fn surface_radius(&self, dir: Vec3) -> f32 {
        self.radius_grid.surface_radius(dir)
    }

    /// Shipping lanes, drawn as elevated arcs over water with a hub-to-port
    /// pulse; low throughput flickers amber/red and `width_scale` follows the
    /// cargo volume.
    pub fn update_shipping_lanes(&mut self, gl: &glow::Context, lanes: &[RibbonPath]) {
        self.ribbon_scratch.clear();
        for l in lanes {
            build_ribbon(&mut self.ribbon_scratch, &l.points, l.color, l.throughput, l.width_scale, |_dir, s, total| {
                // Gentle arch proportional to lane length, flat at both ends.
                let arch = (0.018 * (total / 3000.0)).min(0.022);
                1.004 + arch * (std::f32::consts::PI * s / total.max(1e-3)).sin()
            });
        }
        unsafe { self.lanes.upload(gl, &self.ribbon_scratch) };
    }

    /// Overland Stone Highways (`throughput < 0.5`) and Railways (`throughput >= 0.5`),
    /// hugging the displaced land surface.
    pub fn update_roads(&mut self, gl: &glow::Context, roads: &[RibbonPath]) {
        self.ribbon_scratch.clear();
        let grid = &self.radius_grid;
        for r in roads {
            build_ribbon(&mut self.ribbon_scratch, &r.points, r.color, r.throughput, r.width_scale, |dir, _s, _t| {
                grid.surface_radius(dir) + 0.0022
            });
        }
        unsafe { self.roads.upload(gl, &self.ribbon_scratch) };
    }

    /// Army & fleet movement paths, hugging the displaced terrain.
    pub fn update_unit_paths(&mut self, gl: &glow::Context, paths: &[RibbonPath]) {
        self.ribbon_scratch.clear();
        let grid = &self.radius_grid;
        for p in paths {
            let at_sea = p.at_sea;
            build_ribbon(&mut self.ribbon_scratch, &p.points, p.color, p.throughput, p.width_scale, |dir, _s, _t| {
                if at_sea {
                    1.0035
                } else {
                    grid.surface_radius(dir) + 0.0035
                }
            });
        }
        unsafe { self.paths.upload(gl, &self.ribbon_scratch) };
    }

    /// Samples per pixel for [`Self::render`]; 0 turns multisampling off.
    pub fn set_samples(&mut self, samples: i32) {
        self.samples = samples;
    }

    /// Draw the globe off screen, ready for [`Self::composite`]. Call outside the
    /// window's own render pass, which would otherwise have to be split in two.
    pub fn render(
        &mut self,
        gl: &glow::Context,
        sim: &mut GpuFieldSim,
        colors: &[[f32; 3]; MAX_POLITIES],
        view: &GlobeView,
    ) {
        self.prepare(gl, sim, colors, &view.camera);
        unsafe {
            let saved = SavedGlState::capture(gl);
            if self.target.as_ref().is_none_or(|t| t.size != view.size || t.samples != self.samples) {
                if let Some(old) = self.target.take() {
                    old.destroy(gl);
                }
                self.target = match GlobeTarget::new(gl, view.size, self.samples) {
                    Ok(t) => Some(t),
                    Err(e) if self.samples > 0 => {
                        eprintln!("{e}; continuing without anti-aliasing");
                        self.samples = 0;
                        GlobeTarget::new(gl, view.size, 0).map_err(|e| eprintln!("{e}")).ok()
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        None
                    }
                };
            }
            if let Some(t) = &mut self.target {
                t.outline = outline_ring(&view.camera, view.size[1] as f32);
            }
            if let Some(t) = &self.target {
                let [w, h] = t.size;
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.fbo));
                gl.viewport(0, 0, w, h);
                gl.disable(glow::SCISSOR_TEST);
                gl.color_mask(true, true, true, true);
                gl.clear_color(0.0, 0.0, 0.0, 0.0);
                gl.clear(glow::COLOR_BUFFER_BIT);
                self.paint(gl, sim, &view.camera, view.aspect, &view.opts);
            }
            saved.restore(gl);
        }
    }

    /// Lay the image from [`Self::render`] over what the current viewport shows.
    pub fn composite(&self, gl: &glow::Context) {
        let Some(t) = &self.target else {
            return;
        };
        unsafe {
            let saved = SavedGlState::capture(gl);
            let blend = [glow::BLEND_SRC_RGB, glow::BLEND_DST_RGB, glow::BLEND_SRC_ALPHA, glow::BLEND_DST_ALPHA]
                .map(|p| gl.get_parameter_i32(p) as u32);
            let mut view = [0i32; 4];
            gl.get_parameter_i32_slice(glow::VIEWPORT, &mut view);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            let p = &self.composite_programs[(t.samples > 0) as usize];
            gl.use_program(Some(p.program));
            gl.uniform_2_i32(p.u_origin.as_ref(), view[0], view[1]);
            gl.uniform_1_i32(p.u_samples.as_ref(), t.samples);
            gl.uniform_2_f32(p.u_outline.as_ref(), t.outline[0], t.outline[1]);
            let kind = GlobeTarget::kind(t.samples);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(kind, Some(t.tex));
            gl.bind_vertex_array(Some(self.globe_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_texture(kind, None);
            gl.blend_func_separate(blend[0], blend[1], blend[2], blend[3]);
            saved.restore(gl);
        }
    }

    /// Blend the current field for display around `camera`; free when field,
    /// palette and view are unchanged. [`Self::render`] does this itself.
    pub fn prepare(
        &mut self,
        gl: &glow::Context,
        sim: &mut GpuFieldSim,
        colors: &[[f32; 3]; MAX_POLITIES],
        camera: &Camera,
    ) {
        let eye = camera.eye();
        let (center, cap) = (eye.normalize(), visible_cap(eye));
        let field = sim.version();
        if self.wash_key.as_ref().is_some_and(|k| {
            k.field == field && k.colors == *colors && k.center.angle_between(center) + cap <= k.reach
        }) {
            return;
        }
        let reach = cap + WASH_MARGIN;
        self.wash_key = Some(WashKey { field, colors: *colors, center, reach });
        let act = sim.activity_tex(gl);
        let ([land_ids, land_vals], [sea_ids, sea_vals]) = (sim.current_land_textures(), sim.current_sea_textures());
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.color_mask(true, true, true, true);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.wash.fbo));
            gl.draw_buffers(&WASH_BUFFERS);
            gl.viewport(0, 0, SIM_W as i32, SIM_H as i32);
            gl.use_program(Some(self.wash_program));
            gl.uniform_3_f32_slice(self.wash_u_colors.as_ref(), bytemuck::cast_slice(colors));
            // A tile reaches at most 1.5 degrees from its centre.
            let edge = (reach + 0.027).min(std::f32::consts::PI).cos();
            gl.uniform_4_f32(self.wash_u_cap.as_ref(), center.x, center.y, center.z, edge);
            let units = [land_ids, land_vals, sea_ids, sea_vals, act];
            for (i, t) in units.iter().enumerate() {
                bind_tex(gl, i as u32, Some(*t));
            }
            gl.bind_vertex_array(Some(self.globe_vao));
            gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, (ACT_W * ACT_H) as i32);
            for i in 0..units.len() as u32 {
                bind_tex(gl, i, None);
            }
            saved.restore(gl);
        }
    }

    /// Draw into the current framebuffer and viewport.
    fn paint(&self, gl: &glow::Context, sim: &GpuFieldSim, camera: &Camera, aspect: f32, opts: &GlobePaintOptions) {
        let vp = camera.view_proj(aspect);
        let eye = camera.eye();
        let cull = ViewCull::new(vp, eye);
        let sun_dir = (eye.normalize() + Vec3::new(0.45, 0.55, 0.25)).normalize();

        unsafe {
            let saved_active = gl.get_parameter_i32(glow::ACTIVE_TEXTURE);
            let saved_blend = gl.is_enabled(glow::BLEND);
            let saved_depth = gl.is_enabled(glow::DEPTH_TEST);
            let saved_cull = gl.is_enabled(glow::CULL_FACE);
            let saved_blend_src_rgb = gl.get_parameter_i32(glow::BLEND_SRC_RGB) as u32;
            let saved_blend_dst_rgb = gl.get_parameter_i32(glow::BLEND_DST_RGB) as u32;
            let saved_blend_src_a = gl.get_parameter_i32(glow::BLEND_SRC_ALPHA) as u32;
            let saved_blend_dst_a = gl.get_parameter_i32(glow::BLEND_DST_ALPHA) as u32;
            let mut cm = [1i32; 4];
            gl.get_parameter_i32_slice(glow::COLOR_WRITEMASK, &mut cm);

            gl.color_mask(true, true, true, true);
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.depth_mask(true);
            gl.clear(glow::DEPTH_BUFFER_BIT);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
            gl.front_face(glow::CCW);
            gl.disable(glow::BLEND);

            // ---- 1. Globe surface ----
            gl.use_program(Some(self.globe_program));
            let gu = &self.globe_uniforms;
            if let Some(loc) = &gu.u_vp { gl.uniform_matrix_4_f32_slice(Some(loc), false, vp.as_ref()); }
            if let Some(loc) = &gu.u_eye { gl.uniform_3_f32(Some(loc), eye.x, eye.y, eye.z); }
            if let Some(loc) = &gu.u_sun { gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z); }
            if let Some(loc) = &gu.u_land_alpha { gl.uniform_1_f32(Some(loc), opts.land_alpha.clamp(0.0, 1.0)); }
            if let Some(loc) = &gu.u_sea_overlay_alpha { gl.uniform_1_f32(Some(loc), opts.sea_overlay_alpha.clamp(0.0, 1.0)); }
            if let Some(loc) = &gu.u_time { gl.uniform_1_f32(Some(loc), opts.time); }
            let has_4k = self.visual_4k.is_some();
            if let Some(loc) = &gu.u_has_4k_mask { gl.uniform_1_f32(Some(loc), if has_4k { 1.0 } else { 0.0 }); }
            if let Some(loc) = &gu.u_relief_exag { gl.uniform_1_f32(Some(loc), if has_4k { RELIEF_EXAG_4K } else { RELIEF_EXAG_SIM }); }
            if let Some(loc) = &gu.u_suez_open { gl.uniform_1_i32(Some(loc), opts.suez_open as i32); }
            if let Some(loc) = &gu.u_panama_open { gl.uniform_1_i32(Some(loc), opts.panama_open as i32); }
            if let Some(loc) = &gu.u_fog_enabled { gl.uniform_1_f32(Some(loc), if opts.fog_enabled { 1.0 } else { 0.0 }); }
            if let Some(loc) = &gu.u_arability_heatmap {
                gl.uniform_1_f32(Some(loc), opts.arability_heatmap_alpha.clamp(0.0, 1.0));
            }
            if let Some(loc) = &gu.u_heatmap_player {
                gl.uniform_1_i32(Some(loc), opts.heatmap_player_id);
            }

            let [l03, l47] = sim.current_land_textures();
            let [land_wash, land_top1, land_top2, sea_wash, sea_top1, sea_top2] = self.wash.tex;
            let vision_tex = self.vision_tex[self.vision_at];
            let (albedo_tex, elev_tex) = self.visual_4k.unwrap_or((sim.albedo_tex(), sim.terrain_tex()));
            let units = [
                elev_tex,
                sim.meta_tex(),
                albedo_tex,
                l03,
                l47,
                self.quad_land_tex,
                vision_tex, // unit 6 is free
                vision_tex,
                sim.terrain_tex(),
                land_wash,
                land_top1,
                land_top2,
                sea_wash,
                sea_top1,
                sea_top2,
            ];
            for (i, t) in units.iter().enumerate() {
                bind_tex(gl, i as u32, Some(*t));
            }
            gl.bind_vertex_array(Some(self.globe_vao));
            draw_index_ranges(gl, &cull.ranges(&self.globe_chunks, 0.0, 0));

            // ---- 2. Rivers (two-pass smooth cased cartographic ribbons) ----
            gl.disable(glow::CULL_FACE);
            gl.enable(glow::BLEND);
            // Alpha accumulates as coverage, so the result can be composited (see `render`).
            gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            gl.depth_mask(false);
            let alt = (camera.distance - 1.0).max(0.05);
            let mut view = [0i32; 4];
            gl.get_parameter_i32_slice(glow::VIEWPORT, &mut view);
            if opts.show_rivers {
                let river_hw = river_half_width(alt);
                // Subtle orbital decluttering for minor rank-2 tributaries while keeping major rivers bold.
                let trib_fade = 0.62 + 0.38 * (1.0 - smoothstep(1.05, 2.35, alt));
                for p in &self.river_programs {
                    gl.use_program(Some(p.program));
                    gl.uniform_matrix_4_f32_slice(p.u_vp.as_ref(), false, vp.as_ref());
                    gl.uniform_3_f32(p.u_eye.as_ref(), eye.x, eye.y, eye.z);
                    gl.uniform_3_f32(p.u_sun.as_ref(), sun_dir.x, sun_dir.y, sun_dir.z);
                    gl.uniform_1_f32(p.u_half_width.as_ref(), river_hw);
                    gl.uniform_1_f32(p.u_has_4k_mask.as_ref(), if has_4k { 1.0 } else { 0.0 });
                    gl.uniform_1_f32(p.u_fog_enabled.as_ref(), if opts.fog_enabled { 1.0 } else { 0.0 });
                    gl.uniform_1_i32(p.u_suez_open.as_ref(), opts.suez_open as i32);
                    gl.uniform_1_i32(p.u_panama_open.as_ref(), opts.panama_open as i32);
                    gl.uniform_1_f32(p.u_tributary_fade.as_ref(), trib_fade);
                }
                let px = 2.0 * alt * (0.5 * camera.fov_y).tan() / view[3].max(1) as f32;
                let runs = self.rivers.visible(&cull, px, river_hw);
                gl.bind_vertex_array(Some(self.rivers.vao));
                // Pass 0: unified dark riverbank casing; Pass 1: luminous water channel on top
                // so every confluence merges liquid-to-liquid with an unbroken bank outline.
                for pass in 0..2 {
                    for (shore, ranges) in &runs {
                        let p = &self.river_programs[*shore as usize];
                        gl.use_program(Some(p.program));
                        gl.uniform_1_i32(p.u_pass.as_ref(), pass);
                        draw_index_ranges(gl, ranges);
                    }
                }
            }

            // ---- 2b. Static vector overlays (coastlines, borders) ----
            if opts.show_coasts || opts.show_borders {
                gl.use_program(Some(self.line_program));
                let lu = &self.line_uniforms;
                if let Some(loc) = &lu.u_vp { gl.uniform_matrix_4_f32_slice(Some(loc), false, vp.as_ref()); }
                if let Some(loc) = &lu.u_eye { gl.uniform_3_f32(Some(loc), eye.x, eye.y, eye.z); }
                if let Some(loc) = &lu.u_alpha_mul { gl.uniform_1_f32(Some(loc), 1.0); }
                gl.uniform_2_f32(lu.u_viewport.as_ref(), view[2] as f32, view[3] as f32);
                if opts.show_coasts {
                    // The 4K mask draws its own crisp coast: fade the simplified
                    // vector coastline as the camera closes in.
                    let coast_mul = if has_4k { 0.12 + 0.88 * smoothstep(0.12, 0.60, alt) } else { 1.0 };
                    if let Some(loc) = &lu.u_alpha_mul { gl.uniform_1_f32(Some(loc), coast_mul); }
                    self.coasts.draw(gl, &cull);
                    if let Some(loc) = &lu.u_alpha_mul { gl.uniform_1_f32(Some(loc), 1.0); }
                }
                if opts.show_borders {
                    self.borders.draw(gl, &cull);
                }
            }

            // ---- 3. Animated ribbons: shipping lanes, then unit paths ----
            gl.use_program(Some(self.ribbon_program));
            let ru = &self.ribbon_uniforms;
            if let Some(loc) = &ru.u_vp { gl.uniform_matrix_4_f32_slice(Some(loc), false, vp.as_ref()); }
            if let Some(loc) = &ru.u_eye { gl.uniform_3_f32(Some(loc), eye.x, eye.y, eye.z); }
            if let Some(loc) = &ru.u_time { gl.uniform_1_f32(Some(loc), opts.time); }
            // Roughly constant on-screen width: scale with altitude.
            for (layer, mode, width) in [(&self.roads, 2, 0.0022), (&self.lanes, 0, 0.0022), (&self.paths, 1, 0.0030)] {
                if layer.verts == 0 {
                    continue;
                }
                if let Some(loc) = &ru.u_mode { gl.uniform_1_i32(Some(loc), mode); }
                if let Some(loc) = &ru.u_half_width { gl.uniform_1_f32(Some(loc), width * alt); }
                gl.bind_vertex_array(Some(layer.vao));
                gl.draw_arrays(glow::TRIANGLES, 0, layer.verts);
            }

            // ---- Restore clean state for egui & overlays (e.g. Steam Overlay) ----
            for i in 0..units.len() as u32 {
                bind_tex(gl, i, None);
            }
            gl.active_texture(saved_active as u32);
            gl.depth_mask(true);
            gl.color_mask(cm[0] != 0, cm[1] != 0, cm[2] != 0, cm[3] != 0);
            gl.blend_func_separate(saved_blend_src_rgb, saved_blend_dst_rgb, saved_blend_src_a, saved_blend_dst_a);
            if saved_blend { gl.enable(glow::BLEND); } else { gl.disable(glow::BLEND); }
            if saved_depth { gl.enable(glow::DEPTH_TEST); } else { gl.disable(glow::DEPTH_TEST); }
            if saved_cull { gl.enable(glow::CULL_FACE); } else { gl.disable(glow::CULL_FACE); }
            gl.bind_vertex_array(None);
            gl.use_program(None);
        }
    }
}

/// Upload the 4K atlas as `(albedo_land_rgba RGBA8, elev R16F = m / 6000)`,
/// REPEAT in s, CLAMP_TO_EDGE in t, trilinear mipmaps (no shimmer when the
/// whole globe is in view, razor-sharp magnified close-ups).
unsafe fn upload_visual_4k(gl: &glow::Context, a: &VisualAtlas) -> Result<(glow::Texture, glow::Texture), String> {
    let albedo = crate::gpu_sim::create_texture(
        gl,
        a.width,
        a.height,
        glow::RGBA8,
        glow::RGBA,
        glow::UNSIGNED_BYTE,
        glow::LINEAR,
        Some(&a.albedo_land_rgba),
    )?;
    let elev_f: Vec<f32> = a.elev_i16.iter().map(|&e| e as f32 / 6000.0).collect();
    let elev = crate::gpu_sim::create_texture(
        gl,
        a.width,
        a.height,
        glow::R16F,
        glow::RED,
        glow::FLOAT,
        glow::LINEAR,
        Some(bytemuck::cast_slice(&elev_f)),
    )?;
    for t in [albedo, elev] {
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR_MIPMAP_LINEAR as i32);
        gl.generate_mipmap(glow::TEXTURE_2D);
    }
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok((albedo, elev))
}

/// Densify on the sphere so no segment exceeds `max_step_rad`.
fn densify_slerp(points: &[Vec3], max_step_rad: f32) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(points.len() * 2);
    for (k, w) in points.windows(2).enumerate() {
        let a = w[0].normalize_or_zero();
        let b = w[1].normalize_or_zero();
        if a == Vec3::ZERO || b == Vec3::ZERO {
            continue;
        }
        if k == 0 || out.is_empty() {
            out.push(a);
        }
        let ang = a.dot(b).clamp(-1.0, 1.0).acos();
        let n = ((ang / max_step_rad).ceil() as usize).clamp(1, 512);
        let sin_ang = ang.sin();
        for s in 1..=n {
            let t = s as f32 / n as f32;
            let p = if sin_ang < 1e-5 {
                a.lerp(b, t).normalize()
            } else {
                (a * ((1.0 - t) * ang).sin() + b * (t * ang).sin()) / sin_ang
            };
            out.push(p);
        }
    }
    if out.is_empty() {
        if let Some(p) = points.first() {
            out.push(p.normalize_or_zero());
        }
    }
    out
}

/// Build a ribbon (two triangles per segment). `radius(dir, s_km, total_km)`;
/// `width_scale` multiplies the camera-scaled half-width.
fn build_ribbon(
    out: &mut Vec<RibbonVertex>,
    points: &[Vec3],
    color: [f32; 4],
    throughput: f32,
    width_scale: f32,
    radius: impl Fn(Vec3, f32, f32) -> f32,
) {
    if points.len() < 2 {
        return;
    }
    let dense = densify_slerp(points, 0.25_f32.to_radians());
    if dense.len() < 2 {
        return;
    }
    let mut along = Vec::with_capacity(dense.len());
    let mut s = 0.0f32;
    along.push(0.0);
    for w in dense.windows(2) {
        s += w[0].dot(w[1]).clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
        along.push(s);
    }
    let total = s.max(1e-3);
    let thr = throughput.clamp(0.0, 1.0);
    let width = width_scale.clamp(0.1, 4.0);
    let n = dense.len();
    let mut pos = Vec::with_capacity(n);
    let mut side = Vec::with_capacity(n);
    for i in 0..n {
        let d = dense[i];
        let prev = dense[i.saturating_sub(1)];
        let next = dense[(i + 1).min(n - 1)];
        let tangent = (next - prev).normalize_or_zero();
        let sd = tangent.cross(d).normalize_or_zero();
        side.push(sd * width);
        pos.push(d * radius(d, along[i], total));
    }
    for i in 0..n - 1 {
        let v = |k: usize, edge: f32| RibbonVertex {
            pos: pos[k].to_array(),
            side: side[k].to_array(),
            color,
            attr: [along[k] / 1000.0, thr, edge],
        };
        let (a0, a1, b0, b1) = (v(i, -1.0), v(i, 1.0), v(i + 1, -1.0), v(i + 1, 1.0));
        out.extend_from_slice(&[a0, a1, b0, b0, a1, b1]);
    }
}

fn build_static_lines(grid: &RadiusGrid, lines: &[OverlayPolyline], base: [f32; 4], lift: f32) -> Vec<LineVertex> {
    let mut out = Vec::new();
    for line in lines {
        let alpha_scale = (0.55 + 0.10 * line.rank as f32).min(1.0);
        let col = [base[0], base[1], base[2], base[3] * alpha_scale];
        let pts: Vec<Vec3> = line
            .points
            .iter()
            .map(|&(lat, lon)| latlon_to_unit(lat, lon))
            .collect();
        for w in pts.windows(2) {
            // Skip antimeridian wrap artifacts.
            if w[0].distance_squared(w[1]) > 0.05 {
                continue;
            }
            for &d in w {
                out.push(LineVertex {
                    pos: (d * (grid.surface_radius(d) + lift)).to_array(),
                    color: col,
                });
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RiverEndKind {
    Headwater,
    Confluence,
    Mouth,
}

/// Centripetal Catmull-Rom spline smoothing on the unit sphere. Passes through
/// every original vertex (staying faithful to `RiverIndex` tactical lines) while
/// turning angular bends into smooth organic meanders with adaptive step density.
fn smooth_catmull_rom_sphere(pts: &[Vec3]) -> Vec<Vec3> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let max_step = 0.14_f32.to_radians();
    if pts.len() == 2 {
        return densify_slerp(pts, max_step);
    }
    let mut out = Vec::with_capacity(pts.len() * 4);
    out.push(pts[0]);
    for i in 0..pts.len() - 1 {
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p0 = if i > 0 {
            pts[i - 1]
        } else {
            (2.0 * p1 - p2).normalize_or_zero()
        };
        let p3 = if i + 2 < pts.len() {
            pts[i + 2]
        } else {
            (2.0 * p2 - p1).normalize_or_zero()
        };

        let ang = p1.dot(p2).clamp(-1.0, 1.0).acos();
        let d01 = (p1 - p0).normalize_or_zero();
        let d12 = (p2 - p1).normalize_or_zero();
        let d23 = (p3 - p2).normalize_or_zero();
        let turn = (1.0 - d01.dot(d12).clamp(-1.0, 1.0)).max(1.0 - d12.dot(d23).clamp(-1.0, 1.0));
        let by_len = (ang / max_step).ceil() as usize;
        let by_turn = (1.0 + turn.sqrt() * 5.0).ceil() as usize;
        let steps = by_len.max(by_turn).clamp(2, 12);

        let dt0 = p0.distance(p1).max(1e-5).sqrt();
        let dt1 = p1.distance(p2).max(1e-5).sqrt();
        let dt2 = p2.distance(p3).max(1e-5).sqrt();
        let t0 = 0.0f32;
        let t1 = t0 + dt0;
        let t2 = t1 + dt1;
        let t3 = t2 + dt2;

        for s in 1..=steps {
            if s == steps {
                out.push(p2);
                continue;
            }
            let t = t1 + (t2 - t1) * (s as f32 / steps as f32);
            let a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0));
            let a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1));
            let a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2));
            let b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0));
            let b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1));
            let c = b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1));
            let u = c.normalize_or_zero();
            if u != Vec3::ZERO {
                out.push(u);
            }
        }
    }
    out
}

/// Stitch degree-2 chains of the same rank whose endpoints meet within `snap_rad`,
/// eliminating artificial seams where Natural Earth splits a river across borders or chunks.
fn stitch_river_chains(mut chains: Vec<(u8, Vec<Vec3>)>) -> Vec<(u8, Vec<Vec3>)> {
    let snap_sq = 0.0006_f32.powi(2); // ~3.8 km on unit sphere
    loop {
        let mut merged_any = false;
        let n = chains.len();
        let mut i = 0;
        while i < chains.len() {
            if chains[i].1.len() < 2 {
                i += 1;
                continue;
            }
            let rank = chains[i].0;
            let mut joined = false;
            for end_i in [false, true] {
                let pi = if end_i { *chains[i].1.last().unwrap() } else { chains[i].1[0] };
                // Count how many other endpoints (any rank) touch pi; only stitch clean degree-2 joins.
                let mut match_j: Option<(usize, bool)> = None;
                let mut degree = 0usize;
                for (j, (rj, pj)) in chains.iter().enumerate() {
                    if j == i || pj.len() < 2 {
                        continue;
                    }
                    let d0 = pi.distance_squared(pj[0]);
                    let d1 = pi.distance_squared(*pj.last().unwrap());
                    if d0 < snap_sq {
                        degree += 1;
                        if *rj == rank {
                            match_j = Some((j, false));
                        }
                    }
                    if d1 < snap_sq {
                        degree += 1;
                        if *rj == rank {
                            match_j = Some((j, true));
                        }
                    }
                }
                if degree == 1 {
                    if let Some((j, end_j)) = match_j {
                        let (_, mut other) = chains.remove(j);
                        let target = if j < i { i - 1 } else { i };
                        if !end_i {
                            chains[target].1.reverse();
                        }
                        if end_j {
                            other.reverse();
                        }
                        chains[target].1.extend(other.into_iter().skip(1));
                        i = target;
                        joined = true;
                        merged_any = true;
                        break;
                    }
                }
            }
            if !joined {
                i += 1;
            }
        }
        if !merged_any || chains.len() == n {
            break;
        }
    }
    chains
}

/// Rank-based visual width multiplier and normalized prominence (`0..1`).
#[inline]
fn river_rank_style(rank: u8) -> (f32, f32) {
    match rank {
        5.. => (1.32, 1.00),
        4 => (1.08, 0.72),
        3 => (0.84, 0.42),
        2 => (0.64, 0.16),
        _ => (0.48, 0.00),
    }
}

/// True if `dir` sits on or directly adjacent to a sea/lake pixel in the 0.25 deg grid.
fn near_world_water(world: &ContinuumWorld, dir: Vec3) -> bool {
    let (lat, lon) = unit_to_latlon(dir);
    let (px, py) = world.latlon_to_px(lat, lon);
    let (w, h) = (world.width as i32, world.height as i32);
    for dy in -1..=1 {
        let y = (py as i32 + dy).clamp(0, h - 1) as usize;
        for dx in -1..=1 {
            let x = (px as i32 + dx).rem_euclid(w) as usize;
            let wc = world.water_class[y * world.width + x];
            if (1..=4).contains(&wc) {
                return true;
            }
        }
    }
    false
}

/// Build smooth, mitered, round-capped indexed river ribbons sorted from minor
/// tributaries up to major trunks, at every level of detail.
fn build_river_ribbons(grid: &RadiusGrid, world: &ContinuumWorld, visual: Option<&VisualAtlas>) -> RiverMesh {
    // 1. Convert polylines to 3D chains, splitting at antimeridian jumps.
    let mut raw_chains: Vec<(u8, Vec<Vec3>)> = Vec::with_capacity(world.overlays.rivers.len());
    for line in &world.overlays.rivers {
        if line.points.len() < 2 {
            continue;
        }
        let mut cur: Vec<Vec3> = Vec::new();
        for &(lat, lon) in &line.points {
            let p = latlon_to_unit(lat, lon);
            if let Some(&prev) = cur.last() {
                if prev.distance_squared(p) > 0.05 {
                    if cur.len() >= 2 {
                        raw_chains.push((line.rank, std::mem::take(&mut cur)));
                    } else {
                        cur.clear();
                    }
                } else if prev.distance_squared(p) < 1e-11 {
                    continue;
                }
            }
            cur.push(p);
        }
        if cur.len() >= 2 {
            raw_chains.push((line.rank, cur));
        }
    }

    // 2. Stitch clean degree-2 same-rank seams and sort rank ascending (trunks draw last).
    let mut chains = stitch_river_chains(raw_chains);
    chains.sort_by_key(|(rank, _)| *rank);

    // 3. Build a 2-degree spatial bucket of all river vertices to detect tributary confluences.
    let mut buckets: std::collections::HashMap<(i16, i16), Vec<(usize, Vec3)>> =
        std::collections::HashMap::with_capacity(4096);
    let cell_of = |d: Vec3| -> (i16, i16) {
        let (lat, lon) = unit_to_latlon(d);
        ((lat.to_degrees() * 0.5).floor() as i16, (lon.to_degrees() * 0.5).floor() as i16)
    };
    for (ci, (_, pts)) in chains.iter().enumerate() {
        for &p in pts {
            buckets.entry(cell_of(p)).or_default().push((ci, p));
        }
    }
    let touches_other_river = |ci: usize, p: Vec3| -> bool {
        let (cx, cy) = cell_of(p);
        let tol_sq = 0.0022_f32.powi(2); // ~14 km confluence proximity
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = buckets.get(&(cx + dx, cy + dy)) {
                    for &(oj, op) in list {
                        if oj != ci && p.distance_squared(op) < tol_sq {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };

    // 4. Smooth every chain with centripetal Catmull-Rom and emit mitered indexed ribbons + round caps.
    let mut verts: Vec<RiverVertex> = Vec::with_capacity(180_000);
    let mut indices: Vec<u32> = Vec::with_capacity(540_000);
    let lift = 0.0015_f32;
    // `(rank, near shore, chunk)` of every chunk, per level of detail.
    let mut runs: [Vec<(u8, bool, Chunk)>; RIVER_LOD_TOL.len()] = Default::default();

    for (ci, (rank, pts)) in chains.iter().enumerate() {
        let start_kind = if near_world_water(world, pts[0]) {
            RiverEndKind::Mouth
        } else if touches_other_river(ci, pts[0]) {
            RiverEndKind::Confluence
        } else {
            RiverEndKind::Headwater
        };
        let last_pt = *pts.last().unwrap();
        let end_kind = if near_world_water(world, last_pt) {
            RiverEndKind::Mouth
        } else if touches_other_river(ci, last_pt) {
            RiverEndKind::Confluence
        } else {
            RiverEndKind::Headwater
        };

        let dense = smooth_catmull_rom_sphere(pts);
        if dense.len() < 2 {
            continue;
        }
        let n = dense.len();
        let mut along = Vec::with_capacity(n);
        let mut s = 0.0f32;
        along.push(0.0);
        for w in dense.windows(2) {
            s += w[0].dot(w[1]).clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
            along.push(s);
        }
        let total = s.max(1e-3);
        let (base_width, rank_norm) = river_rank_style(*rank);

        let end_taper = |dist_from_end: f32, kind: RiverEndKind| -> f32 {
            match kind {
                RiverEndKind::Headwater => {
                    let span = (total * 0.35).min(95.0).max(1.0);
                    0.44 + 0.56 * smoothstep(0.0, span, dist_from_end)
                }
                RiverEndKind::Mouth => {
                    let span = (total * 0.25).min(55.0).max(1.0);
                    1.0 + 0.16 * (1.0 - smoothstep(0.0, span, dist_from_end))
                }
                RiverEndKind::Confluence => 1.0,
            }
        };

        let widths: Vec<f32> = along
            .iter()
            .map(|&a| base_width * end_taper(a, start_kind) * end_taper(total - a, end_kind))
            .collect();
        let positions: Vec<Vec3> = dense.iter().map(|&d| d * (grid.mesh_radius(d) + lift)).collect();
        let mut us: Vec<f32> = Vec::with_capacity(n);
        for &d in &dense {
            let (lat, lon) = unit_to_latlon(d);
            let u = latlon_to_uv(lat, lon).0;
            us.push(us.last().map_or(u, |&prev| u + (prev - u).round()));
        }
        let inland: Vec<bool> = dense.iter().map(|&d| visual.is_some_and(|a| a.is_inland(d, RIVER_INLAND_TEXELS))).collect();
        let mut miters = Vec::with_capacity(n);
        let mut end_tan_start = Vec3::ZERO;
        let mut end_tan_finish = Vec3::ZERO;

        for i in 0..n {
            let d = dense[i];
            let t_in = if i > 0 {
                let raw = d - dense[i - 1];
                (raw - d * raw.dot(d)).normalize_or_zero()
            } else {
                Vec3::ZERO
            };
            let t_out = if i + 1 < n {
                let raw = dense[i + 1] - d;
                (raw - d * raw.dot(d)).normalize_or_zero()
            } else {
                Vec3::ZERO
            };
            let n_in = if t_in != Vec3::ZERO { t_in.cross(d).normalize_or_zero() } else { Vec3::ZERO };
            let n_out = if t_out != Vec3::ZERO { t_out.cross(d).normalize_or_zero() } else { Vec3::ZERO };

            let miter = match (n_in != Vec3::ZERO, n_out != Vec3::ZERO) {
                (true, true) => {
                    let m = (n_in + n_out).normalize_or_zero();
                    if m == Vec3::ZERO {
                        n_out
                    } else {
                        let denom = m.dot(n_out).max(0.55);
                        m * (1.0 / denom).min(1.45)
                    }
                }
                (false, true) => n_out,
                (true, false) => n_in,
                (false, false) => Vec3::ZERO,
            };

            if i == 0 {
                end_tan_start = t_out;
            }
            if i == n - 1 {
                end_tan_finish = t_in;
            }
            miters.push(miter);
        }

        for (lod, &tol) in RIVER_LOD_TOL.iter().enumerate() {
            // Judge the outline at the width it has when this level comes into use.
            let hw = river_half_width(tol / (RIVER_LOD_PX * 4.0e-4));
            let banks: Vec<[Vec3; 2]> = (0..n)
                .map(|i| {
                    let side = miters[i] * (widths[i] * hw);
                    [positions[i] - side, positions[i] + side]
                })
                .collect();
            let rows = simplify_ribbon(&banks, tol);
            let place = |k: usize| us[rows[k]];
            let (first_place, last_place) = (place(0), place(rows.len() - 1));

            let base_idx = verts.len() as u32;
            // Start semicircular cap row (cap = -1).
            let (p0, m0, w0) = (positions[0], miters[0], widths[0]);
            verts.push(RiverVertex {
                pos: p0.to_array(),
                side: ((-m0 - end_tan_start) * w0).to_array(),
                attr: [-1.0, -1.0, rank_norm, first_place],
            });
            verts.push(RiverVertex {
                pos: p0.to_array(),
                side: ((m0 - end_tan_start) * w0).to_array(),
                attr: [1.0, -1.0, rank_norm, first_place],
            });

            // Ribbon body rows (cap = 0).
            for (k, &i) in rows.iter().enumerate() {
                let p = positions[i].to_array();
                let svec = miters[i] * widths[i];
                let at = place(k);
                verts.push(RiverVertex {
                    pos: p,
                    side: (-svec).to_array(),
                    attr: [-1.0, 0.0, rank_norm, at],
                });
                verts.push(RiverVertex {
                    pos: p,
                    side: svec.to_array(),
                    attr: [1.0, 0.0, rank_norm, at],
                });
            }

            // End semicircular cap row (cap = +1).
            let (pn, mn, wn) = (positions[n - 1], miters[n - 1], widths[n - 1]);
            verts.push(RiverVertex {
                pos: pn.to_array(),
                side: ((-mn + end_tan_finish) * wn).to_array(),
                attr: [-1.0, 1.0, rank_norm, last_place],
            });
            verts.push(RiverVertex {
                pos: pn.to_array(),
                side: ((mn + end_tan_finish) * wn).to_array(),
                attr: [1.0, 1.0, rank_norm, last_place],
            });

            // Start cap + body rows + end cap -> one quad between each pair.
            let quads = rows.len() + 1;
            let near_shore = |q: usize| {
                let (a, b) = (rows[q.saturating_sub(1)], rows[q.min(rows.len() - 1)]);
                !inland[a..=b].iter().all(|&x| x)
            };
            let mut first = 0;
            while first < quads {
                let shore = near_shore(first);
                let start = indices.len();
                let limit = (first + RIVER_CHUNK_QUADS).min(quads);
                while first < limit && near_shore(first) == shore {
                    let a0 = base_idx + (first * 2) as u32;
                    let (a1, b0, b1) = (a0 + 1, a0 + 2, a0 + 3);
                    indices.extend_from_slice(&[a0, a1, b0, b0, a1, b1]);
                    first += 1;
                }
                let bounds = indices[start..].iter().map(|&i| Vec3::from_array(verts[i as usize].pos));
                runs[lod].push((*rank, shore, Chunk::new(start, indices.len() - start, bounds)));
            }
        }
    }

    // 5. Within each rank and program, order the chunks so every part of the globe is contiguous.
    let mut sorted: Vec<u32> = Vec::with_capacity(indices.len());
    let lods = runs.map(|mut list| {
        list.sort_by_cached_key(|(rank, shore, c)| (*rank, *shore, c.locality_key()));
        list.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1))
            .map(|run| RiverRun {
                shore: run[0].1,
                chunks: run
                    .iter()
                    .map(|(_, _, c)| {
                        let start = sorted.len() as i32;
                        sorted.extend_from_slice(&indices[c.start as usize..(c.start + c.count) as usize]);
                        Chunk { start, ..*c }
                    })
                    .collect(),
            })
            .collect()
    });
    RiverMesh { verts, indices: sorted, lods }
}

/// Sublinear altitude curve: refined from orbit, crisp regionally, gently wider close-up.
fn river_half_width(alt: f32) -> f32 {
    0.00180 * alt.powf(0.75)
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

const GLOBE_VERT_SHADER: &str = r#"#version 330 core
// (u, v, displaced radius): radii are precomputed on the CPU (RadiusGrid) so
// markers and overlays sit exactly on the triangles.
layout(location = 0) in vec3 a_uvr;

uniform mat4 u_vp;

out vec2 v_uv;
out vec3 v_unit_pos;
out vec3 v_world_pos;

const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;

void main() {
    vec2 a_uv = a_uvr.xy;
    float lat = 0.5 * PI - a_uv.y * PI;
    float lon = a_uv.x * TAU - PI;
    vec3 unit_pos = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    vec3 world = unit_pos * a_uvr.z;
    v_uv = a_uv;
    v_unit_pos = unit_pos;
    v_world_pos = world;
    gl_Position = u_vp * vec4(world, 1.0);
}
"#;

/// Copy the finished globe into the window pixel for pixel, averaging its samples.
const COMPOSITE_FRAG_SHADER: &str = r#"#version 330 core
uniform ivec2 u_origin;
uniform int u_samples;
uniform vec2 u_outline;        // radii of the ring that contains the globe's outline
out vec4 f_color;

#ifdef MULTISAMPLED
uniform sampler2DMS u_globe;
#else
uniform sampler2D u_globe;
#endif

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) - u_origin;
#ifdef MULTISAMPLED
    at = min(at, textureSize(u_globe) - 1);
    vec4 sum = vec4(0.0);
    for (int i = 0; i < u_samples; ++i) sum += texelFetch(u_globe, at, i);
    f_color = sum / float(u_samples);
#else
    ivec2 last = textureSize(u_globe, 0) - 1;
    f_color = texelFetch(u_globe, min(at, last), 0);
    float r = distance(gl_FragCoord.xy - vec2(u_origin), 0.5 * vec2(last + 1));
    if (r < u_outline.x || r > u_outline.y) return;
    float a = f_color.a;
    vec4 beside = vec4(texelFetch(u_globe, clamp(at + ivec2(-1, 0), ivec2(0), last), 0).a,
                       texelFetch(u_globe, clamp(at + ivec2(1, 0), ivec2(0), last), 0).a,
                       texelFetch(u_globe, clamp(at + ivec2(0, -1), ivec2(0), last), 0).a,
                       texelFetch(u_globe, clamp(at + ivec2(0, 1), ivec2(0), last), 0).a);
    if (all(lessThan(abs(beside - a), vec4(0.5)))) return;

    // The globe's outline, the one hard edge in the image. Fit a straight edge to
    // the 5x5 neighbourhood and use the share of this pixel that lies inside it.
    vec4 sum = vec4(0.0);
    vec2 toward = vec2(0.0);
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            vec4 c = texelFetch(u_globe, clamp(at + ivec2(x, y), ivec2(0), last), 0);
            sum += c;
            toward += c.a * vec2(x, y);
        }
    }
    vec2 n = abs(toward) / max(length(toward), 1e-4);
    float inside = (sum.a / 25.0 - 0.5) * 5.0 * max(n.x, n.y);
    vec4 edge = sum / max(sum.a, 1e-4);
    f_color = (a > 0.5 ? f_color / a : edge) * clamp(0.5 + inside, 0.0, 1.0);
#endif
}
"#;

/// One quad per activity tile near the camera, idle ones included so that nothing
/// has to be cleared; the rest collapse outside the clip volume and are never sampled.
const WASH_VERT_SHADER: &str = r#"#version 330 core
uniform usampler2D u_act;
uniform vec4 u_cap;            // centre of the visible cap, cosine of its radius
flat out uint v_act;

const float PI = 3.14159265358979;

void main() {
    ivec2 tiles = textureSize(u_act, 0);
    ivec2 t = ivec2(gl_InstanceID % tiles.x, gl_InstanceID / tiles.x);
    v_act = texelFetch(u_act, t, 0).r & 3u;
    vec2 mid = (vec2(t) + 0.5) / vec2(tiles);
    float lon = (mid.x * 2.0 - 1.0) * PI;
    float lat = (0.5 - mid.y) * PI;
    vec3 dir = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    vec2 corner = vec2(t + ivec2(gl_VertexID & 1, gl_VertexID >> 1));
    gl_Position = dot(dir, u_cap.xyz) < u_cap.w
        ? vec4(2.0, 2.0, 2.0, 1.0)
        : vec4(corner / vec2(tiles) * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// Merge each `2x2` quad of sparse top-4 cells into a [`WashTarget`] texel.
const WASH_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_land_ids;
uniform sampler2D u_land_vals;
uniform usampler2D u_sea_ids;
uniform sampler2D u_sea_vals;
uniform vec3 u_polity_colors[64];
flat in uint v_act;

layout(location = 0) out vec4 o_land_wash;
layout(location = 1) out vec4 o_land_top1;
layout(location = 2) out vec4 o_land_top2;
layout(location = 3) out vec4 o_sea_wash;
layout(location = 4) out vec4 o_sea_top1;
layout(location = 5) out vec4 o_sea_top2;

const float FIELD_MAX = 1.5;
const uint EMPTY_ID = 255u;

vec3 color_of(uint id) { return u_polity_colors[min(id, 63u)]; }

void blend_quad(usampler2D ids, sampler2D vals, out vec4 o_wash, out vec4 o_top1, out vec4 o_top2) {
    o_wash = vec4(0.0);
    o_top1 = vec4(0.0);
    o_top2 = vec4(0.0);

    ivec2 size = textureSize(vals, 0);
    ivec2 c = ivec2(gl_FragCoord.xy);
    int x1 = c.x + 1 == size.x ? 0 : c.x + 1;
    int y1 = min(c.y + 1, size.y - 1);
    vec4 v0 = texelFetch(vals, c, 0);
    vec4 v1 = texelFetch(vals, ivec2(x1, c.y), 0);
    vec4 v2 = texelFetch(vals, ivec2(c.x, y1), 0);
    vec4 v3 = texelFetch(vals, ivec2(x1, y1), 0);
    if (max(max(v0.x, v1.x), max(v2.x, v3.x)) <= 0.0) return;
    uvec4 i0 = texelFetch(ids, c, 0);
    uvec4 i1 = texelFetch(ids, ivec2(x1, c.y), 0);
    uvec4 i2 = texelFetch(ids, ivec2(c.x, y1), 0);
    uvec4 i3 = texelFetch(ids, ivec2(x1, y1), 0);

    float total = v0.x + v0.y + v0.z + v0.w;
    if (total > 0.0) {
        vec3 col = color_of(i0.x) * v0.x + color_of(i0.y) * v0.y + color_of(i0.z) * v0.z + color_of(i0.w) * v0.w;
        o_wash = vec4(col, total) * FIELD_MAX;
    }

    // The two polities with the most influence over the quad, from each corner's top two.
    uvec4 lead = uvec4(i0.x, i1.x, i2.x, i3.x);
    uvec4 next = uvec4(i0.y, i1.y, i2.y, i3.y);
    float s1 = 0.0;
    float s2 = 0.0;
    uint id1 = EMPTY_ID;
    uint id2 = EMPTY_ID;
    for (int k = 0; k < 8; ++k) {
        uint id = k < 4 ? lead.x : next.x;
        if (k < 4) lead = lead.yzwx; else next = next.yzwx;
        if (id >= EMPTY_ID || id == id1 || id == id2) continue;
        uvec4 want = uvec4(id);
        vec4 corners = vec4(dot(vec4(equal(i0, want)), v0), dot(vec4(equal(i1, want)), v1),
                            dot(vec4(equal(i2, want)), v2), dot(vec4(equal(i3, want)), v3));
        float s = dot(corners, vec4(1.0));
        if (s > s1) {
            o_top2 = o_top1; s2 = s1; id2 = id1;
            o_top1 = corners; s1 = s; id1 = id;
        } else if (s > s2) {
            o_top2 = corners; s2 = s; id2 = id;
        }
    }
}

void main() {
    o_land_wash = vec4(0.0);
    o_land_top1 = vec4(0.0);
    o_land_top2 = vec4(0.0);
    o_sea_wash = vec4(0.0);
    o_sea_top1 = vec4(0.0);
    o_sea_top2 = vec4(0.0);
    if ((v_act & 1u) != 0u) blend_quad(u_land_ids, u_land_vals, o_land_wash, o_land_top1, o_land_top2);
    if ((v_act & 2u) != 0u) blend_quad(u_sea_ids, u_sea_vals, o_sea_wash, o_sea_top1, o_sea_top2);
}
"#;

const GLOBE_FRAG_SHADER: &str = r#"#version 330 core
in vec2 v_uv;
in vec3 v_unit_pos;
in vec3 v_world_pos;

// Elevation (R = m / 6000): the 4K atlas, or the 0.25 deg sim terrain.
uniform sampler2D u_elev;
uniform sampler2D u_meta;
uniform sampler2D u_albedo;
uniform usampler2D u_land_ids;
uniform sampler2D u_land_vals;
// Pre-blended influence (see `WashTarget`) and the land / water class of each quad.
uniform sampler2D u_land_wash;
uniform sampler2D u_land_top1;
uniform sampler2D u_land_top2;
uniform sampler2D u_sea_wash;
uniform sampler2D u_sea_top1;
uniform sampler2D u_sea_top2;
uniform sampler2D u_quad_land;
uniform sampler2D u_vision;
// Static sim terrain (0.25 deg): R elev/6000, G arability (0..1), B land_cond, A ruggedness.
uniform sampler2D u_terrain;

uniform vec3 u_eye;
uniform vec3 u_sun;
uniform float u_land_alpha;
uniform float u_sea_overlay_alpha;
uniform float u_time;
uniform int u_suez_open;
uniform int u_panama_open;
uniform float u_fog_enabled;
uniform float u_arability_heatmap;
uniform int u_heatmap_player;
// 1 when u_albedo / u_elev are the 4K atlas (albedo A = anti-aliased land mask).
uniform float u_has_4k_mask;
uniform float u_relief_exag;

out vec4 f_color;

const float PI = 3.14159265358979;
const float WASH_MAX = 1.5;

float height_m(vec2 uv, float lod) {
    return max(textureLod(u_elev, uv, lod).r * 6000.0, 0.0);
}

// Bilinear influence at `uv`: total, blended colour, and the two strongest
// polities. With the 4K visual atlas, cells across the coast are masked out and
// the rest renormalized, so washes hug the shoreline.
void sample_wash(
    vec2 uv,
    bool want_land,
    bool mask_coast,
    sampler2D wash_tex,
    sampler2D top1_tex,
    sampler2D top2_tex,
    out float sum_v,
    out vec3 col,
    out float m1,
    out float m2
) {
    const ivec2 size = ivec2(1440, 720);
    vec2 f = uv * vec2(size) - 0.5;
    vec2 fl = floor(f);
    vec2 t = f - fl;
    ivec2 q = ivec2(fl);
    if (q.y < 0) { q.y = 0; t.y = 0.0; }
    q.y = min(q.y, size.y - 1);
    q.x = (q.x + size.x) % size.x;

    vec4 w = vec4((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
    vec4 s;
    vec4 cm = vec4(1.0);
    if (mask_coast) {
        vec4 land = texelFetch(u_quad_land, q, 0);
        cm = want_land ? land : 1.0 - land;
    }
    if (dot(cm, vec4(1.0)) > 3.5) {
        s = textureLod(wash_tex, uv, 0.0);
    } else {
        float w_mask = dot(w, cm);
        w = mix(w, w * cm / max(w_mask, 1e-4), smoothstep(0.0, 0.2, w_mask));
        int x1 = q.x + 1 == size.x ? 0 : q.x + 1;
        int y1 = min(q.y + 1, size.y - 1);
        s = w.x * texelFetch(wash_tex, q, 0)
          + w.y * texelFetch(wash_tex, ivec2(x1, q.y), 0)
          + w.z * texelFetch(wash_tex, ivec2(q.x, y1), 0)
          + w.w * texelFetch(wash_tex, ivec2(x1, y1), 0);
    }
    sum_v = s.a;
    col = vec3(0.0);
    m1 = 0.0;
    m2 = 0.0;
    if (sum_v <= 1e-3) return;
    col = s.rgb / s.a;
    float a = dot(texelFetch(top1_tex, q, 0), w) * WASH_MAX;
    float b = dot(texelFetch(top2_tex, q, 0), w) * WASH_MAX;
    m1 = max(a, b);
    m2 = min(a, b);
}

// Bilinearly sample one polity's land influence for the arability founding-zone highlight.
float sample_polity_land(vec2 uv, uint pid) {
    ivec2 size = textureSize(u_land_ids, 0);
    vec2 f = uv * vec2(size) - 0.5;
    vec2 fl = floor(f);
    vec2 t = f - fl;
    ivec2 i0 = ivec2(fl);
    float acc = 0.0;
    for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 c = ivec2(((i0.x + o.x) % size.x + size.x) % size.x, clamp(i0.y + o.y, 0, size.y - 1));
        float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y);
        uvec4 is_ = texelFetch(u_land_ids, c, 0);
        vec4 vs = texelFetch(u_land_vals, c, 0) * 1.5;
        for (int s = 0; s < 4; ++s) {
            if (is_[s] == pid) {
                acc += w * max(vs[s], 0.0);
                break;
            }
        }
    }
    return acc;
}

vec3 arability_ramp(float a) {
    float x = clamp(a, 0.0, 1.0);
    vec3 c0 = vec3(0.32, 0.22, 0.18); // barren rock / desert
    vec3 c1 = vec3(0.76, 0.42, 0.18); // marginal / steppe
    vec3 c2 = vec3(0.92, 0.78, 0.24); // fair farmland
    vec3 c3 = vec3(0.34, 0.78, 0.28); // fertile plain
    vec3 c4 = vec3(0.14, 0.94, 0.54); // prime alluvial basin
    if (x < 0.22) {
        return mix(c0, c1, x / 0.22);
    } else if (x < 0.48) {
        return mix(c1, c2, (x - 0.22) / 0.26);
    } else if (x < 0.74) {
        return mix(c2, c3, (x - 0.48) / 0.26);
    } else {
        return mix(c3, c4, (x - 0.74) / 0.26);
    }
}

void main() {
    vec3 up = normalize(v_unit_pos);
    vec3 V = normalize(u_eye - v_world_pos);
    vec3 L = normalize(u_sun);

    // ---- Surface classification (NEAREST meta: no class bleed) ----
    vec4 meta = texture(u_meta, v_uv);
    int wc = int(meta.r * 255.0 + 0.5);
    bool canal_open = (wc == 5 && u_suez_open != 0) || (wc == 6 && u_panama_open != 0);
    bool water = (wc >= 1 && wc <= 4) || canal_open;

    // On-screen texel footprint (texels per pixel; < 1 when magnified).
    vec2 tex_size = vec2(textureSize(u_elev, 0));
    float foot = max(length(dFdx(v_uv * tex_size)), length(dFdy(v_uv * tex_size)));

    // ---- 4K coast mask: fluids hug every island, peninsula and fjord ----
    vec4 alb_mask = texture(u_albedo, v_uv);
    bool hi_res = u_has_4k_mask > 0.5;
    vec3 albedo = alb_mask.rgb;
    float cov = alb_mask.a;
    float cov_aa = max(fwidth(cov), 1e-4);   // outside branches: derivatives
    float cov_s = cov;
    // Magnified close-ups: treat the bilinear coverage like a distance field
    // and resolve its 0.5 iso-line to one pixel (resolution-independent
    // coastline), re-compositing colour from just inland / just offshore.
    float sharpen = hi_res ? 1.0 - smoothstep(0.3, 0.9, foot) : 0.0;
    if (sharpen > 0.0 && cov > 0.003 && cov < 0.997) {
        float hard = clamp((cov - 0.5) / (1.4 * cov_aa) + 0.5, 0.0, 1.0);
        cov_s = mix(cov, hard, sharpen);
        vec2 tx = 1.0 / tex_size;
        vec2 g = vec2(textureLod(u_albedo, v_uv + vec2(tx.x, 0.0), 0.0).a - textureLod(u_albedo, v_uv - vec2(tx.x, 0.0), 0.0).a,
                      textureLod(u_albedo, v_uv + vec2(0.0, tx.y), 0.0).a - textureLod(u_albedo, v_uv - vec2(0.0, tx.y), 0.0).a);
        vec2 dir = length(g) > 1e-4 ? normalize(g) : vec2(0.0);   // toward land
        // Un-premultiply only the *other* side's colour (sampled just across
        // the coast) so the local water / land colour is kept and the fix
        // fades to nothing at the edge of the coverage support.
        if (cov_s < cov) {
            vec3 land_col = textureLod(u_albedo, v_uv + dir * 1.5 * tx, 0.0).rgb;
            vec3 sea_here = clamp((albedo - land_col * cov) / max(1.0 - cov, 1e-3), 0.0, 1.0);
            albedo = mix(sea_here, land_col, cov_s);
        } else if (cov_s > cov) {
            vec3 sea_col = textureLod(u_albedo, v_uv - dir * 1.5 * tx, 0.0).rgb;
            vec3 land_here = clamp((albedo - sea_col * (1.0 - cov)) / max(cov, 1e-3), 0.0, 1.0);
            albedo = mix(sea_col, land_here, cov_s);
        }
    }
    float hi_land = hi_res ? smoothstep(0.22, 0.68, cov_s) : 1.0;
    float hi_sea = hi_res ? 1.0 - smoothstep(0.32, 0.78, cov_s) : 1.0;
    // Water weight for shading (normal, glint, mist tint).
    float water_f = hi_res ? hi_sea : (water ? 1.0 : 0.0);

    // ---- Sobel heightfield normal in the local tangent frame ----
    // Step = on-screen texel footprint (>= 1 texel), so the mipmapped 4K
    // relief keeps the same contrast zoomed out and turns razor-sharp up close.
    vec3 east = normalize(vec3(up.z, 0.0, -up.x));
    vec3 north = cross(up, east);
    vec3 N = up;
    if (water_f < 1.0) {
        float step_tx = clamp(foot, 1.0, 8.0);
        vec2 ts = step_tx / tex_size;
        float lod = log2(max(foot, 1.0));
        float h00 = height_m(v_uv + ts * vec2(-1.0, -1.0), lod);
        float h10 = height_m(v_uv + ts * vec2( 0.0, -1.0), lod);
        float h20 = height_m(v_uv + ts * vec2( 1.0, -1.0), lod);
        float h01 = height_m(v_uv + ts * vec2(-1.0,  0.0), lod);
        float h21 = height_m(v_uv + ts * vec2( 1.0,  0.0), lod);
        float h02 = height_m(v_uv + ts * vec2(-1.0,  1.0), lod);
        float h12 = height_m(v_uv + ts * vec2( 0.0,  1.0), lod);
        float h22 = height_m(v_uv + ts * vec2( 1.0,  1.0), lod);
        float dh_du = ((h20 + 2.0 * h21 + h22) - (h00 + 2.0 * h01 + h02)) / 8.0;   // per texel east
        float dh_dv = ((h02 + 2.0 * h12 + h22) - (h00 + 2.0 * h10 + h20)) / 8.0;   // per texel south

        float texel_m = step_tx * 6371000.0 * PI / tex_size.y;
        float slope_e = u_relief_exag * dh_du / (texel_m * max(length(up.xz), 0.15));
        float slope_n = -u_relief_exag * dh_dv / texel_m;
        N = normalize(mix(up - slope_e * east - slope_n * north, up, water_f));
    }

    // ---- Physical base: albedo, sun + cartographic NW hillshade ----
    float ndl = max(dot(N, L), 0.0);
    vec3 nw = normalize(up * 1.1 + north * 0.7 - east * 0.7);
    float carto = max(dot(N, nw), 0.0) / max(dot(up, nw), 1e-3);
    float light = 0.26 + 0.50 * ndl + 0.20 * clamp(carto, 0.0, 1.6);
    vec3 col = albedo * light;
    if (water_f > 0.0) {
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(up, H), 0.0), 90.0);
        col += vec3(0.85, 0.92, 1.0) * spec * 0.35 * water_f;
    }

    // ---- Military fog of war: live vision (1) vs. rumor (0) ----
    float vis = u_fog_enabled > 0.5 ? textureLod(u_vision, v_uv, 0.0).r : 1.0;
    float fog = 1.0 - smoothstep(0.08, 0.92, vis);
    float land_alpha = u_land_alpha * mix(1.0, 0.42, fog);
    float sea_alpha = u_sea_overlay_alpha * mix(1.0, 0.28, fog);

    // ---- Live land influence: soft luminous fluid wash ----
    float land_mask = hi_res ? hi_land : (water ? 0.45 : 1.0);
    float hm_active = u_arability_heatmap * (hi_res ? hi_land : (water ? 0.0 : 1.0));
    float eff_land_alpha = land_alpha * mix(1.0, 0.28, hm_active);
    if (eff_land_alpha > 0.0 && land_mask > 0.0) {
        float sumL, m1, m2;
        vec3 pcol;
        sample_wash(v_uv, true, hi_res, u_land_wash, u_land_top1, u_land_top2, sumL, pcol, m1, m2);
        if (sumL > 1e-3) {
            float wash = smoothstep(0.02, 0.75, sumL) * eff_land_alpha * land_mask;
            vec3 lit_pol = pcol * (0.50 + 0.55 * light);
            // Iso-contour ripples on the outer slopes reveal the pressure gradient.
            float slope_band = smoothstep(0.04, 0.22, m1) * (1.0 - smoothstep(0.55, 1.05, m1));
            float ripple = 0.5 + 0.5 * sin(m1 * 18.0);
            lit_pol *= 1.0 + 0.16 * (ripple - 0.5) * slope_band;
            col = mix(col, mix(col, lit_pol, 0.82), wash);
            // Core glow.
            col += pcol * 0.16 * smoothstep(0.75, 1.3, m1) * eff_land_alpha * (hi_res ? hi_land : 1.0);
            // Contested marchland shimmer.
            float ratio = m2 / max(m1, 1e-4);
            float contested = smoothstep(0.15, 0.30, m2) * smoothstep(0.45, 0.90, ratio);
            if (contested > 0.0) {
                float shimmer = 0.5 + 0.5 * sin(u_time * 2.6 + dot(up, vec3(173.0, 211.0, 197.0)));
                col = mix(col, vec3(1.0, 0.80, 0.40) * (0.65 + 0.5 * light),
                          contested * (0.22 + 0.18 * shimmer) * eff_land_alpha * (hi_res ? hi_land : 1.0));
            }
        }
    }

    // ---- Soil arability heatmap overlay (Found City mode) ----
    if (hm_active > 0.001) {
        float arab = textureLod(u_terrain, v_uv, 0.0).g;
        vec3 heat = arability_ramp(arab) * (0.48 + 0.62 * light);
        float in_zone = 1.0;
        float rim_line = 0.0;
        if (u_heatmap_player >= 0) {
            float pinf = sample_polity_land(v_uv, uint(u_heatmap_player));
            in_zone = smoothstep(0.145, 0.175, pinf);
            // Crisp luminous contour line at the 16% minimum founding influence threshold.
            rim_line = smoothstep(0.135, 0.16, pinf) * (1.0 - smoothstep(0.16, 0.185, pinf));
        }
        float blend = hm_active * mix(0.32, 0.78, in_zone);
        vec3 dimmed_heat = mix(vec3(dot(heat, vec3(0.299, 0.587, 0.114))), heat, mix(0.48, 1.0, in_zone));
        col = mix(col, dimmed_heat, blend);
        // Subtle fertility iso-bands inside buildable territory make peak basins pop immediately.
        float band = smoothstep(0.68, 0.92, arab) * in_zone * hm_active;
        col += vec3(0.12, 0.24, 0.14) * band * 0.45;
        if (rim_line > 0.001) {
            col = mix(col, vec3(0.88, 1.0, 0.72), rim_line * hm_active * 0.85);
        }
    }

    // ---- Maritime control sheen ----
    bool sea_px = hi_res ? hi_sea > 0.001 : water;
    if (sea_px && sea_alpha > 0.0) {
        float sumS, s1, s2;
        vec3 scol;
        sample_wash(v_uv, false, hi_res, u_sea_wash, u_sea_top1, u_sea_top2, sumS, scol, s1, s2);
        if (sumS > 1e-3) {
            float a = smoothstep(0.02, 0.6, sumS) * sea_alpha * hi_sea;
            float flow = 0.5 + 0.5 * sin(u_time * 1.3 + (v_uv.x * 900.0 + v_uv.y * 450.0) + s1 * 4.0);
            float swell = 0.5 + 0.5 * sin(u_time * 0.7 - dot(up, vec3(61.0, 47.0, 53.0)));
            vec3 sheen = scol * (0.75 + 0.25 * flow) + vec3(0.10, 0.14, 0.18) * swell * 0.4;
            col = mix(col, sheen, a * 0.55);
            col += scol * a * 0.12 * flow;
        }
    }

    // ---- Fog mist: desaturated, cooled atlas outside live vision ----
    if (fog > 0.001) {
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(col, vec3(luma), 0.55 * fog);
        // Slow drifting parchment-mist over land, cool haze over the sea.
        float drift = 0.5 + 0.5 * sin(u_time * 0.21 + dot(up, vec3(23.0, 31.0, 17.0)))
                          * sin(u_time * 0.13 - dot(up, vec3(11.0, 7.0, 29.0)));
        vec3 fog_tint = mix(vec3(0.62, 0.60, 0.55), vec3(0.34, 0.40, 0.48), water_f);
        fog_tint *= 0.62 + 0.38 * light;
        col = mix(col, fog_tint, fog * (0.32 + 0.08 * drift));
        // Soft luminous rim where live sight meets the mist.
        float edge = smoothstep(0.18, 0.45, vis) * (1.0 - smoothstep(0.45, 0.80, vis));
        col += vec3(0.95, 0.88, 0.70) * edge * 0.045;
    }

    // ---- Atmospheric Fresnel horizon glow ----
    float rim = pow(1.0 - max(dot(up, V), 0.0), 3.2);
    col += vec3(0.30, 0.56, 0.95) * rim * 0.45;

    f_color = vec4(col, 1.0);
}
"#;

const LINE_VERT_SHADER: &str = r#"#version 330 core
layout(location = 0) in vec3 a_pos0;
layout(location = 1) in vec4 a_color0;
layout(location = 2) in vec3 a_pos1;
layout(location = 3) in vec4 a_color1;
uniform mat4 u_vp;
uniform vec3 u_eye;
uniform vec2 u_viewport;       // pixels
uniform float u_alpha_mul;
out vec4 v_color;
noperspective out float v_off; // pixels from the centre line

void main() {
    bool far_end = gl_VertexID >= 2;
    vec3 pos = far_end ? a_pos1 : a_pos0;
    vec4 color = far_end ? a_color1 : a_color0;
    // Fade lines on the limb so they never shimmer against the horizon.
    float facing = dot(normalize(pos), normalize(u_eye - pos));
    v_color = vec4(color.rgb, color.a * u_alpha_mul * smoothstep(0.0, 0.25, facing));

    vec4 c0 = u_vp * vec4(a_pos0, 1.0);
    vec4 c1 = u_vp * vec4(a_pos1, 1.0);
    vec2 along = (c1.xy / c1.w - c0.xy / c0.w) * u_viewport;
    vec2 n = dot(along, along) > 0.0 ? normalize(vec2(-along.y, along.x)) : vec2(0.0);
    v_off = (gl_VertexID & 1) == 0 ? -1.0 : 1.0;
    gl_Position = far_end ? c1 : c0;
    gl_Position.xy += n * v_off * 2.0 / u_viewport * gl_Position.w;
}
"#;

const LINE_FRAG_SHADER: &str = r#"#version 330 core
in vec4 v_color;
noperspective in float v_off;
out vec4 f_color;
// How much of the pixel a one-pixel-wide line at this distance covers.
void main() { f_color = vec4(v_color.rgb, v_color.a * max(1.0 - abs(v_off), 0.0)); }
"#;

/// Light, fog and colour vary over hundreds of kilometres, so they are worked out
/// per vertex: the ribbons are mostly tiny triangles, and doing that work per
/// pixel used to cost more than the globe itself.
const RIVER_VERT_SHADER: &str = r#"#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_side;
layout(location = 2) in vec4 a_attr;   // edge (-1..+1), cap (-1..+1), rank_norm (0..1), unwrapped u

uniform mat4 u_vp;
uniform vec3 u_eye;
uniform vec3 u_sun;
uniform float u_half_width;
uniform float u_fog_enabled;
uniform float u_tributary_fade;
uniform int u_pass;          // 0 = dark riverbank casing, 1 = luminous water channel
uniform sampler2D u_vision;

out vec2 v_shape;       // edge, cap
#ifdef SHORE
out vec2 v_uv;
#endif
flat out float v_alpha;
flat out float v_core_r;
// Colour = base + bank-to-thalweg shading + sun glint.
flat out vec3 v_base;
flat out vec3 v_core;
flat out vec3 v_glint;

const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;

void main() {
    vec3 p = a_pos + a_side * u_half_width;
    vec3 up = normalize(p);
    float rank = a_attr.z;
    v_shape = a_attr.xy;
    v_core_r = mix(0.62, 0.72, rank);

    float u = atan(up.x, up.z) / TAU + 0.5;
    vec2 uv = vec2(u + round(a_attr.w - u), 0.5 - asin(clamp(up.y, -1.0, 1.0)) / PI);
#ifdef SHORE
    v_uv = uv;
#endif

    vec3 L = normalize(u_sun);
    vec3 V = normalize(u_eye - p);
    float light = 0.56 + 0.46 * max(dot(up, L), 0.0);
    float spec = pow(max(dot(up, normalize(L + V)), 0.0), 56.0);
    float fog = u_fog_enabled > 0.5 ? 1.0 - smoothstep(0.08, 0.92, textureLod(u_vision, uv, 0.0).r) : 0.0;

    // Minor tributaries soften gently at far orbital zoom; major rivers stay bold.
    float facing = dot(normalize(a_pos), normalize(u_eye - a_pos));
    v_alpha = smoothstep(0.0, 0.24, facing) * mix(u_tributary_fade, 1.0, smoothstep(0.15, 0.70, rank));

    if (u_pass == 0) {
        // Delicate engraved Prussian-navy riverbank casing: separates rivers cleanly
        // from bright washes (yellow, cyan, desert, snow) without looking heavy.
        v_base = mix(vec3(0.08, 0.21, 0.32), vec3(0.05, 0.16, 0.27), rank) * light;
        v_core = vec3(0.0);
        v_glint = vec3(0.0);
        v_alpha *= mix(0.58, 0.78, rank);
    } else {
        // Natural atlas water channel harmonized with the ocean/lake palette:
        // rich cerulean-teal banks shading to a clear sky-aqua thalweg + sun glint.
        vec3 bank_water = mix(vec3(0.16, 0.47, 0.68), vec3(0.15, 0.50, 0.74), rank);
        vec3 core_water = mix(vec3(0.38, 0.74, 0.90), vec3(0.48, 0.83, 0.96), rank);
        vec3 glint = vec3(0.85, 0.94, 1.0) * spec * 0.22;
        v_base = bank_water * light + glint * 0.45;
        v_core = (core_water - bank_water) * light;
        v_glint = glint * 0.55;
        v_alpha *= mix(0.84, 0.95, rank);
    }

    // Harmonize with military fog of war: cool and veil rivers outside live sight
    // while keeping them readable as physical geography.
    const vec3 LUMA = vec3(0.299, 0.587, 0.114);
    float veil = 0.52 * fog;
    v_base = mix(v_base, mix(vec3(dot(v_base, LUMA)), vec3(0.32, 0.42, 0.50) * light, 0.35), veil);
    v_core = mix(v_core, vec3(dot(v_core, LUMA)) * 0.65, veil);
    v_glint = mix(v_glint, vec3(dot(v_glint, LUMA)) * 0.65, veil);
    v_alpha *= mix(1.0, 0.80, fog);

    gl_Position = u_vp * vec4(p, 1.0);
}
"#;

const RIVER_FRAG_SHADER: &str = r#"#version 330 core
in vec2 v_shape;
flat in float v_alpha;
flat in float v_core_r;
flat in vec3 v_base;
flat in vec3 v_core;
flat in vec3 v_glint;
#ifdef SHORE
in vec2 v_uv;
uniform sampler2D u_meta;
uniform sampler2D u_albedo;
uniform float u_has_4k_mask;
uniform int u_suez_open;
uniform int u_panama_open;
#endif
uniform int u_pass;

out vec4 f_color;

void main() {
    float d = length(v_shape);
    float aa = max(fwidth(d), 0.055);
    float alpha = v_alpha * (u_pass == 0 ? 1.0 - smoothstep(0.95 - aa, 1.0 + aa, d)
                                         : 1.0 - smoothstep(v_core_r - aa, v_core_r + aa, d));
#ifdef SHORE
    // Mask cleanly at the 4K land/lake/ocean shoreline so river mouths dissolve
    // into seas and lakes (and lake centerlines never streak across open lakes).
    if (u_has_4k_mask > 0.5) {
        alpha *= smoothstep(0.08, 0.44, textureLod(u_albedo, v_uv, 0.0).a);
    } else {
        int wc = int(textureLod(u_meta, v_uv, 0.0).r * 255.0 + 0.5);
        bool open_canal = (wc == 5 && u_suez_open != 0) || (wc == 6 && u_panama_open != 0);
        alpha *= (wc == 0 || ((wc == 5 || wc == 6) && !open_canal)) ? 1.0 : 0.0;
    }
#endif
    float t = clamp(1.0 - d / v_core_r, 0.0, 1.0);
    f_color = vec4(v_base + v_core * smoothstep(0.0, 0.85, t) + v_glint * t, alpha);
}
"#;

const RIBBON_VERT_SHADER: &str = r#"#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_side;
layout(location = 2) in vec4 a_color;
layout(location = 3) in vec3 a_attr;   // along (1000 km), throughput, edge

uniform mat4 u_vp;
uniform vec3 u_eye;
uniform float u_half_width;

out vec4 v_color;
out float v_along;
out float v_thr;
out float v_edge;

void main() {
    vec3 p = a_pos + a_side * a_attr.z * u_half_width;
    float facing = dot(normalize(a_pos), normalize(u_eye - a_pos));
    v_color = vec4(a_color.rgb, a_color.a * smoothstep(0.0, 0.2, facing));
    v_along = a_attr.x;
    v_thr = a_attr.y;
    v_edge = a_attr.z;
    gl_Position = u_vp * vec4(p, 1.0);
}
"#;

const RIBBON_FRAG_SHADER: &str = r#"#version 330 core
in vec4 v_color;
in float v_along;
in float v_thr;
in float v_edge;

uniform float u_time;
uniform int u_mode;   // 0 shipping lane (pulse), 1 unit path (marching dashes), 2 roads & railways

out vec4 f_color;

void main() {
    float edge = 1.0 - smoothstep(0.55, 1.0, abs(v_edge));
    vec3 col = v_color.rgb;
    float a = v_color.a * edge;
    if (u_mode == 0) {
        // Pulses travel hub -> port; spacing ~400 km.
        float ph = fract(v_along * 2.5 - u_time * 0.6);
        float pulse = smoothstep(0.0, 0.12, ph) * (1.0 - smoothstep(0.18, 0.55, ph));
        float healthy = smoothstep(0.15, 0.6, v_thr);
        float flicker = 0.55 + 0.45 * sin(u_time * 9.0 + v_along * 30.0);
        vec3 warn = mix(vec3(1.0, 0.22, 0.12), vec3(1.0, 0.68, 0.18), v_thr / 0.6);
        col = mix(warn, col, healthy);
        float bright = mix(0.35 + 0.45 * flicker, 0.45 + 0.75 * pulse, healthy);
        col *= bright + 0.25;
        a *= mix(0.55, 0.65 + 0.35 * pulse, healthy);
    } else if (u_mode == 2) {
        // v_thr encodes both tier and corridor throughput:
        //   Road: [0.05..0.45] (< 0.5), Rail: [0.55..1.00] (>= 0.5).
        bool is_rail = v_thr >= 0.5;
        float health = is_rail
            ? clamp((v_thr - 0.55) / 0.45, 0.0, 1.0)
            : clamp((v_thr - 0.05) / 0.40, 0.0, 1.0);
        float ae = abs(v_edge);
        float aa = max(fwidth(ae), 0.045);
        float outer = 1.0 - smoothstep(0.92 - aa, 0.96 + aa, ae);
        if (is_rail) {
            // Hard dark ballast bed with crisp iron cross-ties and twin bright steel rails.
            float tie = step(0.48, fract(v_along * 34.0));
            vec3 bed = mix(vec3(0.08, 0.08, 0.09), vec3(0.24, 0.22, 0.20), tie * 0.75);
            float rail_dist = abs(ae - 0.36);
            float steel = 1.0 - smoothstep(0.11 - aa, 0.14 + aa, rail_dist);
            col = mix(bed, col, steel);
        } else {
            // Hard dark ink curb + crisp cut-stone highway deck + subtle paved crown.
            float deck = 1.0 - smoothstep(0.60 - aa, 0.65 + aa, ae);
            float crown = 1.0 - smoothstep(0.18 - aa, 0.24 + aa, ae);
            vec3 curb = vec3(0.11, 0.09, 0.07);
            vec3 stone = mix(col * 0.88, min(col * 1.12, vec3(1.0)), crown);
            col = mix(curb, stone, deck);
        }
        // Raided / war-choked corridors tint crisp warning crimson-amber.
        float choked = 1.0 - smoothstep(0.20, 0.65, health);
        col = mix(col, vec3(0.95, 0.26, 0.14), choked * 0.72);
        a = v_color.a * outer;
    } else {
        float dash = step(0.42, fract(v_along * 8.0 - u_time * 1.2));
        a *= 0.45 + 0.55 * dash;
        col *= 0.85 + 0.3 * dash;
    }
    f_color = vec4(col, a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn densify_keeps_endpoints_and_step() {
        let a = latlon_to_unit(0.0, 0.0);
        let b = latlon_to_unit(0.0, 10.0_f32.to_radians());
        let d = densify_slerp(&[a, b], 1.0_f32.to_radians());
        assert_eq!(d.len(), 11);
        assert!((d[0] - a).length() < 1e-5 && (d[10] - b).length() < 1e-5);
        for w in d.windows(2) {
            assert!(w[0].dot(w[1]).acos() <= 1.0_f32.to_radians() + 1e-4);
        }
    }

    #[test]
    fn ribbon_builds_two_triangles_per_segment() {
        let pts = vec![latlon_to_unit(0.0, 0.0), latlon_to_unit(0.0, 1.0_f32.to_radians())];
        let mut out = Vec::new();
        build_ribbon(&mut out, &pts, [1.0; 4], 0.8, 1.0, |_, _, _| 1.01);
        assert_eq!(out.len(), 4 * 6); // 1 deg -> 4 segments of 0.25 deg
        let last = out.last().unwrap();
        assert!((last.attr[0] * 1000.0 - 111.2).abs() < 1.0);
        assert!((Vec3::from_array(last.pos).length() - 1.01).abs() < 1e-5);
        assert!((Vec3::from_array(last.side).length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn ribbon_width_scale_widens_side_offsets() {
        let pts = vec![latlon_to_unit(0.0, 0.0), latlon_to_unit(0.0, 1.0_f32.to_radians())];
        let (mut thin, mut bold) = (Vec::new(), Vec::new());
        build_ribbon(&mut thin, &pts, [1.0; 4], 1.0, 0.55, |_, _, _| 1.0);
        build_ribbon(&mut bold, &pts, [1.0; 4], 1.0, 1.85, |_, _, _| 1.0);
        assert_eq!(thin.len(), bold.len());
        for (t, b) in thin.iter().zip(&bold) {
            assert_eq!(t.pos, b.pos, "centreline unchanged");
            let (lt, lb) = (Vec3::from_array(t.side).length(), Vec3::from_array(b.side).length());
            assert!((lt - 0.55).abs() < 1e-4 && (lb - 1.85).abs() < 1e-4, "{lt} {lb}");
        }
        assert!(RibbonPath::new(pts, [1.0; 4], 1.0, true).width_scale == 1.0);
    }

    #[test]
    fn relief_radius_bounds() {
        assert_eq!(relief_radius(-4000.0), 1.0);
        assert!((relief_radius(6500.0) - (1.0 + RELIEF_LIFT)).abs() < 1e-6);
        assert!((relief_radius(9000.0) - (1.0 + RELIEF_LIFT)).abs() < 1e-6);
    }

    #[test]
    fn river_catmull_rom_interpolates_vertices_smoothly() {
        let pts = vec![
            latlon_to_unit(48.0_f32.to_radians(), 7.5_f32.to_radians()),
            latlon_to_unit(49.0_f32.to_radians(), 8.4_f32.to_radians()),
            latlon_to_unit(50.0_f32.to_radians(), 7.8_f32.to_radians()),
            latlon_to_unit(51.0_f32.to_radians(), 6.9_f32.to_radians()),
        ];
        let dense = smooth_catmull_rom_sphere(&pts);
        assert!(dense.len() > pts.len() * 2, "expected spline subdivision, got {}", dense.len());
        assert!((dense[0] - pts[0]).length() < 1e-5);
        assert!((*dense.last().unwrap() - *pts.last().unwrap()).length() < 1e-5);
        // Every original vertex must lie on the spline (faithful to RiverIndex crossings).
        for p in &pts {
            let best = dense.iter().map(|q| q.distance(*p)).fold(f32::INFINITY, f32::min);
            assert!(best < 1e-5, "original vertex missed by {best}");
        }
        // Consecutive smoothed segments should not have sharp angular kinks.
        for w in dense.windows(3) {
            let a = (w[1] - w[0]).normalize();
            let b = (w[2] - w[1]).normalize();
            assert!(a.dot(b) > 0.90, "expected gentle bend, dot = {}", a.dot(b));
        }
    }

    #[test]
    fn river_chain_stitching_joins_degree_two_same_rank_seams() {
        let p0 = latlon_to_unit(48.0_f32.to_radians(), 8.0_f32.to_radians());
        let p1 = latlon_to_unit(49.0_f32.to_radians(), 8.2_f32.to_radians());
        let p2 = latlon_to_unit(50.0_f32.to_radians(), 8.0_f32.to_radians());
        // Unrelated river sitting between the two matching pieces (regression test for j < i).
        let q0 = latlon_to_unit(30.0_f32.to_radians(), 31.0_f32.to_radians());
        let q1 = latlon_to_unit(29.0_f32.to_radians(), 31.2_f32.to_radians());
        let stitched = stitch_river_chains(vec![
            (4, vec![p0, p1]),
            (5, vec![q0, q1]),
            (4, vec![p2, p1]),
        ]);
        assert_eq!(stitched.len(), 2);
        let merged = stitched.iter().find(|(r, _)| *r == 4).expect("rank-4 chain");
        assert_eq!(merged.1.len(), 3);
        // No segment may jump across unrelated rivers.
        for (_, chain) in &stitched {
            for w in chain.windows(2) {
                assert!(w[0].distance(w[1]) < 0.05, "unexpected long chord {}", w[0].distance(w[1]));
            }
        }
    }

    #[test]
    fn the_globe_outline_falls_inside_its_ring() {
        for distance in [1.08, 1.85, 3.2] {
            let camera = Camera { distance, ..Camera::default() };
            let (eye, height) = (camera.eye(), 1840.0);
            let to_eye = eye.normalize();
            let side = to_eye.any_orthonormal_vector();
            let [inner, outer] = outline_ring(&camera, height);
            for radius in [1.0, 1.0 + RELIEF_LIFT] {
                // Where the line of sight grazes a sphere of this radius.
                let c = radius / distance;
                let edge = (to_eye * c + side * (1.0 - c * c).sqrt()) * radius;
                let ndc = camera.view_proj(1.0).project_point3(edge);
                let r = ndc.truncate().length() * 0.5 * height;
                assert!(inner < r && r < outer, "{r} outside {inner}..{outer} at distance {distance}");
            }
        }
    }

    #[test]
    fn the_visible_cap_covers_everything_on_screen() {
        for distance in [1.08, 1.5, 3.2] {
            let camera = Camera { distance, ..Camera::default() };
            let (eye, cap) = (camera.eye(), visible_cap(camera.eye()));
            let to_eye = eye.normalize();
            let side = to_eye.any_orthonormal_vector();
            // The farthest peak that can still show over the horizon.
            let peak = 1.0 + RELIEF_LIFT;
            let angle = (1.0 / distance).acos() + (1.0 / peak).acos();
            let top = (to_eye * angle.cos() + side * angle.sin()) * peak;
            assert!(top.angle_between(to_eye) <= cap);
        }
    }
}
