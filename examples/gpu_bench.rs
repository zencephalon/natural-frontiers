//! GPU cost and output of the fluid step and the globe, on a saved campaign.
//!
//!     cargo run --release --example gpu_bench -- save.json [out_dir]
//!
//! Times `GpuFieldSim::step` and `ContinuumGlobeRenderer::render` + `composite`
//! at 2960x1840 with `glFinish`, and prints a hash of the exact fp32 field after
//! 60 substeps. With `out_dir`, also writes the field (`field.raw`) and each view
//! (`view_*.png`), so two builds can be compared for speed *and* for identical
//! results. `NF_MSAA=1` draws the globe with 4x MSAA.

use eframe::egui;
use eframe::glow::{self, HasContext};
use natural_frontiers::continuum::{ContinuumWorld, VisualAtlas};
use natural_frontiers::continuum_globe::{Camera, ContinuumGlobeRenderer, GlobePaintOptions, GlobeView};
use natural_frontiers::gpu_sim::{FieldCell, FieldSnapshot, GpuFieldSim};
use natural_frontiers::telemetry;
use std::path::{Path, PathBuf};
use std::time::Instant;

const W: i32 = 2960;
const H: i32 = 1840;
/// `(name, lat, lon, distance, fog, sea overlay, arability heatmap)`
const VIEWS: [(&str, f32, f32, f32, bool, bool, bool); 6] = [
    ("europe", 44.0, 14.0, 1.85, false, true, false),
    ("europe_fog", 44.0, 14.0, 1.85, true, true, false),
    ("globe", 20.0, 40.0, 3.2, false, true, false),
    ("aegean", 38.5, 25.0, 1.10, false, true, false),
    ("alps", 46.5, 9.0, 1.25, false, false, false),
    ("heatmap", 40.0, 20.0, 1.6, false, true, true),
];

struct Bench {
    save: PathBuf,
    out: Option<PathBuf>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Bit-exact fingerprint of the field, and how much of the map is in use.
fn report_field(f: &FieldSnapshot) {
    for (name, cells) in [("land", &f.land), ("sea", &f.sea)] {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for c in cells.iter() {
            for (id, v) in c.ids.iter().zip(c.vals) {
                h = (h ^ (u64::from(*id) << 32 | u64::from(v.to_bits()))).wrapping_mul(0x0100_0000_01b3);
            }
        }
        let used = |c: &FieldCell| c.vals[0] > 0.0;
        let tiles = |px: usize| {
            let mut n = 0;
            for ty in 0..f.height / px {
                for tx in 0..f.width / px {
                    n += (0..px * px).any(|i| used(&cells[(ty * px + i / px) * f.width + tx * px + i % px])) as usize;
                }
            }
            100.0 * n as f32 / (f.width * f.height / (px * px)) as f32
        };
        let multi_px = 100.0 * cells.iter().filter(|c| c.vals[1] > 0.0).count() as f32 / cells.len() as f32;
        let px = 100.0 * cells.iter().filter(|c| used(c)).count() as f32 / cells.len() as f32;
        println!("{name:<5} field {h:016x}  used: {px:.1}% of pixels ({multi_px:.1}% shared), {:.1}% of 16px tiles, {:.1}% of 8px tiles", tiles(16), tiles(8));
    }
}

impl Bench {
    fn run(&self, gl: &glow::Context) {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let world = ContinuumWorld::load_dir(&data).expect("world");
        let atlas = VisualAtlas::load(&data.join("visual_4k.bin")).ok();
        let (state, snap) = telemetry::load_game(&self.save).expect("save");
        let mut c = state.campaign;
        c.restore_after_load(&world);
        let mut sim = GpuFieldSim::new(gl, &world).expect("sim");
        let mut globe = ContinuumGlobeRenderer::new(gl, &world, atlas.as_ref()).expect("globe");
        let vision: Vec<f32> = (0..240 * 120).map(|i| ((i % 240) as f32 / 40.0).sin().max(0.0)).collect();
        globe.update_vision(gl, &vision);

        let (land, sea) = c.build_gpu_sources();
        sim.reset(gl);
        sim.set_infra(gl, &c.road_grid);
        sim.set_sources(gl, &land, &sea);
        if let Some(s) = &snap {
            sim.seed_from_snapshot(gl, s).expect("seed");
        }
        let params = c.gpu_sim_params(0.1);
        sim.step(gl, &params, 60);
        unsafe { gl.finish() };
        let field = sim.readback_full(gl);
        report_field(&field);
        if let Some(out) = &self.out {
            std::fs::create_dir_all(out).unwrap();
            let raw: Vec<u8> = field.land.iter().chain(&field.sea)
                .flat_map(|c| c.ids.into_iter().chain(c.vals.into_iter().flat_map(f32::to_le_bytes)))
                .collect();
            std::fs::write(out.join("field.raw"), raw).unwrap();
        }
        let mut best = Vec::new();
        for _ in 0..25 {
            let t = Instant::now();
            sim.step(gl, &params, 6);
            unsafe { gl.finish() };
            best.push(ms(t) / 6.0);
        }
        best.sort_by(f64::total_cmp);
        println!("{:<14} p50 {:>7.3} ms  min {:>7.3}", "fluid substep", best[best.len() / 2], best[0]);
        let mut t_src = Vec::new();
        for _ in 0..15 {
            let t = Instant::now();
            sim.set_sources(gl, &land, &sea);
            unsafe { gl.finish() };
            t_src.push(ms(t));
        }
        t_src.sort_by(f64::total_cmp);
        println!("{:<14} p50 {:>7.3} ms  min {:>7.3}", "set_sources", t_src[7], t_src[0]);

        let colors = c.polity_colors();
        let mut t_wash = Vec::new();
        for _ in 0..15 {
            sim.step(gl, &params, 1);
            unsafe { gl.finish() };
            let t = Instant::now();
            globe.prepare(gl, &mut sim, &colors, &Camera { distance: 1.85, ..Camera::default() });
            unsafe { gl.finish() };
            t_wash.push(ms(t));
        }
        t_wash.sort_by(f64::total_cmp);
        println!("{:<14} p50 {:>7.3} ms  min {:>7.3}", "wash", t_wash[7], t_wash[0]);

        // Every build renders its views from the same state: 210 substeps after the seed.
        sim.reset(gl);
        sim.set_sources(gl, &land, &sea);
        if let Some(s) = &snap {
            sim.seed_from_snapshot(gl, s).expect("seed");
        }
        sim.step(gl, &params, 210);
        unsafe {
            // Stands in for the window: a plain target the globe is composited into.
            let window = gl.create_framebuffer().unwrap();
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(window));
            let rb = gl.create_renderbuffer().unwrap();
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(rb));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, W, H);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::RENDERBUFFER, Some(rb));
            assert_eq!(gl.check_framebuffer_status(glow::FRAMEBUFFER), glow::FRAMEBUFFER_COMPLETE);
            globe.set_samples(if std::env::var("NF_MSAA").is_ok_and(|v| v == "1") { 4 } else { 0 });
            for (name, lat, lon, distance, fog, sea_on, heat) in VIEWS {
                let mut camera = Camera { lat: lat.to_radians(), lon: lon.to_radians(), distance, ..Camera::default() };
                let opts = GlobePaintOptions {
                    land_alpha: 0.72,
                    sea_overlay_alpha: if sea_on { 0.65 } else { 0.0 },
                    time: 12.5,
                    fog_enabled: fog,
                    arability_heatmap_alpha: if heat { 1.0 } else { 0.0 },
                    heatmap_player_id: 0,
                    ..GlobePaintOptions::default()
                };
                let mut times = Vec::new();
                let lon0 = camera.lon;
                for i in 0..16 {
                    // The last frame returns to the reference view for the dump.
                    camera.lon = if i == 15 { lon0 } else { lon0 + 0.002 * i as f32 };
                    let t = Instant::now();
                    let view = GlobeView { camera, aspect: W as f32 / H as f32, size: [W, H], opts };
                    globe.render(gl, &mut sim, &colors, &view);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(window));
                    gl.viewport(0, 0, W, H);
                    gl.disable(glow::SCISSOR_TEST);
                    gl.clear_color(0.02, 0.03, 0.05, 1.0);
                    gl.clear(glow::COLOR_BUFFER_BIT);
                    globe.composite(gl);
                    gl.finish();
                    times.push(ms(t));
                }
                times.sort_by(f64::total_cmp);
                println!("{name:<14} p50 {:>7.3} ms  min {:>7.3}", times[8], times[0]);
                if let Some(out) = &self.out {
                    gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(window));
                    let mut px = vec![0u8; (W * H * 4) as usize];
                    gl.read_pixels(0, 0, W, H, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(&mut px));
                    let row = (W * 4) as usize;
                    let flipped: Vec<u8> = px.chunks_exact(row).rev().flatten().copied().collect();
                    telemetry::write_png(&out.join(format!("view_{name}.png")), W as u32, H as u32, &flipped).unwrap();
                }
            }
            println!("glGetError 0x{:04X}", gl.get_error());
        }
    }
}

impl eframe::App for Bench {
    fn update(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {}
}

fn main() -> eframe::Result<()> {
    let mut args = std::env::args().skip(1).map(PathBuf::from);
    let save = args.next().expect("usage: gpu_bench <save.json> [out_dir]");
    let bench = Bench { save, out: args.next() };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([320.0, 200.0]).with_active(false),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "gpu bench",
        options,
        Box::new(move |cc| {
            bench.run(cc.gl.as_ref().expect("glow"));
            std::process::exit(0);
            #[allow(unreachable_code)]
            Ok(Box::new(bench))
        }),
    )
}
