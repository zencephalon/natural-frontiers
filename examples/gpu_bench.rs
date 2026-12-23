//! GPU cost and output of the fluid step and the globe, on a saved campaign.
//!
//!     cargo run --release --example gpu_bench -- save.json [out_dir]
//!
//! Times `GpuFieldSim::step` and `ContinuumGlobeRenderer::paint` (2960x1840,
//! 4x MSAA) with `glFinish`. With `out_dir`, also writes the exact field after
//! 60 substeps (`field.bin`) and each view (`view_*.png`), so two builds can be
//! compared for speed *and* for identical results.

use eframe::egui;
use eframe::glow::{self, HasContext};
use natural_frontiers::continuum::{ContinuumWorld, VisualAtlas};
use natural_frontiers::continuum_globe::{Camera, ContinuumGlobeRenderer, GlobePaintOptions};
use natural_frontiers::gpu_sim::GpuFieldSim;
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
        if let Some(out) = &self.out {
            std::fs::create_dir_all(out).unwrap();
            std::fs::write(out.join("field.bin"), sim.readback_full(gl).to_bytes()).unwrap();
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

        unsafe {
            let make = |samples: i32| {
                let fbo = gl.create_framebuffer().unwrap();
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                for (fmt, att) in [(glow::RGBA8, glow::COLOR_ATTACHMENT0), (glow::DEPTH_COMPONENT24, glow::DEPTH_ATTACHMENT)] {
                    let rb = gl.create_renderbuffer().unwrap();
                    gl.bind_renderbuffer(glow::RENDERBUFFER, Some(rb));
                    gl.renderbuffer_storage_multisample(glow::RENDERBUFFER, samples, fmt, W, H);
                    gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, att, glow::RENDERBUFFER, Some(rb));
                }
                assert_eq!(gl.check_framebuffer_status(glow::FRAMEBUFFER), glow::FRAMEBUFFER_COMPLETE);
                fbo
            };
            let (msaa, plain) = (make(4), make(0));
            for (name, lat, lon, distance, fog, sea_on, heat) in VIEWS {
                let mut camera = Camera { lat: lat.to_radians(), lon: lon.to_radians(), distance, ..Camera::default() };
                let opts = GlobePaintOptions {
                    land_alpha: 0.72,
                    sea_overlay_alpha: if sea_on { 0.65 } else { 0.0 },
                    time: 12.5,
                    polity_colors: c.polity_colors(),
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
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(msaa));
                    gl.viewport(0, 0, W, H);
                    gl.disable(glow::SCISSOR_TEST);
                    gl.clear_color(0.02, 0.03, 0.05, 1.0);
                    gl.clear(glow::COLOR_BUFFER_BIT);
                    globe.paint(gl, &sim, &camera, W as f32 / H as f32, &opts);
                    gl.finish();
                    times.push(ms(t));
                }
                times.sort_by(f64::total_cmp);
                println!("{name:<14} p50 {:>7.3} ms  min {:>7.3}", times[8], times[0]);
                if let Some(out) = &self.out {
                    gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(msaa));
                    gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(plain));
                    gl.blit_framebuffer(0, 0, W, H, 0, 0, W, H, glow::COLOR_BUFFER_BIT, glow::NEAREST);
                    gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(plain));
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
