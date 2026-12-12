//! One-step parity: feed recorded state+input, compare predicted next pos/vel.
use bfu_sim::{map::ArenaMap, math::Vec2, player::PlayerBody};
use serde_json::Value;
use std::{collections::HashMap, fs};

fn v2(v: &Value) -> Vec2 { Vec2::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32) }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let maps_dir = &args[0];
    let mut maps: HashMap<String, ArenaMap> = HashMap::new();
    let (mut n, mut pos_err, mut vel_err) = (0usize, Vec::new(), Vec::new());
    let mut worst: Vec<(f32, String)> = vec![];
    for f in &args[1..] {
        let ticks: Vec<Value> = fs::read_to_string(f).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        for w in ticks.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            let scene = b["scene"].as_str().unwrap().to_string();
            let map = maps.entry(scene.clone()).or_insert_with(|| ArenaMap::from_file(format!("{maps_dir}/{scene}.json")).unwrap());
            let dt = b["fixed_dt"].as_f64().unwrap() as f32;
            for (pa, pb) in a["players"].as_array().unwrap().iter().zip(b["players"].as_array().unwrap()) {
                let skip = ["is_dashing","is_stunned","is_lunging","is_attacking","is_aiming","is_disarming","is_spawning"]
                    .iter().any(|k| pa[*k].as_bool().unwrap() || pb[*k].as_bool().unwrap());
                if skip || pa["state"] != "Alive" || pb["state"] != "Alive" || !pb["can_walk"].as_bool().unwrap()
                    || pb["retrieve_charge"].as_f64().unwrap() > 0.0 || pb["slide_factor"].as_f64().unwrap() < 1.0 { continue; }
                let mut body = PlayerBody { pos: v2(&pa["pos"]), vel: v2(&pa["vel"]), radius: pa["physics_r"].as_f64().unwrap() as f32 };
                let u = Vec2::new(pb["inp"]["mx"].as_f64().unwrap() as f32, pb["inp"]["my"].as_f64().unwrap() as f32);
                body.step_walk(map, u, dt);
                let pe = (body.pos - v2(&pb["pos"])).mag();
                let ve = (body.vel - v2(&pb["vel"])).mag();
                pos_err.push(pe); vel_err.push(ve); n += 1;
                if ve > 1.0 && worst.len() < 8 { worst.push((ve, format!("{f} tick {} slot {}", b["tick"], pb["slot"]))); }
            }
        }
    }
    let pct = |v: &mut Vec<f32>, p: f32| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f32 * p) as usize] };
    println!("samples {n}");
    for (name, v) in [("pos", &mut pos_err), ("vel", &mut vel_err)] {
        println!("{name} err p50 {:.4} p90 {:.4} p99 {:.4} max {:.4}", pct(v, 0.5), pct(v, 0.9), pct(v, 0.99), pct(v, 1.0));
    }
    for (e, w) in worst { println!("  vel err {e:.2} @ {w}"); }
}
