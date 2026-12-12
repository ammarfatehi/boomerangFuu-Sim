//! One-step parity: feed recorded state+input, compare predicted next pos/vel per mechanic.
use bfu_sim::{
    map::ArenaMap,
    math::{Vec2, FIXED_DT},
    player::{step_players, PlayerBody, PlayerInputStep, DRAG},
};
use serde_json::Value;
use std::{collections::BTreeMap, collections::HashMap, fs};

fn v2(v: &Value) -> Vec2 {
    if let Some(arr) = v.as_array() {
        if arr.len() >= 2 {
            return Vec2::new(
                arr[0].as_f64().unwrap_or(0.0) as f32,
                arr[1].as_f64().unwrap_or(0.0) as f32,
            );
        }
    }
    Vec2::ZERO
}

fn f32_or(v: &Value, key: &str, default: f32) -> f32 {
    v.get(key).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(default)
}

fn bool_or(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

fn classify_mechanic(pa: &Value, pb: &Value) -> &'static str {
    let a_dash = bool_or(pa, "is_dashing", false);
    let b_dash = bool_or(pb, "is_dashing", false);
    if b_dash && !a_dash {
        return "dash_start";
    }
    if a_dash || b_dash {
        return "dash";
    }
    let a_push = f32_or(pa, "push_timer", 0.0);
    let b_push = f32_or(pb, "push_timer", 0.0);
    if b_push > a_push + 1e-4 {
        return "push_start";
    }
    if a_push > 0.0 || b_push > 0.0 || bool_or(pa, "is_stunned", false) || bool_or(pb, "is_stunned", false) {
        return "pushback";
    }
    let a_lunge = bool_or(pa, "is_lunging", false);
    let b_lunge = bool_or(pb, "is_lunging", false);
    if b_lunge && !a_lunge {
        return "slash_start";
    }
    if f32_or(pa, "lunge_timer", 0.0) > 0.0 {
        return "slash_lunge";
    }
    if a_lunge || b_lunge || bool_or(pa, "is_attacking", false) || bool_or(pb, "is_attacking", false) {
        return "slash_coast";
    }
    if bool_or(pa, "is_aiming", false) || bool_or(pb, "is_aiming", false) || f32_or(pb, "retrieve_charge", 0.0) > 0.0 {
        return "aim";
    }
    if f32_or(pa, "slide_factor", 1.0) < 1.0 || f32_or(pb, "slide_factor", 1.0) < 1.0 {
        return "slide";
    }
    if bool_or(pa, "is_disarmed", false) {
        return "walk_unarmed";
    }
    "walk"
}

fn load_body(pa: &Value, pb: &Value) -> PlayerBody {
    let radius = f32_or(pa, "physics_r", 0.8778);
    let mut b = PlayerBody::new(v2(&pa["pos"]), radius);
    b.vel = v2(&pa["vel"]);
    b.vel_stored = if pa.get("vel_stored").is_some() { v2(&pa["vel_stored"]) } else { b.vel };
    b.alive = pa["state"].as_str().unwrap_or("Dead") == "Alive";
    b.is_disarmed = bool_or(pa, "is_disarmed", false);
    b.is_aiming = bool_or(pa, "is_aiming", false);
    b.aim_move_lag = f32_or(pa, "aim_move_lag", 0.0);
    b.retrieve_charge = f32_or(pa, "retrieve_charge", 0.0);
    b.can_walk = bool_or(pb, "can_walk", true);
    b.can_rotate = bool_or(pb, "can_rotate", true);
    b.can_dash = bool_or(pa, "can_dash", true);
    b.slide_factor = f32_or(pa, "slide_factor", 1.0);
    b.drag = f32_or(pa, "drag", DRAG);
    b.is_dashing = bool_or(pa, "is_dashing", false);
    b.dash_timer = f32_or(pa, "dash_timer", 0.2);
    b.dash_cd = f32_or(pa, "dash_cd", 0.0);
    b.dash_dir = v2(&pa["dash_dir"]);
    b.is_lunging = bool_or(pa, "is_lunging", false);
    b.lunge_timer = f32_or(pa, "lunge_timer", 0.0);
    b.lunge_dir = v2(&pa["lunge_dir"]);
    b.push_timer = f32_or(pa, "push_timer", 0.0);
    b.push_duration = f32_or(pa, "push_duration", 0.0);
    b.push_strength = f32_or(pa, "push_strength", 0.0);
    b.push_dir = v2(&pa["push_dir"]);
    b.is_stunned = bool_or(pa, "is_stunned", false);
    b.last_input_move = v2(&pa["last_input_move"]);
    b
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = (((v.len() - 1) as f32) * p).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("Usage: parity <maps_dir> <trace1.jsonl> [trace2.jsonl ...]");
        std::process::exit(1);
    }
    let maps_dir = &args[0];
    let mut maps: HashMap<String, ArenaMap> = HashMap::new();
    let mut all_pos: Vec<f32> = Vec::new();
    let mut all_vel: Vec<f32> = Vec::new();
    let mut buckets: BTreeMap<&'static str, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
    let mut worst: Vec<(f32, String)> = Vec::new();

    for f in &args[1..] {
        let ticks: Vec<Value> = fs::read_to_string(f)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        for w in ticks.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if a.get("game_state").and_then(|s| s.as_str()).unwrap_or("Playing") != "Playing" {
                continue;
            }
            let scene = b["scene"].as_str().unwrap().to_string();
            let map = maps
                .entry(scene.clone())
                .or_insert_with(|| ArenaMap::from_file(format!("{maps_dir}/{scene}.json")).unwrap());
            let raw_dt = f32_or(b, "fixed_dt", FIXED_DT);
            // Old StateSnapshot rounded 0.016666 to 0.01667; snap back to exact TimeManager dt
            let dt = if (raw_dt - 0.01667).abs() < 1e-6 || raw_dt <= 0.0 {
                FIXED_DT
            } else {
                raw_dt
            };

            let pa_arr = a["players"].as_array().unwrap();
            let pb_arr = b["players"].as_array().unwrap();
            let n = pa_arr.len().min(pb_arr.len());
            let mut bodies: Vec<PlayerBody> = Vec::with_capacity(n);
            let mut inps: Vec<PlayerInputStep> = Vec::with_capacity(n);

            for i in 0..n {
                let (pa, pb) = (&pa_arr[i], &pb_arr[i]);
                bodies.push(load_body(pa, pb));
                let mut mx = f32_or(&pb["inp"], "mx", 0.0);
                let mut my = f32_or(&pb["inp"], "my", 0.0);
                let dash_started = bool_or(pb, "is_dashing", false) && !bool_or(pa, "is_dashing", false);
                let lunge_started = bool_or(pb, "is_lunging", false) && !bool_or(pa, "is_lunging", false);
                if dash_started {
                    let dd = v2(&pb["dash_dir"]);
                    if dd.sqr_mag() > 1e-6 {
                        mx = dd.x;
                        my = dd.y;
                    }
                } else if lunge_started {
                    let ld = v2(&pb["lunge_dir"]);
                    if ld.sqr_mag() > 1e-6 {
                        mx = ld.x;
                        my = ld.y;
                    }
                }
                inps.push(PlayerInputStep {
                    move_vec: Vec2::new(mx, my),
                    dash: dash_started,
                    attack: lunge_started,
                });
            }

            step_players(&mut bodies, map, &inps, dt);

            for i in 0..n {
                let (pa, pb) = (&pa_arr[i], &pb_arr[i]);
                if pa["state"] != "Alive" || pb["state"] != "Alive" || bool_or(pb, "is_spawning", false) {
                    continue;
                }
                let pe = (bodies[i].pos - v2(&pb["pos"])).mag();
                let ve = (bodies[i].vel - v2(&pb["vel"])).mag();
                let mech = classify_mechanic(pa, pb);
                let entry = buckets.entry(mech).or_insert_with(|| (Vec::new(), Vec::new()));
                entry.0.push(pe);
                entry.1.push(ve);
                all_pos.push(pe);
                all_vel.push(ve);
                if ve > 1.0 && worst.len() < 12 {
                    worst.push((ve, format!("{f} tick {} slot {} [{mech}] pe={pe:.4}", b["tick"], pb["slot"])));
                }
            }
        }
    }

    println!("=== recorder/sim 1-Step Parity (units: wu, wu/s) ===");
    println!(
        "{:<14} {:>7} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} {:>8}",
        "mechanic", "n", "pos p50", "p90", "p99", "max", "vel p50", "p90", "p99", "max"
    );
    for (mech, (ref mut pv, ref mut vv)) in &mut buckets {
        println!(
            "{:<14} {:>7} | {:>8.4} {:>8.4} {:>8.4} {:>8.4} | {:>8.4} {:>8.4} {:>8.4} {:>8.4}",
            mech,
            pv.len(),
            pct(pv, 0.50),
            pct(pv, 0.90),
            pct(pv, 0.99),
            pct(pv, 1.00),
            pct(vv, 0.50),
            pct(vv, 0.90),
            pct(vv, 0.99),
            pct(vv, 1.00),
        );
    }
    println!(
        "{:<14} {:>7} | {:>8.4} {:>8.4} {:>8.4} {:>8.4} | {:>8.4} {:>8.4} {:>8.4} {:>8.4}",
        "ALL",
        all_pos.len(),
        pct(&mut all_pos, 0.50),
        pct(&mut all_pos, 0.90),
        pct(&mut all_pos, 0.99),
        pct(&mut all_pos, 1.00),
        pct(&mut all_vel, 0.50),
        pct(&mut all_vel, 0.90),
        pct(&mut all_vel, 0.99),
        pct(&mut all_vel, 1.00),
    );
    for (e, w) in worst {
        println!("  worst vel err {e:.4} @ {w}");
    }
}
