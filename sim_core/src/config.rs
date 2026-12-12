#![allow(dead_code)]
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct GameConstants {
    pub meta: MetaConstants,
    pub movement: MovementConstants,
    pub dash: DashConstants,
    pub slash: SlashConstants,
    pub boomerang: BoomerangConstants,
    pub combat: CombatConstants,
    pub powerups: PowerupsConstants,
    pub competition_rules: CompetitionRules,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MetaConstants {
    pub source_app_id: u32,
    pub unity_version: String,
    pub scripting_backend: String,
    pub source_fixed_delta_time: f32,
    pub sim_hz: u32,
    pub player_diameter_world_units: f32,
    pub coordinate_plane: String,
    #[serde(default)]
    pub notes: Option<String>,
}

fn default_walk_force_armed_wu() -> f32 {
    200.0
}
fn default_walk_force_unarmed_wu() -> f32 {
    230.0
}
fn default_drag() -> f32 {
    11.0
}
fn default_speed_limit_wu() -> f32 {
    40.0
}
fn default_edge_assist() -> f32 {
    0.5
}
fn default_wet_slide_factor() -> f32 {
    0.25
}
fn default_wet_drag() -> f32 {
    1.0
}
fn default_wet_recovery_rate() -> f32 {
    7.0
}
fn default_dash_force_mult() -> f32 {
    1.25
}
fn default_dash_timer_start_frac() -> f32 {
    0.2
}
fn default_disarm_lunge_cd() -> f32 {
    0.425
}
fn default_retrieve_charge_dur() -> f32 {
    4.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct WetFloorConstants {
    #[serde(default = "default_wet_slide_factor")]
    pub slide_factor: f32,
    #[serde(default = "default_wet_drag")]
    pub drag: f32,
    #[serde(default = "default_wet_recovery_rate")]
    pub recovery_rate: f32,
}

impl Default for WetFloorConstants {
    fn default() -> Self {
        Self {
            slide_factor: default_wet_slide_factor(),
            drag: default_wet_drag(),
            recovery_rate: default_wet_recovery_rate(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MovementConstants {
    pub player_radius: f32,
    pub max_speed: f32,
    pub acceleration: f32,
    pub deceleration: f32,
    pub turn_rate_rad_s: f32,
    pub charge_move_speed_multiplier: f32,
    #[serde(default = "default_walk_force_armed_wu")]
    pub walk_force_armed_wu: f32,
    #[serde(default = "default_walk_force_unarmed_wu")]
    pub walk_force_unarmed_wu: f32,
    #[serde(default = "default_drag")]
    pub drag: f32,
    #[serde(default = "default_speed_limit_wu")]
    pub speed_limit_wu: f32,
    #[serde(default = "default_edge_assist")]
    pub edge_assist: f32,
    #[serde(default)]
    pub wet_floor: WetFloorConstants,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CurvePoint {
    pub t: f32,
    pub value: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DashConstants {
    pub speed: f32,
    pub duration_s: f32,
    pub cooldown_s: f32,
    pub invulnerable_duration_s: f32,
    pub crosses_water: bool,
    pub velocity_curve: Vec<CurvePoint>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SlashConstants {
    pub range: f32,
    pub arc_angle_deg: f32,
    pub windup_s: f32,
    pub active_s: f32,
    pub recovery_s: f32,
    pub cooldown_s: f32,
    pub lunge_speed: f32,
    pub parry_deflect_speed_multiplier: f32,
    pub parry_stun_or_hitstop_s: f32,
    #[serde(default = "default_disarm_lunge_cd")]
    pub disarm_lunge_cooldown_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BoomerangConstants {
    pub radius: f32,
    pub pickup_radius: f32,
    pub tap_throw_speed: f32,
    pub max_charge_throw_speed: f32,
    pub min_charge_time_s: f32,
    pub max_charge_time_s: f32,
    pub flight_deceleration: f32,
    pub min_lethal_speed: f32,
    pub drop_speed_threshold: f32,
    pub max_wall_bounces: u32,
    pub wall_bounce_restitution: f32,
    pub curve_steering_rate_rad_s: f32,
    pub recall_acceleration: f32,
    pub recall_max_speed: f32,
    pub recall_homing_turn_rate_rad_s: f32,
    pub friendly_fire_self_delay_s: f32,
    pub flies_over_water: bool,
    #[serde(default = "default_retrieve_charge_dur")]
    pub retrieve_charge_duration_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CombatConstants {
    pub kill_hitstop_s: f32,
    pub water_kills_player: bool,
    pub self_boomerang_can_kill: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShieldPowerupConstants {
    pub hits_absorbed: u32,
    pub break_invulnerable_s: f32,
    pub blocks_water: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CaffeinatedPowerupConstants {
    pub move_speed_multiplier: f32,
    pub dash_cooldown_multiplier: f32,
    pub slash_cooldown_multiplier: f32,
    pub charge_speed_multiplier: f32,
    #[serde(default = "default_dash_force_mult")]
    pub dash_force_multiplier: f32,
    #[serde(default = "default_dash_timer_start_frac")]
    pub dash_timer_start_fraction: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExtraBoomerangPowerupConstants {
    pub max_boomerangs: u8,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExplosivePowerupConstants {
    pub blast_radius: f32,
    pub fuse_after_impact_s: f32,
    pub detonates_on_recall: bool,
    pub kills_owner: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DashThroughWallsPowerupConstants {
    pub speed_multiplier: f32,
    pub duration_multiplier: f32,
    pub max_wall_thickness_clearance: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PowerupsConstants {
    pub max_stacked: u8,
    pub max_books_on_map: usize,
    pub book_pickup_radius: f32,
    pub book_spawn_interval_s: f32,
    pub book_initial_spawn_delay_s: f32,
    pub shield: ShieldPowerupConstants,
    pub caffeinated: CaffeinatedPowerupConstants,
    pub extra_boomerang: ExtraBoomerangPowerupConstants,
    pub explosive: ExplosivePowerupConstants,
    pub dash_through_walls: DashThroughWallsPowerupConstants,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompetitionRules {
    pub num_players: usize,
    pub max_active_boomerangs: usize,
    pub sudden_death_start_s: f32,
    pub sudden_death_shrink_rate_per_s: f32,
    pub sudden_death_min_radius: f32,
    pub max_round_duration_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Bounds {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

impl Bounds {
    pub fn width(&self) -> f32 {
        (self.max_x - self.min_x).max(1e-3)
    }

    pub fn height(&self) -> f32 {
        (self.max_y - self.min_y).max(1e-3)
    }

    pub fn center_x(&self) -> f32 {
        0.5 * (self.min_x + self.max_x)
    }

    pub fn center_y(&self) -> f32 {
        0.5 * (self.min_y + self.max_y)
    }

    pub fn diag(&self) -> f32 {
        let w = self.width();
        let h = self.height();
        (w * w + h * h).sqrt().max(1e-3)
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ShapeDef {
    Obb {
        cx: f32,
        cy: f32,
        half_w: f32,
        half_h: f32,
        angle_rad: f32,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        is_interactive: Option<bool>,
        #[serde(default)]
        is_oob: Option<bool>,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        is_interactive: Option<bool>,
        #[serde(default)]
        is_oob: Option<bool>,
    },
    Polygon {
        vertices: Vec<Point2D>,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        is_interactive: Option<bool>,
        #[serde(default)]
        is_oob: Option<bool>,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct BreakablePropDef {
    pub id: String,
    pub kind: String,
    pub shape: ShapeDef,
    pub blocks_movement: bool,
    pub blocks_boomerang: bool,
    pub breaks_on: Vec<String>,
    #[serde(default)]
    pub is_interactive: Option<bool>,
    #[serde(default)]
    pub is_oob: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LethalHazardDef {
    pub kind: String,
    pub shape: ShapeDef,
    pub kills_player: bool,
    pub blocks_boomerang: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArenaDef {
    pub id: String,
    pub name: String,
    pub source_scene: String,
    pub bounds: Bounds,
    #[serde(default)]
    pub box_center_wu: [f32; 2],
    #[serde(default)]
    pub box_rot_deg: f32,
    pub solid_walls: Vec<ShapeDef>,
    pub breakable_props: Vec<BreakablePropDef>,
    pub lethal_hazards: Vec<LethalHazardDef>,
    #[serde(default)]
    pub floor_shapes: Vec<ShapeDef>,
    #[serde(default)]
    pub wet_floor_shapes: Vec<ShapeDef>,
    pub player_spawns: Vec<Point2D>,
    pub powerup_spawns: Vec<Point2D>,
}

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

#[derive(Debug, Clone)]
pub enum ShapeKind {
    Obb {
        cx: f32,
        cy: f32,
        half_w: f32,
        half_h: f32,
        cos_a: f32,
        sin_a: f32,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
    },
    Polygon {
        vertices: Vec<(f32, f32)>,
        cx: f32,
        cy: f32,
        bounding_radius: f32,
    },
}

/// Preprocessed shape with cached AABB for fast collision & raycast culling.
#[derive(Debug, Clone)]
pub struct Shape {
    pub kind: ShapeKind,
    pub aabb: Aabb,
    pub is_perimeter: bool,
    pub is_interactive: bool,
    pub is_oob: bool,
}

impl Shape {
    pub fn from_def(def: &ShapeDef, bounds: &Bounds) -> Self {
        Self::from_def_with_defaults(def, bounds, false, None)
    }

    pub fn from_def_with_defaults(
        def: &ShapeDef,
        bounds: &Bounds,
        default_interactive: bool,
        default_oob_override: Option<bool>,
    ) -> Self {
        let eps = 0.25;
        match def {
            ShapeDef::Obb {
                cx,
                cy,
                half_w,
                half_h,
                angle_rad,
                tag,
                is_interactive,
                is_oob,
            } => {
                let cos_a = angle_rad.cos();
                let sin_a = angle_rad.sin();
                let ext_x = half_w * cos_a.abs() + half_h * sin_a.abs();
                let ext_y = half_w * sin_a.abs() + half_h * cos_a.abs();
                let aabb = Aabb {
                    min_x: cx - ext_x,
                    max_x: cx + ext_x,
                    min_y: cy - ext_y,
                    max_y: cy + ext_y,
                };
                let touches_edge = aabb.min_x <= bounds.min_x + eps
                    || aabb.max_x >= bounds.max_x - eps
                    || aabb.min_y <= bounds.min_y + eps
                    || aabb.max_y >= bounds.max_y - eps;
                let tag_is_perimeter = tag
                    .as_deref()
                    .map(|t| t.starts_with("perimeter_") || t.starts_with("cliff_rail_"))
                    .unwrap_or(false);
                let is_perim = touches_edge || tag_is_perimeter;
                Shape {
                    kind: ShapeKind::Obb {
                        cx: *cx,
                        cy: *cy,
                        half_w: *half_w,
                        half_h: *half_h,
                        cos_a,
                        sin_a,
                    },
                    aabb,
                    is_perimeter: is_perim,
                    is_interactive: is_interactive.unwrap_or(default_interactive),
                    is_oob: is_oob.unwrap_or_else(|| default_oob_override.unwrap_or(is_perim)),
                }
            }
            ShapeDef::Circle {
                cx,
                cy,
                radius,
                tag,
                is_interactive,
                is_oob,
            } => {
                let aabb = Aabb {
                    min_x: cx - radius,
                    max_x: cx + radius,
                    min_y: cy - radius,
                    max_y: cy + radius,
                };
                let touches_edge = aabb.min_x <= bounds.min_x + eps
                    || aabb.max_x >= bounds.max_x - eps
                    || aabb.min_y <= bounds.min_y + eps
                    || aabb.max_y >= bounds.max_y - eps;
                let tag_is_perimeter = tag
                    .as_deref()
                    .map(|t| t.starts_with("perimeter_"))
                    .unwrap_or(false);
                let is_perim = touches_edge || tag_is_perimeter;
                Shape {
                    kind: ShapeKind::Circle {
                        cx: *cx,
                        cy: *cy,
                        radius: *radius,
                    },
                    aabb,
                    is_perimeter: is_perim,
                    is_interactive: is_interactive.unwrap_or(default_interactive),
                    is_oob: is_oob.unwrap_or_else(|| default_oob_override.unwrap_or(is_perim)),
                }
            }
            ShapeDef::Polygon {
                vertices,
                tag,
                is_interactive,
                is_oob,
            } => {
                let verts: Vec<(f32, f32)> = vertices.iter().map(|p| (p.x, p.y)).collect();
                let n = verts.len().max(1) as f32;
                let cx = verts.iter().map(|v| v.0).sum::<f32>() / n;
                let cy = verts.iter().map(|v| v.1).sum::<f32>() / n;
                let mut bounding_radius = 0.0f32;
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for &(vx, vy) in &verts {
                    let r = ((vx - cx).powi(2) + (vy - cy).powi(2)).sqrt();
                    if r > bounding_radius {
                        bounding_radius = r;
                    }
                    min_x = min_x.min(vx);
                    max_x = max_x.max(vx);
                    min_y = min_y.min(vy);
                    max_y = max_y.max(vy);
                }
                let aabb = Aabb {
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                };
                let touches_edge = aabb.min_x <= bounds.min_x + eps
                    || aabb.max_x >= bounds.max_x - eps
                    || aabb.min_y <= bounds.min_y + eps
                    || aabb.max_y >= bounds.max_y - eps;
                let tag_is_perimeter = tag
                    .as_deref()
                    .map(|t| t.starts_with("perimeter_"))
                    .unwrap_or(false);
                let is_perim = touches_edge || tag_is_perimeter;
                Shape {
                    kind: ShapeKind::Polygon {
                        vertices: verts,
                        cx,
                        cy,
                        bounding_radius,
                    },
                    aabb,
                    is_perimeter: is_perim,
                    is_interactive: is_interactive.unwrap_or(default_interactive),
                    is_oob: is_oob.unwrap_or_else(|| default_oob_override.unwrap_or(is_perim)),
                }
            }
        }
    }

    #[inline]
    pub fn is_perimeter(&self) -> bool {
        self.is_perimeter
    }

    pub fn center_and_radius(&self) -> (f32, f32, f32) {
        match &self.kind {
            ShapeKind::Obb {
                cx,
                cy,
                half_w,
                half_h,
                ..
            } => (*cx, *cy, (half_w * half_w + half_h * half_h).sqrt()),
            ShapeKind::Circle { cx, cy, radius } => (*cx, *cy, *radius),
            ShapeKind::Polygon {
                cx,
                cy,
                bounding_radius,
                ..
            } => (*cx, *cy, *bounding_radius),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BreakableProp {
    pub id: String,
    pub shape: Shape,
    pub blocks_movement: bool,
    pub blocks_boomerang: bool,
    pub breaks_on_slash: bool,
    pub breaks_on_boomerang: bool,
    pub breaks_on_dash: bool,
    pub breaks_on_explosion: bool,
}

#[derive(Debug, Clone)]
pub struct LethalHazard {
    pub kind: String,
    pub shape: Shape,
    pub kills_player: bool,
    pub blocks_boomerang: bool,
}

#[derive(Debug, Clone)]
pub struct Arena {
    pub id: String,
    pub bounds: Bounds,
    pub box_center_wu: [f32; 2],
    pub box_rot_deg: f32,
    pub solid_walls: Vec<Shape>,
    pub breakable_props: Vec<BreakableProp>,
    pub lethal_hazards: Vec<LethalHazard>,
    pub floor_shapes: Vec<Shape>,
    pub wet_floor_shapes: Vec<Shape>,
    pub player_spawns: Vec<(f32, f32)>,
    pub powerup_spawns: Vec<(f32, f32)>,
}

impl Arena {
    pub fn from_def(def: ArenaDef) -> Self {
        let bounds = def.bounds;
        let solid_walls = def
            .solid_walls
            .iter()
            .map(|s| Shape::from_def_with_defaults(s, &bounds, false, None))
            .collect();
        let breakable_props = def
            .breakable_props
            .into_iter()
            .map(|p| {
                let mut shape =
                    Shape::from_def_with_defaults(&p.shape, &bounds, true, Some(false));
                if let Some(inter) = p.is_interactive {
                    shape.is_interactive = inter;
                }
                if let Some(oob) = p.is_oob {
                    shape.is_oob = oob;
                }
                BreakableProp {
                    id: p.id,
                    shape,
                    blocks_movement: p.blocks_movement,
                    blocks_boomerang: p.blocks_boomerang,
                    breaks_on_slash: p.breaks_on.iter().any(|b| b == "slash"),
                    breaks_on_boomerang: p.breaks_on.iter().any(|b| b == "boomerang"),
                    breaks_on_dash: p.breaks_on.iter().any(|b| b == "dash"),
                    breaks_on_explosion: p.breaks_on.iter().any(|b| b == "explosion"),
                }
            })
            .collect();
        let lethal_hazards = def
            .lethal_hazards
            .into_iter()
            .map(|h| LethalHazard {
                kind: h.kind,
                shape: Shape::from_def(&h.shape, &bounds),
                kills_player: h.kills_player,
                blocks_boomerang: h.blocks_boomerang,
            })
            .collect();
        let floor_shapes = def
            .floor_shapes
            .iter()
            .map(|s| Shape::from_def(s, &bounds))
            .collect();
        let wet_floor_shapes = def
            .wet_floor_shapes
            .iter()
            .map(|s| Shape::from_def(s, &bounds))
            .collect();
        let player_spawns = def.player_spawns.into_iter().map(|p| (p.x, p.y)).collect();
        let powerup_spawns = def.powerup_spawns.into_iter().map(|p| (p.x, p.y)).collect();

        Arena {
            id: def.id,
            bounds,
            box_center_wu: def.box_center_wu,
            box_rot_deg: def.box_rot_deg,
            solid_walls,
            breakable_props,
            lethal_hazards,
            floor_shapes,
            wet_floor_shapes,
            player_spawns,
            powerup_spawns,
        }
    }
}
