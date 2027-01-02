#![allow(dead_code)]
use serde::Deserialize;

use crate::geom::{point_in_polygon, point_in_shape, ray_hits_aabb_inv, ray_shape_dist_inv};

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
fn default_orbit_charge_radius() -> f32 {
    5.6961
}
fn default_orbit_shield_radius() -> f32 {
    2.8480
}
fn default_orbit_duration_s() -> f32 {
    1.0
}
fn default_orbit_shield_duration_s() -> f32 {
    2.0
}
fn default_orbiter_launch_speed() -> f32 {
    34.1764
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
    #[serde(default = "default_orbit_charge_radius")]
    pub orbit_charge_radius: f32,
    #[serde(default = "default_orbit_shield_radius")]
    pub orbit_shield_radius: f32,
    #[serde(default = "default_orbit_duration_s")]
    pub orbit_duration_s: f32,
    #[serde(default = "default_orbit_shield_duration_s")]
    pub orbit_shield_duration_s: f32,
    #[serde(default = "default_orbiter_launch_speed")]
    pub orbiter_launch_speed: f32,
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
    /// Player.SpawnIn: RespawnDisc(combatDelayAtStart) -- the real game hands each player their disc
    /// 1.2 s into a round. 0 (the default) starts armed, which mechanics tests and mid-round traces need;
    /// real-game-faithful matches set 1.2 (BoomerangFuEnv(combat_delay_at_start_s=1.2)).
    #[serde(default)]
    pub combat_delay_at_start_s: f32,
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
        #[serde(default)]
        pos_z: Option<f32>,
        #[serde(default)]
        pivot: Option<[f32; 2]>,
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
        #[serde(default)]
        pos_z: Option<f32>,
        #[serde(default)]
        pivot: Option<[f32; 2]>,
    },
    Polygon {
        vertices: Vec<Point2D>,
        /// The convex pieces Box2D collides with (dumped from the game: Unity splits a concave outline
        /// itself and drops slivers). Without them the outline is split here.
        #[serde(default)]
        parts: Option<Vec<Vec<Point2D>>>,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        is_interactive: Option<bool>,
        #[serde(default)]
        is_oob: Option<bool>,
        #[serde(default)]
        pos_z: Option<f32>,
        #[serde(default)]
        pivot: Option<[f32; 2]>,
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
    // LevelMaze-style dynamic geometry (MovingObstacle / Switch / Teleportal), arena pd coords.
    #[serde(default)]
    pub moving_walls: Vec<MovingWallDef>,
    #[serde(default)]
    pub switches: Vec<SwitchDef>,
    #[serde(default)]
    pub teleportals: Vec<TeleportalDef>,
    #[serde(default)]
    pub rotators: Vec<RotatorDef>,
    #[serde(default)]
    pub moving_floors: Vec<MovingFloorDef>,
    #[serde(default)]
    pub falling: Option<FallingDef>,
    #[serde(default)]
    pub path_movers: Vec<PathMoverDef>,
    #[serde(default)]
    pub trap_floors: Vec<TrapFloorDef>,
    #[serde(default)]
    pub turntables: Vec<TurntableDef>,
    /// DestructableObstacleDestroyer: walls that smash whatever crate or pot they lie on.
    #[serde(default)]
    pub crushers: Vec<usize>,
    #[serde(default)]
    pub manholes: Vec<ManholeDef>,
    /// Level.allowPlayersOutOfBounds: the level box doesn't kill until sudden death starts.
    #[serde(default)]
    pub allow_oob: bool,
    /// Level.isCloudLevel: every fall is a cliff fall. None = take the kind from lethal_hazards.
    #[serde(default)]
    pub is_cloud: Option<bool>,
    /// A tilted floor parents the players on it (Actor.cs:1232) and its rotation isn't exactly
    /// normalized, so storing a position in its frame and reading it back stretches it by this much
    /// of itself every tick, away from the arena origin (LevelWheel; floor_shapes[0]).
    #[serde(default)]
    pub parent_creep: f32,
}

/// MovingObstacle with isRotatingObstacle: `solid_walls[wall_index]` spins about (cx, cy).
#[derive(Debug, Clone, Deserialize)]
pub struct RotatorDef {
    pub wall_index: usize,
    pub cx: f32,
    pub cy: f32,
    /// Seconds per turn (rotatingDur).
    pub dur: f32,
    /// rotatingDurations: with 2+ entries a switch steps through them instead of reversing.
    #[serde(default)]
    pub durations: Vec<f32>,
    pub clockwise: bool,
    /// MovingObstacleRollingPin: a script class of its own, so without MovingObstacle's execution
    /// order (-15) it turns at 0, after this tick's discs and players.
    #[serde(default)]
    pub late: bool,
}

/// AutoRotate with colliders on it: walls and teleportals that turn about (x, y) for as long as the level runs.
#[derive(Debug, Clone, Deserialize)]
pub struct TurntableDef {
    pub x: f32,
    pub y: f32,
    /// AutoRotate.angle in the pose the shapes are stored in, which is the one the round starts with.
    pub angle_deg: f32,
    pub deg_per_s: f32,
    pub walls: Vec<usize>,
    pub portals: Vec<usize>,
}

/// A wall that keeps going by itself: a tram or cart along `path` (MovingObstacleBezier, MovingObstacleCycling), or the bull.
#[derive(Debug, Clone, Deserialize)]
pub struct PathMoverDef {
    pub wall_index: usize,
    /// The pose the wall's shape is stored in.
    pub x: f32,
    pub y: f32,
    pub rot_deg: f32,
    /// bouncePlayer: throws players out of its way.
    #[serde(default)]
    pub bounce: bool,
    /// [x, y, degrees] at equal steps of the lap.
    #[serde(default)]
    pub path: Vec<[f32; 3]>,
    #[serde(default = "one")]
    pub lap_s: f32,
    /// How far along it was when the round started.
    #[serde(default)]
    pub at_dump: f32,
    #[serde(default)]
    pub bull: Option<BullDef>,
}
fn one() -> f32 {
    1.0
}

/// MovingObstacleBull: wanders about (x, y), never looking further out than `radius`.
#[derive(Debug, Clone, Deserialize)]
pub struct BullDef {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub speed: f32,
    pub turning_speed: f32,
    pub speed_up_rate: f32,
    pub look_ahead: f32,
    pub interval: f32,
    pub smooth: f32,
    pub curve: Vec<[f32; 4]>,
}

/// TrapFloor: `floor_shapes[floor]` drops away a while after somebody steps on it, and comes back.
#[derive(Debug, Clone, Deserialize)]
pub struct TrapFloorDef {
    pub floor: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManholeDef {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

/// MovingFloorReactive: stands still until a switch sends it to its next stop.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct ReactiveDef {
    pub pre_move_dur: f32,
    pub is_spring: bool,
    pub spring_pause_dur: f32,
    pub spring_wind_back_dur: f32,
}

/// MovingFloor: colliders that travel (and turn) through `stops`, carrying whoever stands on them.
#[derive(Debug, Clone, Deserialize)]
pub struct MovingFloorDef {
    pub floors: Vec<usize>,
    #[serde(default)]
    pub walls: Vec<usize>,
    #[serde(default)]
    pub props: Vec<usize>,
    #[serde(default)]
    pub wet: Vec<usize>,
    /// Teleportals mounted on it.
    #[serde(default)]
    pub portals: Vec<usize>,
    /// Switches mounted on it.
    #[serde(default)]
    pub switches: Vec<usize>,
    /// The pose the shapes above are stored in, which is the pose the level loads with.
    pub x: f32,
    pub y: f32,
    pub rot_deg: f32,
    /// positionRotations as [x, y, degrees].
    pub stops: Vec<[f32; 3]>,
    /// Direction (degrees, arena frame) of the parent's x axis: some paths ease x and y separately.
    #[serde(default)]
    pub axis_deg: f32,
    pub use_rotations: bool,
    #[serde(default)]
    pub counter_clockwise: bool,
    pub movement: FloorMovement,
    pub dur_min: f32,
    pub dur_max: f32,
    #[serde(default)]
    pub skip_last: bool,
    #[serde(default)]
    pub reactive: Option<ReactiveDef>,
    /// MovingFloorAnimationCurve.rotationCurve: how far it has turned, over the trip.
    #[serde(default)]
    pub rot_curve: Vec<[f32; 4]>,
    /// Player spawn points that ride this floor.
    #[serde(default)]
    pub spawns: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloorMovement {
    Linear,
    Circular,
    Eased,
    Supercircular,
    Easedsoft,
}

/// Level.isFallingApart: the tiles drop one by one, farthest from a random point first.
#[derive(Debug, Clone, Deserialize)]
pub struct FallingDef {
    /// fallingApartDuration: seconds between tiles.
    pub interval: f32,
    /// Level.box size.
    pub r#box: [f32; 2],
    pub tiles: Vec<FallingTileDef>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FallingTileDef {
    pub floors: Vec<usize>,
    #[serde(default)]
    pub walls: Vec<usize>,
    #[serde(default)]
    pub props: Vec<usize>,
    pub x: f32,
    pub y: f32,
}

/// MovingObstacle (non-rotating): `solid_walls[wall_index]` slides between `positions`
/// (its centre) when a Switch toggles it.
#[derive(Debug, Clone, Deserialize)]
pub struct MovingWallDef {
    pub wall_index: usize,
    pub positions: Vec<Point2D>,
    #[serde(default = "default_move_dur")]
    pub move_dur: f32,
    #[serde(default = "default_move_dur")]
    pub pre_move_dur: f32,
    /// isSpring: once at stop 1 it waits spring_pause_dur, then returns over spring_wind_back_dur.
    #[serde(default)]
    pub is_spring: bool,
    #[serde(default)]
    pub spring_pause_dur: f32,
    #[serde(default)]
    pub spring_wind_back_dur: f32,
    /// randomizedStart: half the rounds start with it at stop 1.
    #[serde(default)]
    pub random_start: bool,
}
fn default_move_dur() -> f32 {
    0.2
}

/// Switch: trigger box; toggles `targets` (indices into moving_walls). `up` = transform.up.
#[derive(Debug, Clone, Deserialize)]
pub struct SwitchDef {
    pub x: f32,
    pub y: f32,
    pub up_x: f32,
    pub up_y: f32,
    pub shape: ShapeDef,
    #[serde(default = "default_switch_cd")]
    pub cooldown: f32,
    pub targets: Vec<usize>,
    /// Transform z (wu): the flip bounce is computed from a 3D direction. Maze's is 0.75.
    #[serde(default = "default_switch_z")]
    pub z: f32,
    /// Indices into rotators.
    #[serde(default)]
    pub rot_targets: Vec<usize>,
    /// Indices into moving_floors.
    #[serde(default)]
    pub floor_targets: Vec<usize>,
    #[serde(default)]
    pub one_shot: bool,
}
fn default_switch_z() -> f32 {
    0.75
}
fn default_switch_cd() -> f32 {
    0.5
}

/// Teleportal: entering `shape` moves you to exit_pos + exit_up * (your radius + exit_thickness).
#[derive(Debug, Clone, Deserialize)]
pub struct TeleportalDef {
    pub shape: ShapeDef,
    pub exit_x: f32,
    pub exit_y: f32,
    pub exit_up_x: f32,
    pub exit_up_y: f32,
    pub exit_thickness: f32,
    /// Index of the portal this leads to.
    #[serde(default)]
    pub exit: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct MovingWall {
    pub wall_index: usize,
    pub positions: Vec<(f32, f32)>,
    pub move_dur: f32,
    pub pre_move_dur: f32,
    pub is_spring: bool,
    pub spring_pause_dur: f32,
    pub spring_wind_back_dur: f32,
    pub random_start: bool,
}

#[derive(Debug, Clone)]
pub struct SwitchZone {
    pub x: f32,
    pub y: f32,
    pub up: (f32, f32),
    pub shape: Shape,
    pub cooldown: f32,
    pub targets: Vec<usize>,
    pub z: f32,
    pub rot_targets: Vec<usize>,
    pub floor_targets: Vec<usize>,
    pub one_shot: bool,
}

/// The untouched shapes of everything that moves other than by sliding, to pose from each tick.
#[derive(Debug, Clone, Default)]
pub struct MoverBase {
    pub paths: Vec<Shape>,
    pub rotators: Vec<Shape>,
    pub floors: Vec<Shape>,
    pub walls: Vec<Shape>,
    pub props: Vec<Shape>,
    pub wet: Vec<Shape>,
}

#[derive(Debug, Clone)]
pub struct Teleportal {
    pub shape: Shape,
    pub exit: (f32, f32),
    pub exit_up: (f32, f32),
    pub exit_thickness: f32,
    pub exit_index: Option<usize>,
}

impl Aabb {
    pub fn union(self, o: Aabb) -> Aabb {
        Aabb { min_x: self.min_x.min(o.min_x), max_x: self.max_x.max(o.max_x), min_y: self.min_y.min(o.min_y), max_y: self.max_y.max(o.max_y) }
    }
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
    /// Unity world-space Z coordinate of the collider's Transform (wu; default 0.0).
    pub pos_z: f32,
    /// The object's own position when its collider is offset from it (fences: up to 3 wu).
    pub pivot: Option<(f32, f32)>,
    /// A concave polygon cut into convex pieces (empty otherwise): Box2D only has convex shapes, so
    /// Unity casts against a PolygonCollider2D piece by piece, and touching one doesn't hide another.
    pub parts: Vec<Shape>,
}

impl Shape {
    /// transform.position of the object this collider belongs to.
    pub fn position(&self) -> (f32, f32) {
        self.pivot.unwrap_or_else(|| {
            let (x, y, _) = self.center_and_radius();
            (x, y)
        })
    }

    fn convex_part(&self, vertices: Vec<(f32, f32)>) -> Shape {
        let n = vertices.len() as f32;
        let (cx, cy) = (vertices.iter().map(|v| v.0).sum::<f32>() / n, vertices.iter().map(|v| v.1).sum::<f32>() / n);
        let mut a = Aabb { min_x: f32::MAX, max_x: f32::MIN, min_y: f32::MAX, max_y: f32::MIN };
        let mut bounding_radius = 0.0f32;
        for v in &vertices {
            a.min_x = a.min_x.min(v.0);
            a.max_x = a.max_x.max(v.0);
            a.min_y = a.min_y.min(v.1);
            a.max_y = a.max_y.max(v.1);
            bounding_radius = bounding_radius.max((v.0 - cx).hypot(v.1 - cy));
        }
        Shape { kind: ShapeKind::Polygon { vertices, cx, cy, bounding_radius }, aabb: a, parts: Vec::new(), ..*self }
    }

    /// This shape after its pivot (px, py) moves to (x, y) and it turns by (cos, sin) about it.
    pub fn posed(&self, px: f32, py: f32, x: f32, y: f32, cos: f32, sin: f32) -> Shape {
        let tf = |ax: f32, ay: f32| {
            let (dx, dy) = (ax - px, ay - py);
            (x + dx * cos - dy * sin, y + dx * sin + dy * cos)
        };
        let mut out = self.clone();
        out.pivot = self.pivot.map(|(x, y)| tf(x, y));
        out.parts = self.parts.iter().map(|p| p.posed(px, py, x, y, cos, sin)).collect();
        match &mut out.kind {
            ShapeKind::Obb { cx, cy, half_w, half_h, cos_a, sin_a } => {
                (*cx, *cy) = tf(*cx, *cy);
                (*cos_a, *sin_a) = (*cos_a * cos - *sin_a * sin, *sin_a * cos + *cos_a * sin);
                let ex = *half_w * cos_a.abs() + *half_h * sin_a.abs();
                let ey = *half_w * sin_a.abs() + *half_h * cos_a.abs();
                out.aabb = Aabb { min_x: *cx - ex, max_x: *cx + ex, min_y: *cy - ey, max_y: *cy + ey };
            }
            ShapeKind::Circle { cx, cy, radius } => {
                (*cx, *cy) = tf(*cx, *cy);
                out.aabb = Aabb { min_x: *cx - *radius, max_x: *cx + *radius, min_y: *cy - *radius, max_y: *cy + *radius };
            }
            ShapeKind::Polygon { vertices, cx, cy, .. } => {
                (*cx, *cy) = tf(*cx, *cy);
                let mut a = Aabb { min_x: f32::MAX, max_x: f32::MIN, min_y: f32::MAX, max_y: f32::MIN };
                for v in vertices.iter_mut() {
                    *v = tf(v.0, v.1);
                    a.min_x = a.min_x.min(v.0);
                    a.max_x = a.max_x.max(v.0);
                    a.min_y = a.min_y.min(v.1);
                    a.max_y = a.max_y.max(v.1);
                }
                out.aabb = a;
            }
        }
        out
    }

    /// Take the shape out of play (a fallen floor tile and what stood on it).
    pub fn remove(&mut self) {
        const FAR: f32 = 1.0e6;
        let a = self.aabb;
        *self = self.posed(a.min_x, a.min_y, FAR, FAR, 1.0, 0.0);
    }

    /// Move an OBB/circle so its centre is at (cx, cy), shifting the AABB with it.
    pub fn set_center(&mut self, nx: f32, ny: f32) {
        let (dx, dy) = match &mut self.kind {
            ShapeKind::Obb { cx, cy, .. } | ShapeKind::Circle { cx, cy, .. } => {
                let d = (nx - *cx, ny - *cy);
                *cx = nx;
                *cy = ny;
                d
            }
            _ => return,
        };
        self.aabb.min_x += dx;
        self.aabb.max_x += dx;
        self.aabb.min_y += dy;
        self.aabb.max_y += dy;
    }

    pub fn center(&self) -> Option<(f32, f32)> {
        match &self.kind {
            ShapeKind::Obb { cx, cy, .. } | ShapeKind::Circle { cx, cy, .. } => Some((*cx, *cy)),
            _ => None,
        }
    }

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
                pos_z,
                pivot,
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
                    pos_z: pos_z.unwrap_or(0.0),
                    pivot: pivot.map(|p| (p[0], p[1])),
                    parts: Vec::new(),
                }
            }
            ShapeDef::Circle {
                cx,
                cy,
                radius,
                tag,
                is_interactive,
                is_oob,
                pos_z,
                pivot,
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
                    pos_z: pos_z.unwrap_or(0.0),
                    pivot: pivot.map(|p| (p[0], p[1])),
                    parts: Vec::new(),
                }
            }
            ShapeDef::Polygon {
                vertices,
                parts,
                tag,
                is_interactive,
                is_oob,
                pos_z,
                pivot,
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
                let given = parts.as_ref().map(|ps| ps.iter().map(|p| p.iter().map(|q| (q.x, q.y)).collect()).collect::<Vec<Vec<_>>>());
                let exact = given.is_some();
                let pieces = given.unwrap_or_else(|| crate::geom::convex_pieces(&verts));
                let whole = Shape {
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
                    pos_z: pos_z.unwrap_or(0.0),
                    pivot: pivot.map(|p| (p[0], p[1])),
                    parts: Vec::new(),
                };
                if pieces.len() < 2 && !exact {
                    return whole;
                }
                let parts = pieces.into_iter().map(|v| whole.convex_part(v)).collect();
                Shape { parts, ..whole }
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

/// Per-ray "already tested" bitset over shape indices (stack only; disabled above 256 shapes).
struct DedupBits {
    bits: [u64; 4],
    enabled: bool,
}

impl DedupBits {
    #[inline]
    fn new(n: usize) -> Self {
        Self { bits: [0; 4], enabled: n <= 256 }
    }

    /// True the first time `i` is seen (always true when disabled).
    #[inline]
    fn first_visit(&mut self, i: usize) -> bool {
        if !self.enabled {
            return true;
        }
        let (w, m) = (i >> 6, 1u64 << (i & 63));
        let fresh = self.bits[w] & m == 0;
        self.bits[w] |= m;
        fresh
    }
}

/// A polygon solid wall (`is_prop == false`) or movement-blocking breakable prop.
#[derive(Debug, Clone, Copy)]
pub struct PolyRef {
    pub idx: u16,
    pub is_prop: bool,
}

/// One polygon edge `(ax, ay) -> (bx, by)`, vertices copied verbatim from the shape so the
/// per-edge ray math is bit-identical to `ray_shape_dist_inv`'s polygon branch.
#[derive(Debug, Clone, Copy)]
pub struct PolyEdge {
    pub ax: f32,
    pub ay: f32,
    pub bx: f32,
    pub by: f32,
    pub owner: PolyRef,
}

#[derive(Debug, Clone)]
pub struct SpatialGrid {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,

    // Coarse 2.0 pd uniform grid indexing solid_walls and movement-blocking breakable_props (CSR)
    pub cell_size: f32,
    pub inv_cell_size: f32,
    pub nx: usize,
    pub ny: usize,
    pub wall_offsets: Vec<u32>,
    pub wall_indices: Vec<u16>,
    pub prop_offsets: Vec<u32>,
    pub prop_indices: Vec<u16>,

    // Polygon walls/props that never move are kept out of the buckets above. Their edges are bucketed instead
    // (CSR into `poly_edges`), and each polygon is listed in the cells its AABB covers for the
    // "ray origin inside polygon" test. A big perimeter polygon otherwise lands in nearly every
    // cell and costs a full point-in-polygon plus all-edges test per ray.
    pub poly_edges: Vec<PolyEdge>,
    pub edge_offsets: Vec<u32>,
    pub edge_indices: Vec<u32>,
    pub poly_offsets: Vec<u32>,
    pub poly_indices: Vec<PolyRef>,

    // Fine 0.5 pd uniform grid marking `!is_point_on_floor` hazard cells (matching falling physics)
    pub haz_cell_size: f32,
    pub haz_inv_cell_size: f32,
    pub haz_nx: usize,
    pub haz_ny: usize,
    pub haz_cells: Vec<u8>,
    pub has_any_hazard: bool,
}

impl SpatialGrid {
    pub const WALL_CELL_SIZE: f32 = 2.0;
    pub const HAZ_CELL_SIZE: f32 = 0.5;

    /// Re-mark the hazard cells inside `area` after floors moved or fell.
    pub fn refresh_hazard(&mut self, area: Aabb, floor_shapes: &[Shape]) {
        let s = self.haz_inv_cell_size;
        let ix = |v: f32| (((v - self.min_x) * s).floor() as isize).clamp(0, self.haz_nx as isize - 1) as usize;
        let iy = |v: f32| (((v - self.min_y) * s).floor() as isize).clamp(0, self.haz_ny as isize - 1) as usize;
        let (x0, x1, y0, y1) = (ix(area.min_x), ix(area.max_x), iy(area.min_y), iy(area.max_y));
        let near: Vec<&Shape> = floor_shapes
            .iter()
            .filter(|f| {
                let a = f.aabb;
                a.max_x >= area.min_x - 1.0 && a.min_x <= area.max_x + 1.0 && a.max_y >= area.min_y - 1.0 && a.min_y <= area.max_y + 1.0
            })
            .collect();
        for cy in y0..=y1 {
            let py = self.min_y + (cy as f32 + 0.5) * self.haz_cell_size;
            for cx in x0..=x1 {
                let px = self.min_x + (cx as f32 + 0.5) * self.haz_cell_size;
                self.haz_cells[cy * self.haz_nx + cx] = !near.iter().any(|f| point_in_shape(px, py, f)) as u8;
            }
        }
        self.has_any_hazard = true;
    }

    /// `moves_wall` / `moves_prop`: shapes the match can move. They keep the plain buckets, which read the live shape.
    pub fn build(
        bounds: &Bounds,
        solid_walls: &[Shape],
        breakable_props: &[BreakableProp],
        moves_wall: &[bool],
        moves_prop: &[bool],
        floor_shapes: &[Shape],
        lethal_hazards: &[LethalHazard],
    ) -> Self {
        let min_x = bounds.min_x;
        let min_y = bounds.min_y;
        let max_x = bounds.max_x;
        let max_y = bounds.max_y;

        let cell_size = Self::WALL_CELL_SIZE;
        let inv_cell_size = 1.0 / cell_size;
        let nx = ((max_x - min_x) * inv_cell_size).ceil().max(1.0) as usize;
        let ny = ((max_y - min_y) * inv_cell_size).ceil().max(1.0) as usize;
        let n_cells = nx * ny;
        let eps = 1e-3f32;

        // Build CSR index for solid walls
        let mut wall_buckets: Vec<Vec<u16>> = vec![Vec::new(); n_cells];
        let mut poly_buckets: Vec<Vec<PolyRef>> = vec![Vec::new(); n_cells];
        let mut edge_buckets: Vec<Vec<u32>> = vec![Vec::new(); n_cells];
        let mut poly_edges: Vec<PolyEdge> = Vec::new();
        let cell_range = |lo: f32, hi: f32, origin: f32, n: usize| -> (usize, usize) {
            let c0 = (((lo - eps - origin) * inv_cell_size).floor() as isize).clamp(0, n as isize - 1);
            let c1 = (((hi + eps - origin) * inv_cell_size).floor() as isize).clamp(0, n as isize - 1);
            (c0 as usize, c1 as usize)
        };
        let mut add_polygon = |shape: &Shape, owner: PolyRef,
                               poly_buckets: &mut Vec<Vec<PolyRef>>,
                               edge_buckets: &mut Vec<Vec<u32>>| {
            let ShapeKind::Polygon { vertices, .. } = &shape.kind else { unreachable!() };
            let n = vertices.len();
            if n < 3 {
                return; // ray_shape_dist_inv never hits a degenerate polygon
            }
            let a = shape.aabb;
            let (cx0, cx1) = cell_range(a.min_x, a.max_x, min_x, nx);
            let (cy0, cy1) = cell_range(a.min_y, a.max_y, min_y, ny);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    poly_buckets[cy * nx + cx].push(owner);
                }
            }
            for i in 0..n {
                let (ax, ay) = vertices[i];
                let (bx, by) = vertices[(i + 1) % n];
                let ei = poly_edges.len() as u32;
                poly_edges.push(PolyEdge { ax, ay, bx, by, owner });
                let (cx0, cx1) = cell_range(ax.min(bx), ax.max(bx), min_x, nx);
                let (cy0, cy1) = cell_range(ay.min(by), ay.max(by), min_y, ny);
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        edge_buckets[cy * nx + cx].push(ei);
                    }
                }
            }
        };
        for (wi, wall) in solid_walls.iter().enumerate() {
            let a = wall.aabb;
            if a.max_x + eps < min_x
                || a.min_x - eps > max_x
                || a.max_y + eps < min_y
                || a.min_y - eps > max_y
            {
                continue;
            }
            if matches!(wall.kind, ShapeKind::Polygon { .. }) && !moves_wall[wi] {
                let owner = PolyRef { idx: wi as u16, is_prop: false };
                add_polygon(wall, owner, &mut poly_buckets, &mut edge_buckets);
                continue;
            }
            let cx0 = (((a.min_x - eps - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let cx1 = (((a.max_x + eps - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let cy0 = (((a.min_y - eps - min_y) * inv_cell_size).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            let cy1 = (((a.max_y + eps - min_y) * inv_cell_size).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            for cy in cy0..=cy1 {
                let row = cy * nx;
                for cx in cx0..=cx1 {
                    wall_buckets[row + cx].push(wi as u16);
                }
            }
        }
        let mut wall_offsets = Vec::with_capacity(n_cells + 1);
        let total_w: usize = wall_buckets.iter().map(|b| b.len()).sum();
        let mut wall_indices = Vec::with_capacity(total_w);
        wall_offsets.push(0);
        for b in &wall_buckets {
            wall_indices.extend_from_slice(b);
            wall_offsets.push(wall_indices.len() as u32);
        }

        // Build CSR index for movement-blocking breakable props
        let mut prop_buckets: Vec<Vec<u16>> = vec![Vec::new(); n_cells];
        for (pi, prop) in breakable_props.iter().enumerate() {
            if !prop.blocks_movement {
                continue;
            }
            let a = prop.shape.aabb;
            if a.max_x + eps < min_x
                || a.min_x - eps > max_x
                || a.max_y + eps < min_y
                || a.min_y - eps > max_y
            {
                continue;
            }
            if matches!(prop.shape.kind, ShapeKind::Polygon { .. }) && !moves_prop[pi] {
                let owner = PolyRef { idx: pi as u16, is_prop: true };
                add_polygon(&prop.shape, owner, &mut poly_buckets, &mut edge_buckets);
                continue;
            }
            let cx0 = (((a.min_x - eps - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let cx1 = (((a.max_x + eps - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let cy0 = (((a.min_y - eps - min_y) * inv_cell_size).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            let cy1 = (((a.max_y + eps - min_y) * inv_cell_size).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            for cy in cy0..=cy1 {
                let row = cy * nx;
                for cx in cx0..=cx1 {
                    prop_buckets[row + cx].push(pi as u16);
                }
            }
        }
        let mut prop_offsets = Vec::with_capacity(n_cells + 1);
        let total_p: usize = prop_buckets.iter().map(|b| b.len()).sum();
        let mut prop_indices = Vec::with_capacity(total_p);
        prop_offsets.push(0);
        for b in &prop_buckets {
            prop_indices.extend_from_slice(b);
            prop_offsets.push(prop_indices.len() as u32);
        }

        let mut edge_offsets = Vec::with_capacity(n_cells + 1);
        let mut edge_indices = Vec::new();
        edge_offsets.push(0);
        for b in &edge_buckets {
            edge_indices.extend_from_slice(b);
            edge_offsets.push(edge_indices.len() as u32);
        }
        let mut poly_offsets = Vec::with_capacity(n_cells + 1);
        let mut poly_indices = Vec::new();
        poly_offsets.push(0);
        for b in &poly_buckets {
            poly_indices.extend_from_slice(b);
            poly_offsets.push(poly_indices.len() as u32);
        }

        // Build fine 0.5 pd hazard grid matching `is_point_on_floor` falling physics
        let haz_cell_size = Self::HAZ_CELL_SIZE;
        let haz_inv_cell_size = 1.0 / haz_cell_size;
        let haz_nx = ((max_x - min_x) * haz_inv_cell_size).ceil().max(1.0) as usize;
        let haz_ny = ((max_y - min_y) * haz_inv_cell_size).ceil().max(1.0) as usize;
        let haz_n_cells = haz_nx * haz_ny;
        let mut haz_cells: Vec<u8>;

        if !floor_shapes.is_empty() {
            haz_cells = vec![1u8; haz_n_cells];
            for floor in floor_shapes {
                let a = floor.aabb;
                if a.max_x < min_x || a.min_x > max_x || a.max_y < min_y || a.min_y > max_y {
                    continue;
                }
                let cx0 = (((a.min_x - min_x) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_nx as isize - 1) as usize;
                let cx1 = (((a.max_x - min_x) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_nx as isize - 1) as usize;
                let cy0 = (((a.min_y - min_y) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_ny as isize - 1) as usize;
                let cy1 = (((a.max_y - min_y) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_ny as isize - 1) as usize;
                for cy in cy0..=cy1 {
                    let py = min_y + (cy as f32 + 0.5) * haz_cell_size;
                    let row = cy * haz_nx;
                    for cx in cx0..=cx1 {
                        if haz_cells[row + cx] == 0 {
                            continue;
                        }
                        let px = min_x + (cx as f32 + 0.5) * haz_cell_size;
                        if point_in_shape(px, py, floor) {
                            haz_cells[row + cx] = 0;
                        }
                    }
                }
            }
        } else {
            haz_cells = vec![0u8; haz_n_cells];
            for haz in lethal_hazards {
                if !haz.kills_player {
                    continue;
                }
                let a = haz.shape.aabb;
                if a.max_x < min_x || a.min_x > max_x || a.max_y < min_y || a.min_y > max_y {
                    continue;
                }
                let cx0 = (((a.min_x - min_x) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_nx as isize - 1) as usize;
                let cx1 = (((a.max_x - min_x) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_nx as isize - 1) as usize;
                let cy0 = (((a.min_y - min_y) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_ny as isize - 1) as usize;
                let cy1 = (((a.max_y - min_y) * haz_inv_cell_size).floor() as isize)
                    .clamp(0, haz_ny as isize - 1) as usize;
                for cy in cy0..=cy1 {
                    let py = min_y + (cy as f32 + 0.5) * haz_cell_size;
                    let row = cy * haz_nx;
                    for cx in cx0..=cx1 {
                        if haz_cells[row + cx] != 0 {
                            continue;
                        }
                        let px = min_x + (cx as f32 + 0.5) * haz_cell_size;
                        if point_in_shape(px, py, &haz.shape) {
                            haz_cells[row + cx] = 1;
                        }
                    }
                }
            }
        }

        let has_any_hazard = haz_cells.iter().any(|&v| v != 0);

        Self {
            min_x,
            min_y,
            max_x,
            max_y,
            cell_size,
            inv_cell_size,
            nx,
            ny,
            wall_offsets,
            wall_indices,
            prop_offsets,
            prop_indices,
            poly_edges,
            edge_offsets,
            edge_indices,
            poly_offsets,
            poly_indices,
            haz_cell_size,
            haz_inv_cell_size,
            haz_nx,
            haz_ny,
            haz_cells,
            has_any_hazard,
        }
    }

    /// True when (ox, oy) is inside the grid and inside a polygon wall or unbroken polygon prop
    /// that never moves, i.e. every wall ray from there has distance 0. Depends only on the origin, so callers
    /// casting many rays from one point compute it once.
    pub fn origin_in_polygon(
        &self,
        ox: f32,
        oy: f32,
        solid_walls: &[Shape],
        breakable_props: &[BreakableProp],
        prop_broken: &[bool],
    ) -> bool {
        if ox < self.min_x || ox > self.max_x || oy < self.min_y || oy > self.max_y {
            return false; // raycast takes the brute-force path there
        }
        let cx = (((ox - self.min_x) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let cy = (((oy - self.min_y) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let cell = cy * self.nx + cx;
        let (p0, p1) = (self.poly_offsets[cell] as usize, self.poly_offsets[cell + 1] as usize);
        self.poly_indices[p0..p1].iter().any(|r| {
            let shape = if r.is_prop {
                if prop_broken[r.idx as usize] {
                    return false;
                }
                &breakable_props[r.idx as usize].shape
            } else {
                &solid_walls[r.idx as usize]
            };
            let a = shape.aabb;
            let ShapeKind::Polygon { vertices, .. } = &shape.kind else { return false };
            ox >= a.min_x && ox <= a.max_x && oy >= a.min_y && oy <= a.max_y
                && point_in_polygon(ox, oy, vertices)
        })
    }

    /// Exact wall + unbroken-prop raycast accelerated by 2D DDA over the coarse uniform grid.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_wall_and_props(
        &self,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        inv_dx: f32,
        inv_dy: f32,
        wall_d: f32,
        solid_walls: &[Shape],
        breakable_props: &[BreakableProp],
        prop_broken: &[bool],
    ) -> f32 {
        let inside = self.origin_in_polygon(ox, oy, solid_walls, breakable_props, prop_broken);
        self.raycast_wall_and_props_from(
            ox, oy, dx, dy, inv_dx, inv_dy, wall_d, solid_walls, breakable_props, prop_broken,
            inside,
        )
    }

    /// `raycast_wall_and_props` with `origin_in_polygon` precomputed by the caller.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_wall_and_props_from(
        &self,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        inv_dx: f32,
        inv_dy: f32,
        mut wall_d: f32,
        solid_walls: &[Shape],
        breakable_props: &[BreakableProp],
        prop_broken: &[bool],
        origin_in_polygon: bool,
    ) -> f32 {
        // Fallback to direct scan if origin is momentarily outside arena bounds (OOB window)
        if ox < self.min_x || ox > self.max_x || oy < self.min_y || oy > self.max_y {
            for wall in solid_walls {
                if let Some(t) = ray_shape_dist_inv(ox, oy, dx, dy, inv_dx, inv_dy, wall_d, wall) {
                    if t < wall_d {
                        wall_d = t;
                    }
                }
            }
            for (pi, prop) in breakable_props.iter().enumerate() {
                if prop_broken[pi] || !prop.blocks_movement {
                    continue;
                }
                if let Some(t) =
                    ray_shape_dist_inv(ox, oy, dx, dy, inv_dx, inv_dy, wall_d, &prop.shape)
                {
                    if t < wall_d {
                        wall_d = t;
                    }
                }
            }
            return wall_d;
        }
        // Inside a polygon, its ray test returns Some(0.0), so the minimum is 0 (unless the
        // bounds distance already is <= 0, when the DDA loop would exit at once).
        if origin_in_polygon && wall_d > 0.0 {
            return 0.0;
        }

        let mut cx = (((ox - self.min_x) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.nx as isize - 1);
        let mut cy = (((oy - self.min_y) * self.inv_cell_size).floor() as isize)
            .clamp(0, self.ny as isize - 1);

        let (step_x, mut t_max_x, t_delta_x) = if dx > 1e-8 {
            let next_x = self.min_x + (cx + 1) as f32 * self.cell_size;
            (1isize, ((next_x - ox) * inv_dx).max(0.0), self.cell_size * inv_dx)
        } else if dx < -1e-8 {
            let next_x = self.min_x + cx as f32 * self.cell_size;
            (-1isize, ((next_x - ox) * inv_dx).max(0.0), -self.cell_size * inv_dx)
        } else {
            (0isize, f32::INFINITY, f32::INFINITY)
        };

        let (step_y, mut t_max_y, t_delta_y) = if dy > 1e-8 {
            let next_y = self.min_y + (cy + 1) as f32 * self.cell_size;
            (1isize, ((next_y - oy) * inv_dy).max(0.0), self.cell_size * inv_dy)
        } else if dy < -1e-8 {
            let next_y = self.min_y + cy as f32 * self.cell_size;
            (-1isize, ((next_y - oy) * inv_dy).max(0.0), -self.cell_size * inv_dy)
        } else {
            (0isize, f32::INFINITY, f32::INFINITY)
        };

        let mut t_cur = 0.0f32;
        let nx_i = self.nx as isize;
        let ny_i = self.ny as isize;

        // A shape spanning several cells is listed in each of them. Testing it again can't lower `wall_d` (the
        // result does not depend on the cell, and a smaller `max_dist` only filters), so skip repeats.
        let mut seen_w = DedupBits::new(solid_walls.len());
        let mut seen_p = DedupBits::new(breakable_props.len());

        loop {
            if t_cur >= wall_d {
                break;
            }
            let cell = (cy as usize) * self.nx + (cx as usize);
            let w0 = self.wall_offsets[cell] as usize;
            let w1 = self.wall_offsets[cell + 1] as usize;
            for &wi in &self.wall_indices[w0..w1] {
                if !seen_w.first_visit(wi as usize) {
                    continue;
                }
                if let Some(t) = ray_shape_dist_inv(
                    ox,
                    oy,
                    dx,
                    dy,
                    inv_dx,
                    inv_dy,
                    wall_d,
                    &solid_walls[wi as usize],
                ) {
                    if t < wall_d {
                        wall_d = t;
                    }
                }
            }
            let p0 = self.prop_offsets[cell] as usize;
            let p1 = self.prop_offsets[cell + 1] as usize;
            for &pi in &self.prop_indices[p0..p1] {
                let pi = pi as usize;
                if prop_broken[pi] || !seen_p.first_visit(pi) {
                    continue;
                }
                if let Some(t) = ray_shape_dist_inv(
                    ox,
                    oy,
                    dx,
                    dy,
                    inv_dx,
                    inv_dy,
                    wall_d,
                    &breakable_props[pi].shape,
                ) {
                    if t < wall_d {
                        wall_d = t;
                    }
                }
            }
            // Polygon edges: same arithmetic as ray_shape_dist_inv's polygon branch (including
            // its whole-shape AABB cull); the polygon's result is the min over its edges, and
            // re-testing an edge from another cell repeats an identical value.
            let e0 = self.edge_offsets[cell] as usize;
            let e1 = self.edge_offsets[cell + 1] as usize;
            for &ei in &self.edge_indices[e0..e1] {
                let e = &self.poly_edges[ei as usize];
                let shape = if e.owner.is_prop {
                    if prop_broken[e.owner.idx as usize] {
                        continue;
                    }
                    &breakable_props[e.owner.idx as usize].shape
                } else {
                    &solid_walls[e.owner.idx as usize]
                };
                let ex = e.bx - e.ax;
                let ey = e.by - e.ay;
                let denom = dx * ey - dy * ex;
                if denom.abs() < 1e-8 {
                    continue;
                }
                let qpx = e.ax - ox;
                let qpy = e.ay - oy;
                let inv_denom = 1.0 / denom;
                let t = (qpx * ey - qpy * ex) * inv_denom;
                if t < 0.0 || t >= wall_d {
                    continue;
                }
                let u = (qpx * dy - qpy * dx) * inv_denom;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                if !ray_hits_aabb_inv(ox, oy, dx, dy, inv_dx, inv_dy, wall_d, shape.aabb) {
                    continue;
                }
                wall_d = t;
            }

            if t_max_x < t_max_y {
                t_cur = t_max_x;
                t_max_x += t_delta_x;
                cx += step_x;
                if cx < 0 || cx >= nx_i {
                    break;
                }
            } else {
                t_cur = t_max_y;
                t_max_y += t_delta_y;
                cy += step_y;
                if cy < 0 || cy >= ny_i {
                    break;
                }
            }
        }
        wall_d
    }

    /// Fast 2D DDA hazard raycast over the precomputed 0.5 pd `!on_floor` grid.
    /// Returns entry distance to first hazard cell, or `max_dist` if none hit within bounds.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_hazard(
        &self,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        inv_dx: f32,
        inv_dy: f32,
        max_dist: f32,
    ) -> f32 {
        if !self.has_any_hazard {
            return max_dist;
        }
        if ox < self.min_x || ox > self.max_x || oy < self.min_y || oy > self.max_y {
            return 0.0;
        }

        let mut cx = (((ox - self.min_x) * self.haz_inv_cell_size).floor() as isize)
            .clamp(0, self.haz_nx as isize - 1);
        let mut cy = (((oy - self.min_y) * self.haz_inv_cell_size).floor() as isize)
            .clamp(0, self.haz_ny as isize - 1);

        let (step_x, mut t_max_x, t_delta_x) = if dx > 1e-8 {
            let next_x = self.min_x + (cx + 1) as f32 * self.haz_cell_size;
            (1isize, ((next_x - ox) * inv_dx).max(0.0), self.haz_cell_size * inv_dx)
        } else if dx < -1e-8 {
            let next_x = self.min_x + cx as f32 * self.haz_cell_size;
            (-1isize, ((next_x - ox) * inv_dx).max(0.0), -self.haz_cell_size * inv_dx)
        } else {
            (0isize, f32::INFINITY, f32::INFINITY)
        };

        let (step_y, mut t_max_y, t_delta_y) = if dy > 1e-8 {
            let next_y = self.min_y + (cy + 1) as f32 * self.haz_cell_size;
            (1isize, ((next_y - oy) * inv_dy).max(0.0), self.haz_cell_size * inv_dy)
        } else if dy < -1e-8 {
            let next_y = self.min_y + cy as f32 * self.haz_cell_size;
            (-1isize, ((next_y - oy) * inv_dy).max(0.0), -self.haz_cell_size * inv_dy)
        } else {
            (0isize, f32::INFINITY, f32::INFINITY)
        };

        let mut t_cur = 0.0f32;
        let nx_i = self.haz_nx as isize;
        let ny_i = self.haz_ny as isize;

        loop {
            if t_cur >= max_dist {
                return max_dist;
            }
            if self.haz_cells[(cy as usize) * self.haz_nx + (cx as usize)] != 0 {
                return t_cur;
            }
            if t_max_x < t_max_y {
                t_cur = t_max_x;
                t_max_x += t_delta_x;
                cx += step_x;
                if cx < 0 || cx >= nx_i {
                    return max_dist;
                }
            } else {
                t_cur = t_max_y;
                t_max_y += t_delta_y;
                cy += step_y;
                if cy < 0 || cy >= ny_i {
                    return max_dist;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Arena {
    pub id: String,
    pub bounds: Bounds,
    pub box_center_wu: [f32; 2],
    pub box_rot_deg: f32,
    /// (cos, sin) of -box_rot_deg: turns a Unity world direction into the arena's axes.
    pub unity_axes: (f32, f32),
    pub solid_walls: Vec<Shape>,
    /// The order Physics2D.OverlapCircle lists walls in: lowest z first, then the one created last.
    pub wall_overlap_order: Vec<usize>,
    pub breakable_props: Vec<BreakableProp>,
    pub lethal_hazards: Vec<LethalHazard>,
    pub floor_shapes: Vec<Shape>,
    pub wet_floor_shapes: Vec<Shape>,
    pub player_spawns: Vec<(f32, f32)>,
    pub powerup_spawns: Vec<(f32, f32)>,
    pub grid: SpatialGrid,
    pub moving_walls: Vec<MovingWall>,
    pub switches: Vec<SwitchZone>,
    pub teleportals: Vec<Teleportal>,
    pub rotators: Vec<RotatorDef>,
    pub moving_floors: Vec<MovingFloorDef>,
    pub falling: Option<FallingDef>,
    pub path_movers: Vec<PathMoverDef>,
    pub trap_floors: Vec<TrapFloorDef>,
    pub turntables: Vec<TurntableDef>,
    pub crushers: Vec<usize>,
    pub manholes: Vec<ManholeDef>,
    pub base: MoverBase,
    pub allow_oob: bool,
    pub is_cloud: Option<bool>,
    pub parent_creep: f32,
}

impl Arena {
    /// Floors that move or fall: anything precomputed from the floor layout is wrong here.
    pub fn has_dynamic_floor(&self) -> bool {
        !self.moving_floors.is_empty() || self.falling.is_some() || !self.trap_floors.is_empty()
    }

    pub fn from_def(def: ArenaDef) -> Self {
        let bounds = def.bounds;
        let solid_walls: Vec<Shape> = def
            .solid_walls
            .iter()
            .map(|s| Shape::from_def_with_defaults(s, &bounds, false, None))
            .collect();
        let breakable_props: Vec<BreakableProp> = def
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
        let lethal_hazards: Vec<LethalHazard> = def
            .lethal_hazards
            .into_iter()
            .map(|h| LethalHazard {
                kind: h.kind,
                shape: Shape::from_def(&h.shape, &bounds),
                kills_player: h.kills_player,
                blocks_boomerang: h.blocks_boomerang,
            })
            .collect();
        let floor_shapes: Vec<Shape> = def
            .floor_shapes
            .iter()
            .map(|s| Shape::from_def(s, &bounds))
            .collect();
        let wet_floor_shapes: Vec<Shape> = def
            .wet_floor_shapes
            .iter()
            .map(|s| Shape::from_def(s, &bounds))
            .collect();
        let player_spawns = def.player_spawns.into_iter().map(|p| (p.x, p.y)).collect();
        let powerup_spawns = def.powerup_spawns.into_iter().map(|p| (p.x, p.y)).collect();
        let moving_walls: Vec<MovingWall> = def
            .moving_walls
            .iter()
            .filter(|m| m.wall_index < solid_walls.len() && !m.positions.is_empty())
            .map(|m| MovingWall {
                wall_index: m.wall_index,
                positions: m.positions.iter().map(|p| (p.x, p.y)).collect(),
                move_dur: m.move_dur.max(1e-3),
                pre_move_dur: m.pre_move_dur.max(0.0),
                is_spring: m.is_spring,
                spring_pause_dur: m.spring_pause_dur,
                spring_wind_back_dur: m.spring_wind_back_dur.max(1e-3),
                random_start: m.random_start,
            })
            .collect();
        let switches = def
            .switches
            .iter()
            .map(|sw| SwitchZone {
                x: sw.x,
                y: sw.y,
                up: (sw.up_x, sw.up_y),
                shape: Shape::from_def(&sw.shape, &bounds),
                cooldown: sw.cooldown,
                targets: sw.targets.clone(),
                z: sw.z,
                rot_targets: sw.rot_targets.clone(),
                floor_targets: sw.floor_targets.clone(),
                one_shot: sw.one_shot,
            })
            .collect();
        let teleportals = def
            .teleportals
            .iter()
            .map(|t| Teleportal {
                shape: Shape::from_def(&t.shape, &bounds),
                exit: (t.exit_x, t.exit_y),
                exit_up: (t.exit_up_x, t.exit_up_y),
                exit_thickness: t.exit_thickness,
                exit_index: t.exit,
            })
            .collect();
        // Index each moving wall in every grid cell it can reach: grow its AABB to the union over
        // its positions for the grid build only, then restore it.
        let mut grid_walls = solid_walls.clone();
        for mw in &moving_walls {
            let w = &mut grid_walls[mw.wall_index];
            let Some((c0x, c0y)) = w.center() else { continue };
            let base = w.aabb;
            let mut a = base;
            for &(px, py) in &mw.positions {
                a.min_x = a.min_x.min(base.min_x + px - c0x);
                a.max_x = a.max_x.max(base.max_x + px - c0x);
                a.min_y = a.min_y.min(base.min_y + py - c0y);
                a.max_y = a.max_y.max(base.max_y + py - c0y);
            }
            w.aabb = a;
        }
        let turned = def.turntables.iter().flat_map(|t| t.walls.iter().map(|&w| (w, t.x, t.y)));
        for (wall, cx, cy) in def.rotators.iter().map(|r| (r.wall_index, r.cx, r.cy)).chain(turned) {
            // every cell of the disc its farthest corner sweeps
            let w = &mut grid_walls[wall];
            let a = w.aabb;
            let reach = [(a.min_x, a.min_y), (a.min_x, a.max_y), (a.max_x, a.min_y), (a.max_x, a.max_y)]
                .iter()
                .fold(0.0f32, |m, &(x, y)| m.max(((x - cx).powi(2) + (y - cy).powi(2)).sqrt()));
            w.aabb = Aabb { min_x: cx - reach, max_x: cx + reach, min_y: cy - reach, max_y: cy + reach };
        }
        for p in &def.path_movers {
            // every cell along the way, with room for its farthest corner; the bull can get anywhere
            let w = &mut grid_walls[p.wall_index];
            let a = w.aabb;
            let reach = [(a.min_x, a.min_y), (a.min_x, a.max_y), (a.max_x, a.min_y), (a.max_x, a.max_y)]
                .iter()
                .fold(0.0f32, |m, &(x, y)| m.max((x - p.x).hypot(y - p.y)));
            if let Some(b) = &p.bull {
                let r = reach + 2.0 * b.radius;
                w.aabb = Aabb { min_x: b.x - r, max_x: b.x + r, min_y: b.y - r, max_y: b.y + r };
            }
            for q in &p.path {
                w.aabb = w.aabb.union(Aabb { min_x: q[0] - reach, max_x: q[0] + reach, min_y: q[1] - reach, max_y: q[1] + reach });
            }
        }
        // and everything riding a moving floor in every cell its trip can take it through
        let mut grid_props = breakable_props.clone();
        for f in &def.moving_floors {
            let swept = |a: Aabb| -> Aabb {
                let reach = if f.use_rotations {
                    [(a.min_x, a.min_y), (a.min_x, a.max_y), (a.max_x, a.min_y), (a.max_x, a.max_y)]
                        .iter()
                        .fold(0.0f32, |m, &(x, y)| m.max((x - f.x).hypot(y - f.y)))
                } else {
                    0.0
                };
                f.stops.iter().fold(a, |u, s| {
                    let (dx, dy) = (s[0] - f.x, s[1] - f.y);
                    let at = if reach > 0.0 {
                        Aabb { min_x: s[0] - reach, max_x: s[0] + reach, min_y: s[1] - reach, max_y: s[1] + reach }
                    } else {
                        Aabb { min_x: a.min_x + dx, max_x: a.max_x + dx, min_y: a.min_y + dy, max_y: a.max_y + dy }
                    };
                    u.union(at)
                })
            };
            for &i in &f.walls {
                grid_walls[i].aabb = swept(grid_walls[i].aabb);
            }
            for &i in &f.props {
                grid_props[i].shape.aabb = swept(grid_props[i].shape.aabb);
            }
        }
        let pick = |v: &[Shape], idx: &[usize]| -> Vec<Shape> { idx.iter().map(|&i| v[i].clone()).collect() };
        let all = |f: fn(&MovingFloorDef) -> &Vec<usize>| -> Vec<usize> { def.moving_floors.iter().flat_map(|m| f(m).clone()).collect() };
        let prop_shapes: Vec<Shape> = breakable_props.iter().map(|p| p.shape.clone()).collect();
        let base = MoverBase {
            paths: def.path_movers.iter().map(|p| solid_walls[p.wall_index].clone()).collect(),
            rotators: def.rotators.iter().map(|r| solid_walls[r.wall_index].clone()).collect(),
            floors: pick(&floor_shapes, &all(|m| &m.floors)),
            walls: pick(&solid_walls, &all(|m| &m.walls)),
            props: pick(&prop_shapes, &all(|m| &m.props)),
            wet: pick(&wet_floor_shapes, &all(|m| &m.wet)),
        };
        let mut moves_wall = vec![false; solid_walls.len()];
        let mut moves_prop = vec![false; breakable_props.len()];
        let tiles = || def.falling.iter().flat_map(|f| f.tiles.iter());
        for i in moving_walls
            .iter()
            .map(|m| m.wall_index)
            .chain(def.rotators.iter().map(|r| r.wall_index))
            .chain(def.path_movers.iter().map(|p| p.wall_index))
            .chain(def.turntables.iter().flat_map(|t| t.walls.iter().copied()))
            .chain(def.moving_floors.iter().flat_map(|f| f.walls.iter().copied()))
            .chain(tiles().flat_map(|t| t.walls.iter().copied()))
        {
            moves_wall[i] = true;
        }
        for i in def.moving_floors.iter().flat_map(|f| f.props.iter().copied()).chain(tiles().flat_map(|t| t.props.iter().copied())) {
            moves_prop[i] = true;
        }
        let grid = SpatialGrid::build(
            &bounds,
            &grid_walls,
            &grid_props,
            &moves_wall,
            &moves_prop,
            &floor_shapes,
            &lethal_hazards,
        );

        Arena {
            id: def.id,
            bounds,
            box_center_wu: def.box_center_wu,
            box_rot_deg: def.box_rot_deg,
            unity_axes: {
                let (s, c) = (-(def.box_rot_deg as f64)).to_radians().sin_cos();
                (c as f32, s as f32)
            },
            wall_overlap_order: {
                let mut o: Vec<usize> = (0..solid_walls.len()).rev().collect();
                o.sort_by(|&a, &b| solid_walls[a].pos_z.total_cmp(&solid_walls[b].pos_z));
                o
            },
            solid_walls,
            breakable_props,
            lethal_hazards,
            floor_shapes,
            wet_floor_shapes,
            player_spawns,
            powerup_spawns,
            grid,
            moving_walls,
            switches,
            teleportals,
            rotators: def.rotators,
            moving_floors: def.moving_floors,
            falling: def.falling,
            path_movers: def.path_movers,
            trap_floors: def.trap_floors,
            turntables: def.turntables,
            crushers: def.crushers,
            manholes: def.manholes,
            base,
            allow_oob: def.allow_oob,
            is_cloud: def.is_cloud,
            parent_creep: def.parent_creep,
        }
    }
}
