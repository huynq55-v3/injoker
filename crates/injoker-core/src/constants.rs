use crate::state::Vec3;

/// Dota 2 hero ID for Invoker (`npc_dota_hero_invoker`).
pub const HERO_ID_INVOKER: u16 = 74;

/// Simulation tick rate of Dota 2 Source 2 servers and demos.
pub const DOTA_TICKS_PER_SEC: u32 = 30;

/// Expected magic header bytes of an uncompressed Source 2 `.dem` replay stream.
pub const DEM_MAGIC: &[u8; 8] = b"PBDEMS2\0";

/// Duration from match start (game time) used to verify Invoker plays mid lane.
pub const MID_LANE_FILTER_DURATION_SECS: f32 = 180.0;

/// Half-width in `|x - y|` around the Radiant-Dire mid diagonal (`y = x`).
pub const MID_CORRIDOR_HALF_WIDTH: f32 = 1600.0;

/// Lower coordinate bound for the mid-lane corridor bounding box.
pub const MID_MIN_COORD: f32 = -4800.0;

/// Upper coordinate bound for the mid-lane corridor bounding box.
pub const MID_MAX_COORD: f32 = 4800.0;

/// Number of angular bins for discretized polar movement/cast offsets (`360 / 32 = 11.25 deg`).
pub const POLAR_ANGLE_BINS: u8 = 32;

/// Number of nonlinear radial distance bins for polar offsets.
pub const POLAR_DIST_BINS: u8 = 16;

/// Nonlinear distance bin lower edges in Dota 2 world units.
///
/// Higher resolution is concentrated close to Invoker (`0..600` units) for precise
/// micro-positioning, creep blocking, and Ice Wall / Sun Strike placement, while still
/// covering long-range Tornado / Sun Strike / camera-pan targets out to `4500+` units.
pub const POLAR_DIST_EDGES: [f32; 16] = [
    0.0, 75.0, 150.0, 225.0, 325.0, 450.0, 600.0, 775.0, 975.0, 1200.0, 1475.0, 1800.0, 2200.0,
    2700.0, 3400.0, 4500.0,
];

/// Playable Dota 2 map minimum world coordinate (X and Y) for global minimap quantization.
pub const WORLD_MIN_COORD: f32 = -9000.0;

/// Playable Dota 2 map maximum world coordinate (X and Y) for global minimap quantization.
pub const WORLD_MAX_COORD: f32 = 9000.0;

/// Global coarse minimap grid resolution (`32 x 32`) for global Sun Strike, TP, and Boots of Travel.
pub const MINIMAP_GRID_SIZE: u8 = 32;

/// Default interaction radius around Invoker when filtering creeps/projectiles in 5v5 full games.
pub const DEFAULT_INTERACTION_RADIUS: f32 = 2500.0;

/// Returns `true` if `pos` lies inside the Dota 2 mid-lane corridor (including river).
pub fn is_in_mid_lane(pos: Vec3) -> bool {
    let in_bounds = (MID_MIN_COORD..=MID_MAX_COORD).contains(&pos.x)
        && (MID_MIN_COORD..=MID_MAX_COORD).contains(&pos.y);
    let near_diagonal = (pos.x - pos.y).abs() <= MID_CORRIDOR_HALF_WIDTH;
    in_bounds && near_diagonal
}
