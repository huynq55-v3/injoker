use std::f32::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::constants::{
    MINIMAP_GRID_SIZE, POLAR_ANGLE_BINS, POLAR_DIST_BINS, POLAR_DIST_EDGES, WORLD_MAX_COORD,
    WORLD_MIN_COORD,
};
use crate::state::{CanonicalItem, InvokerSpell, Orb, Vec3};

/// Raw unit order extracted from `CDOTAUserMsg_SpectatorPlayerUnitOrders`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawUnitOrder {
    pub tick: u32,
    pub order_type: i32,
    pub ability_index: i32,
    pub target_index: i32,
    pub position: Option<Vec3>,
    pub queue: bool,
    pub units: Vec<i32>,
    pub resolved_ability_name: Option<String>,
}

/// Discretized relative polar coordinate from Invoker's position at the order tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolarCoord {
    /// Angle bin in `0..32` (`[0, 2*PI)`).
    pub angle_bin: u8,
    /// Nonlinear distance bin in `0..16` based on `POLAR_DIST_EDGES`.
    pub distance_bin: u8,
}

impl PolarCoord {
    /// Quantizes a relative Cartesian offset `(dx, dy)` into `(angle_bin, distance_bin)`.
    pub fn from_delta(dx: f32, dy: f32) -> Self {
        let dist = dx.hypot(dy);
        if dist <= f32::EPSILON {
            return Self {
                angle_bin: 0,
                distance_bin: 0,
            };
        }

        let angle = dy.atan2(dx).rem_euclid(TAU);
        let raw_angle = ((angle / TAU) * f32::from(POLAR_ANGLE_BINS)).floor();
        let angle_bin = (raw_angle as u8).min(POLAR_ANGLE_BINS - 1);

        let partition = POLAR_DIST_EDGES.partition_point(|&edge| edge <= dist);
        let distance_bin = partition.saturating_sub(1).min((POLAR_DIST_BINS - 1) as usize) as u8;

        Self {
            angle_bin,
            distance_bin,
        }
    }

    /// Reconstructs an approximate `(dx, dy)` offset corresponding to the bin center.
    pub fn to_approx_delta(self) -> (f32, f32) {
        let a_idx = self.angle_bin.min(POLAR_ANGLE_BINS - 1);
        let d_idx = self.distance_bin.min(POLAR_DIST_BINS - 1) as usize;

        let angle = (f32::from(a_idx) + 0.5) * (TAU / f32::from(POLAR_ANGLE_BINS));
        let radius = if d_idx + 1 < POLAR_DIST_EDGES.len() {
            0.5 * (POLAR_DIST_EDGES[d_idx] + POLAR_DIST_EDGES[d_idx + 1])
        } else {
            POLAR_DIST_EDGES[d_idx] + 500.0
        };

        (radius * angle.cos(), radius * angle.sin())
    }
}

/// Coarse `32 x 32` global minimap coordinate for cross-map Sun Strike, TP, and Travel Boots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MinimapCoord {
    pub x_bin: u8,
    pub y_bin: u8,
}

impl MinimapCoord {
    /// Quantizes an absolute (already Radiant-mirrored) world coordinate onto the `32 x 32` grid.
    pub fn from_world_pos(pos: Vec3) -> Self {
        let span = WORLD_MAX_COORD - WORLD_MIN_COORD;
        let grid = f32::from(MINIMAP_GRID_SIZE);

        let nx = ((pos.x - WORLD_MIN_COORD) / span).clamp(0.0, 0.999_999);
        let ny = ((pos.y - WORLD_MIN_COORD) / span).clamp(0.0, 0.999_999);

        Self {
            x_bin: ((nx * grid).floor() as u8).min(MINIMAP_GRID_SIZE - 1),
            y_bin: ((ny * grid).floor() as u8).min(MINIMAP_GRID_SIZE - 1),
        }
    }

    /// Reconstructs the approximate world `(x, y)` center of this minimap grid cell.
    pub fn to_approx_world_pos(self) -> (f32, f32) {
        let cell = (WORLD_MAX_COORD - WORLD_MIN_COORD) / f32::from(MINIMAP_GRID_SIZE);
        let x = WORLD_MIN_COORD + (f32::from(self.x_bin.min(MINIMAP_GRID_SIZE - 1)) + 0.5) * cell;
        let y = WORLD_MIN_COORD + (f32::from(self.y_bin.min(MINIMAP_GRID_SIZE - 1)) + 0.5) * cell;
        (x, y)
    }
}

/// High-level action classification normalized across Radiant/Dire and slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanonicalActionKind {
    NoOp,
    MovePosition,
    MoveDirection,
    MoveGlobal,
    AttackMove,
    AttackTarget,
    CastNoTarget,
    CastPosition,
    CastGlobalPosition,
    CastTarget,
    CastToggle,
    BuyItem,
    Stop,
    HoldPosition,
    UpgradeAbility,
    PickupRune,
}

/// Canonical spell/item/orb subject for ability-related actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionSubject {
    None,
    Orb(Orb),
    Invoke,
    Spell(InvokerSpell),
    Item(CanonicalItem),
    Talent(u8),
}

/// Canonical relative target entity reference within the local or global state snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetRef {
    SelfHero,
    AllyHero(u8),
    EnemyHero(u8),
    AllyCreep(u8),
    EnemyCreep(u8),
    AllyStructure(u8),
    EnemyStructure(u8),
    Rune(u8),
    ForgeSpirit(u8),
}

/// Target argument associated with a `CanonicalAction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanonicalTarget {
    None,
    Polar(PolarCoord),
    Minimap(MinimapCoord),
    Unit(TargetRef),
}

/// Normalized, slot-agnostic, side-invariant action executed by Invoker at a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalAction {
    pub tick: u32,
    pub kind: CanonicalActionKind,
    pub subject: ActionSubject,
    pub target: CanonicalTarget,
    pub queue: bool,
}

impl CanonicalAction {
    pub const fn noop(tick: u32) -> Self {
        Self {
            tick,
            kind: CanonicalActionKind::NoOp,
            subject: ActionSubject::None,
            target: CanonicalTarget::None,
            queue: false,
        }
    }
}
