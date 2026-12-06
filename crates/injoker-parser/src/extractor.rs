use std::collections::HashMap;

use injoker_core::{
    Affiliation, CreepKind, DOTA_TICKS_PER_SEC, EnemyHeroState, Orb, ProjectileState, RuneType,
    StatusFlags, StructureKind, Vec3, is_in_mid_lane,
};

use crate::config::SamplingMode;

/// Converts a Source 2 quantized cell + local vector component into world coordinates.
///
/// Dota 2 uses `128.0` units per cell with a `-16384.0` map origin offset.
#[inline]
pub fn decode_source2_coord(cell: u32, vec: f32) -> f32 {
    (cell as f32) * 128.0 - 16384.0 + vec
}

/// Decodes Dota 2 `m_nUnitState64` modifier bitmask into canonical [`StatusFlags`].
///
/// Bit indices follow Dota 2 `modifierstate` enum:
/// - `0`: Rooted, `1`: SoftDisarmed / Disarmed, `2`: AttackImmune, `3`: Silenced,
/// - `4`: Muted, `5`: Stunned, `6`: Hexed, `7`: Invisible, `8`: Invulnerable,
/// - `9`: MagicImmune, `21`: Disarmed (MODIFIER_STATE_DISARMED).
pub fn decode_unit_state_flags(state_bits: u64) -> StatusFlags {
    let mut flags = StatusFlags::EMPTY;
    if (state_bits & (1 << 0)) != 0 {
        flags.insert(StatusFlags::ROOTED);
    }
    if (state_bits & (1 << 1)) != 0 || (state_bits & (1 << 21)) != 0 {
        flags.insert(StatusFlags::DISARMED);
    }
    if (state_bits & (1 << 3)) != 0 {
        flags.insert(StatusFlags::SILENCED);
    }
    if (state_bits & (1 << 4)) != 0 {
        flags.insert(StatusFlags::MUTED);
    }
    if (state_bits & (1 << 5)) != 0 {
        flags.insert(StatusFlags::STUNNED);
    }
    if (state_bits & (1 << 6)) != 0 {
        flags.insert(StatusFlags::HEXED);
    }
    if (state_bits & (1 << 7)) != 0 {
        flags.insert(StatusFlags::INVISIBLE);
    }
    if (state_bits & (1 << 8)) != 0 {
        flags.insert(StatusFlags::INVULNERABLE);
    }
    if (state_bits & (1 << 9)) != 0 {
        flags.insert(StatusFlags::MAGIC_IMMUNE);
    }
    flags
}

/// Maps raw Dota 2 `m_iRuneType` integers to [`RuneType`].
pub const fn decode_rune_type(raw: i32) -> RuneType {
    match raw {
        0 => RuneType::AmplifyDamage,
        1 => RuneType::Haste,
        2 => RuneType::Illusion,
        3 => RuneType::Invisibility,
        4 => RuneType::Regeneration,
        5 => RuneType::Bounty,
        6 => RuneType::Arcane,
        7 => RuneType::Water,
        8 => RuneType::Wisdom,
        9 => RuneType::Shield,
        _ => RuneType::Unknown,
    }
}

/// Classifies a creep or summon entity from its Source 2 class name and unit name.
pub fn classify_creep_kind(class_name: &str, unit_name: &str) -> CreepKind {
    if class_name == "CDOTA_BaseNPC_Invoker_Forged_Spirit" || unit_name.contains("forged_spirit") {
        return CreepKind::ForgeSpirit;
    }
    if class_name == "CDOTA_BaseNPC_Creep_Siege" || unit_name.contains("siege") {
        return CreepKind::Siege;
    }
    if unit_name.contains("flagbearer") {
        return CreepKind::Flagbearer;
    }
    if unit_name.contains("ranged") {
        return CreepKind::Ranged;
    }
    if unit_name.contains("melee") {
        return CreepKind::Melee;
    }
    CreepKind::Other
}

/// Classifies a building entity (`Tower`, `MeleeBarracks`, `RangedBarracks`, `Ancient`).
pub fn classify_structure_kind(class_name: &str, entity_name: &str) -> Option<StructureKind> {
    if class_name == "CDOTA_BaseNPC_Tower" {
        let tier = if entity_name.contains("tower1") {
            1
        } else if entity_name.contains("tower2") {
            2
        } else if entity_name.contains("tower3") {
            3
        } else if entity_name.contains("tower4") {
            4
        } else {
            1
        };
        Some(StructureKind::Tower { tier })
    } else if class_name == "CDOTA_BaseNPC_Barracks" {
        if entity_name.contains("range") {
            Some(StructureKind::RangedBarracks)
        } else {
            Some(StructureKind::MeleeBarracks)
        }
    } else if class_name == "CDOTA_BaseNPC_Fort" {
        Some(StructureKind::Ancient)
    } else {
        None
    }
}

/// Outcome of inspecting Invoker's position over the first 3 minutes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MidLaneDecision {
    Pending,
    Confirmed(f32),
    Rejected(f32),
}

/// Samples Invoker's lane position during `[0.0, duration_secs]` once per second to verify
/// Invoker actually played mid lane before wasting CPU parsing the full replay.
#[derive(Debug, Clone)]
pub struct MidLaneTracker {
    duration_secs: f32,
    min_ratio: f32,
    last_sample_sec: i32,
    total_samples: u32,
    mid_samples: u32,
    finalized: Option<MidLaneDecision>,
}

impl MidLaneTracker {
    pub fn new(duration_secs: f32, min_ratio: f32) -> Self {
        Self {
            duration_secs,
            min_ratio,
            last_sample_sec: -1,
            total_samples: 0,
            mid_samples: 0,
            finalized: None,
        }
    }

    pub fn decision(&self) -> Option<MidLaneDecision> {
        self.finalized
    }

    pub fn sample(&mut self, game_time_sec: f32, is_alive: bool, pos: Vec3) -> MidLaneDecision {
        if let Some(decision) = self.finalized {
            return decision;
        }
        if game_time_sec < 0.0 {
            return MidLaneDecision::Pending;
        }

        let sec_bucket = game_time_sec.floor() as i32;
        if sec_bucket > self.last_sample_sec && game_time_sec <= self.duration_secs {
            self.last_sample_sec = sec_bucket;
            if is_alive {
                self.total_samples += 1;
                if is_in_mid_lane(pos) {
                    self.mid_samples += 1;
                }
            }
        }

        if game_time_sec >= self.duration_secs {
            let ratio = if self.total_samples == 0 {
                0.0
            } else {
                self.mid_samples as f32 / self.total_samples as f32
            };
            let decision = if self.total_samples >= 10 && ratio >= self.min_ratio {
                MidLaneDecision::Confirmed(ratio)
            } else {
                MidLaneDecision::Rejected(ratio)
            };
            self.finalized = Some(decision);
            return decision;
        }

        MidLaneDecision::Pending
    }
}

/// Decides whether a given simulation tick should emit a [`injoker_core::TickState`] snapshot.
#[derive(Debug, Default, Clone)]
pub struct EventDrivenSampler {
    last_emitted_tick: Option<u32>,
}

impl EventDrivenSampler {
    pub fn should_emit(&mut self, tick: u32, has_invoker_order: bool, mode: SamplingMode) -> bool {
        let emit = match mode {
            SamplingMode::FixedTickRate { tick_stride } => {
                let stride = tick_stride.max(1);
                tick.is_multiple_of(stride)
            }
            SamplingMode::EventDriven { idle_hz } => {
                if has_invoker_order {
                    true
                } else {
                    let hz = u32::from(idle_hz.max(1)).min(DOTA_TICKS_PER_SEC);
                    let stride = (DOTA_TICKS_PER_SEC / hz).max(1);
                    match self.last_emitted_tick {
                        None => true,
                        Some(prev) => tick.saturating_sub(prev) >= stride,
                    }
                }
            }
        };

        if emit {
            self.last_emitted_tick = Some(tick);
        }
        emit
    }
}

/// Strictly Anti-Maphack enemy hero state tracker.
///
/// Updates ONLY public fields when `m_iTaggedAsVisibleByTeam` indicates visibility, freezes
/// last-known state in Fog of War while incrementing `time_since_last_seen`, and orders the
/// detected mid-lane opponent at index `0`.
#[derive(Debug, Default, Clone)]
pub struct FogEnemyTracker {
    enemies: HashMap<u32, EnemyHeroState>,
    mid_opponent_handle: Option<u32>,
    insertion_order: Vec<u32>,
}

impl FogEnemyTracker {
    pub fn mark_mid_opponent(&mut self, handle: u32) {
        self.mid_opponent_handle = Some(handle);
    }

    pub fn mid_opponent_handle(&self) -> Option<u32> {
        self.mid_opponent_handle
    }

    /// Updates an enemy hero who is currently visible to Invoker's team.
    pub fn update_visible(&mut self, mut state: EnemyHeroState) {
        let handle = state.entity_handle;
        state.visible = true;
        state.time_since_last_seen = 0.0;
        if !self.enemies.contains_key(&handle) {
            self.insertion_order.push(handle);
        }
        self.enemies.insert(handle, state);
    }

    /// Freezes an enemy hero's state when inside Fog of War and advances `time_since_last_seen`.
    pub fn advance_fog(&mut self, handle: u32, dt_sec: f32) {
        if let Some(existing) = self.enemies.get_mut(&handle) {
            existing.visible = false;
            existing.time_since_last_seen += dt_sec.max(0.0);
        }
    }

    pub fn get(&self, handle: u32) -> Option<&EnemyHeroState> {
        self.enemies.get(&handle)
    }

    /// Returns a cloned snapshot of all seen enemies, placing the mid opponent at index `0`.
    pub fn ordered_snapshot(&self) -> Vec<EnemyHeroState> {
        let mut out = Vec::with_capacity(self.enemies.len());
        if let Some(mid_handle) = self.mid_opponent_handle
            && let Some(mid) = self.enemies.get(&mid_handle)
        {
            out.push(mid.clone());
        }
        for &handle in &self.insertion_order {
            if Some(handle) == self.mid_opponent_handle {
                continue;
            }
            if let Some(enemy) = self.enemies.get(&handle) {
                out.push(enemy.clone());
            }
        }
        out
    }
}

/// 3-slot FIFO ring buffer tracking Invoker's active orbs `[slot0, slot1, slot2]`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OrbRingBuffer {
    slots: [Option<Orb>; 3],
}

impl OrbRingBuffer {
    pub fn push(&mut self, orb: Orb) {
        self.slots[0] = self.slots[1];
        self.slots[1] = self.slots[2];
        self.slots[2] = Some(orb);
    }

    pub fn set_exact(&mut self, slots: [Option<Orb>; 3]) {
        self.slots = slots;
    }

    pub const fn as_array(self) -> [Option<Orb>; 3] {
        self.slots
    }
}

#[derive(Debug, Clone)]
struct TrackedProjectile {
    source_handle: u32,
    target_handle: u32,
    affiliation: Affiliation,
    pos: Vec3,
    move_speed: f32,
    remaining_life_secs: f32,
}

/// Tracks active tracking projectiles (ranged creep, tower, and hero attacks).
#[derive(Debug, Default, Clone)]
pub struct ProjectileTracker {
    active: HashMap<i32, TrackedProjectile>,
}

impl ProjectileTracker {
    pub fn spawn(
        &mut self,
        handle: i32,
        source_handle: u32,
        target_handle: u32,
        affiliation: Affiliation,
        initial_pos: Vec3,
        move_speed: f32,
        max_lifetime_secs: f32,
    ) {
        self.active.insert(
            handle,
            TrackedProjectile {
                source_handle,
                target_handle,
                affiliation,
                pos: initial_pos,
                move_speed: move_speed.max(1.0),
                remaining_life_secs: max_lifetime_secs.clamp(0.2, 6.0),
            },
        );
    }

    pub fn destroy(&mut self, handle: i32) {
        self.active.remove(&handle);
    }

    /// Advances active projectiles toward their target positions by `dt_sec` and prunes impacts/expired ones.
    pub fn advance_tick<F>(&mut self, dt_sec: f32, mut target_pos_lookup: F)
    where
        F: FnMut(u32) -> Option<Vec3>,
    {
        self.active.retain(|_, proj| {
            proj.remaining_life_secs -= dt_sec;
            if proj.remaining_life_secs <= 0.0 {
                return false;
            }
            if let Some(dst) = target_pos_lookup(proj.target_handle) {
                let dx = dst.x - proj.pos.x;
                let dy = dst.y - proj.pos.y;
                let dz = dst.z - proj.pos.z;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let step = proj.move_speed * dt_sec;
                if dist <= step + 8.0 {
                    return false;
                }
                let inv = step / dist;
                proj.pos.x += dx * inv;
                proj.pos.y += dy * inv;
                proj.pos.z += dz * inv;
            }
            true
        });
    }

    /// Exports projectiles within `interaction_radius` around `invoker_pos`.
    pub fn snapshot_near(&self, invoker_pos: Vec3, interaction_radius: f32) -> Vec<ProjectileState> {
        self.active
            .values()
            .filter(|p| p.pos.distance_2d(invoker_pos) <= interaction_radius)
            .map(|p| ProjectileState {
                source_handle: p.source_handle,
                target_handle: p.target_handle,
                affiliation: p.affiliation,
                pos: p.pos,
                move_speed: p.move_speed,
            })
            .collect()
    }
}
