use std::collections::HashMap;

use injoker_core::{
    Affiliation, CreepKind, MAX_ALLY_CREEP_SLOTS, MAX_ALLY_HERO_SLOTS, MAX_ALLY_STRUCTURE_SLOTS,
    MAX_ENEMY_CREEP_SLOTS, MAX_ENEMY_HERO_SLOTS, MAX_ENEMY_STRUCTURE_SLOTS, MAX_FORGE_SPIRIT_SLOTS,
    MAX_RUNE_SLOTS, TargetRef, TickState, Vec3,
};

pub const MAX_PROJECTILE_SLOTS: usize = 12;
pub const MAX_WARD_SLOTS: usize = 6;

const SOURCE2_ENTINDEX_MASK: u32 = 0x3FFF;

/// Maps Source 2 handles and 14-bit entity indices at a single tick onto canonical
/// pointer-network `TargetRef` slots and world positions.
#[derive(Debug, Default)]
pub struct EntitySlotMap {
    by_id: HashMap<u32, (TargetRef, Vec3)>,
}

impl EntitySlotMap {
    /// Builds a slot map from an already-canonicalized `TickState`, aligned 1:1 with the
    /// slot ordering written into Arrow/Parquet entity matrices.
    pub fn from_canonical_state(state: &TickState) -> Self {
        let mut map = Self::default();
        populate_slot_map(&mut map, state);
        map
    }

    fn insert(&mut self, handle: u32, target: TargetRef, pos: Vec3) {
        self.by_id.insert(handle, (target, pos));
        self.by_id
            .entry(handle & SOURCE2_ENTINDEX_MASK)
            .or_insert((target, pos));
    }

    pub fn resolve_handle(&self, handle: u32) -> Option<TargetRef> {
        if handle == 0 || handle == u32::MAX || (handle & SOURCE2_ENTINDEX_MASK) == SOURCE2_ENTINDEX_MASK
        {
            return None;
        }
        self.by_id
            .get(&handle)
            .or_else(|| self.by_id.get(&(handle & SOURCE2_ENTINDEX_MASK)))
            .map(|(target, _)| *target)
    }

    pub(crate) fn resolve(&self, target_index: i32) -> Option<(TargetRef, Vec3)> {
        if target_index <= 0 {
            return None;
        }
        let key = target_index as u32;
        self.by_id
            .get(&key)
            .copied()
            .or_else(|| self.by_id.get(&(key & SOURCE2_ENTINDEX_MASK)).copied())
    }
}

fn populate_slot_map(map: &mut EntitySlotMap, state: &TickState) {
    map.insert(
        state.invoker.entity_handle,
        TargetRef::SelfHero,
        state.invoker.pos,
    );

    for (idx, ally) in state
        .allies
        .iter()
        .take(usize::from(MAX_ALLY_HERO_SLOTS))
        .enumerate()
    {
        map.insert(
            ally.entity_handle,
            TargetRef::AllyHero(idx as u8),
            ally.pos,
        );
    }

    for (idx, enemy) in state
        .enemies
        .iter()
        .take(usize::from(MAX_ENEMY_HERO_SLOTS))
        .enumerate()
    {
        map.insert(
            enemy.entity_handle,
            TargetRef::EnemyHero(idx as u8),
            enemy.pos,
        );
    }

    let mut f_idx = 0u8;
    let mut ac_idx = 0u8;
    let mut ec_idx = 0u8;
    for c in &state.creeps {
        if c.affiliation == Affiliation::Ally && c.kind == CreepKind::ForgeSpirit {
            if f_idx < MAX_FORGE_SPIRIT_SLOTS {
                map.insert(c.entity_handle, TargetRef::ForgeSpirit(f_idx), c.pos);
                f_idx += 1;
            }
        } else if c.affiliation == Affiliation::Ally {
            if ac_idx < MAX_ALLY_CREEP_SLOTS {
                map.insert(c.entity_handle, TargetRef::AllyCreep(ac_idx), c.pos);
                ac_idx += 1;
            }
        } else if ec_idx < MAX_ENEMY_CREEP_SLOTS {
            map.insert(c.entity_handle, TargetRef::EnemyCreep(ec_idx), c.pos);
            ec_idx += 1;
        }
    }

    let mut as_idx = 0u8;
    let mut es_idx = 0u8;
    for s in &state.structures {
        if s.affiliation == Affiliation::Ally {
            if as_idx < MAX_ALLY_STRUCTURE_SLOTS {
                map.insert(s.entity_handle, TargetRef::AllyStructure(as_idx), s.pos);
                as_idx += 1;
            }
        } else if es_idx < MAX_ENEMY_STRUCTURE_SLOTS {
            map.insert(s.entity_handle, TargetRef::EnemyStructure(es_idx), s.pos);
            es_idx += 1;
        }
    }

    for (idx, r) in state
        .runes
        .iter()
        .take(usize::from(MAX_RUNE_SLOTS))
        .enumerate()
    {
        map.insert(r.entity_handle, TargetRef::Rune(idx as u8), r.pos);
    }
}

/// Canonicalizes per-tick entity ordering (preserving raw 5v5 asymmetric world coordinates —
/// NO mirroring) and truncates each entity family to the discrete Pointer Network / token caps.
pub(crate) fn canonicalize_tick_entities(state: &mut TickState) -> EntitySlotMap {
    let invoker_pos = state.invoker.pos;

    // Allies: deterministic hero_id + handle order, capped at MAX_ALLY_HERO_SLOTS (4).
    state
        .allies
        .sort_by_key(|a| (a.hero_id, a.entity_handle));
    state.allies.truncate(usize::from(MAX_ALLY_HERO_SLOTS));

    // Enemies: preserve enemies[0] (mid-lane opponent identified by FogEnemyTracker),
    // deterministically sort the remaining enemies, cap at MAX_ENEMY_HERO_SLOTS (5).
    if state.enemies.len() > 1 {
        state.enemies[1..].sort_by_key(|e| (e.hero_id, e.entity_handle));
    }
    state.enemies.truncate(usize::from(MAX_ENEMY_HERO_SLOTS));

    // Partition creeps into allied Forge Spirits, allied lane creeps, and enemy creeps,
    // sorted nearest-first around Invoker so token TargetRef indices match exported slots 1:1.
    let mut forge_spirits = Vec::new();
    let mut ally_creeps = Vec::new();
    let mut enemy_creeps = Vec::new();
    for c in std::mem::take(&mut state.creeps) {
        if c.affiliation == Affiliation::Ally && c.kind == CreepKind::ForgeSpirit {
            forge_spirits.push(c);
        } else if c.affiliation == Affiliation::Ally {
            ally_creeps.push(c);
        } else {
            enemy_creeps.push(c);
        }
    }

    let cmp_creep = |a: &injoker_core::CreepState, b: &injoker_core::CreepState| {
        a.pos
            .distance_2d(invoker_pos)
            .total_cmp(&b.pos.distance_2d(invoker_pos))
            .then(a.entity_handle.cmp(&b.entity_handle))
    };
    forge_spirits.sort_by(cmp_creep);
    ally_creeps.sort_by(cmp_creep);
    enemy_creeps.sort_by(cmp_creep);

    forge_spirits.truncate(usize::from(MAX_FORGE_SPIRIT_SLOTS));
    ally_creeps.truncate(usize::from(MAX_ALLY_CREEP_SLOTS));
    enemy_creeps.truncate(usize::from(MAX_ENEMY_CREEP_SLOTS));

    state.creeps.extend(forge_spirits);
    state.creeps.extend(ally_creeps);
    state.creeps.extend(enemy_creeps);

    // Structures: alive nearest-first, split ally/enemy and capped at 4 each.
    let mut ally_structs = Vec::new();
    let mut enemy_structs = Vec::new();
    for s in std::mem::take(&mut state.structures) {
        if s.affiliation == Affiliation::Ally {
            ally_structs.push(s);
        } else {
            enemy_structs.push(s);
        }
    }
    let cmp_struct = |a: &injoker_core::StructureState, b: &injoker_core::StructureState| {
        (!a.is_alive)
            .cmp(&(!b.is_alive))
            .then_with(|| {
                a.pos
                    .distance_2d(invoker_pos)
                    .total_cmp(&b.pos.distance_2d(invoker_pos))
            })
            .then(a.entity_handle.cmp(&b.entity_handle))
    };
    ally_structs.sort_by(cmp_struct);
    enemy_structs.sort_by(cmp_struct);
    ally_structs.truncate(usize::from(MAX_ALLY_STRUCTURE_SLOTS));
    enemy_structs.truncate(usize::from(MAX_ENEMY_STRUCTURE_SLOTS));

    state.structures.extend(ally_structs);
    state.structures.extend(enemy_structs);

    // Runes: nearest first, capped at MAX_RUNE_SLOTS (2).
    state.runes.sort_by(|a, b| {
        a.pos
            .distance_2d(invoker_pos)
            .total_cmp(&b.pos.distance_2d(invoker_pos))
            .then(a.entity_handle.cmp(&b.entity_handle))
    });
    state.runes.truncate(usize::from(MAX_RUNE_SLOTS));

    // Projectiles & allied wards: nearest first, bounded for dense tensor export.
    state.projectiles.sort_by(|a, b| {
        a.pos
            .distance_2d(invoker_pos)
            .total_cmp(&b.pos.distance_2d(invoker_pos))
            .then(a.source_handle.cmp(&b.source_handle))
    });
    state.projectiles.truncate(MAX_PROJECTILE_SLOTS);

    state.ally_wards.sort_by(|a, b| {
        a.pos
            .distance_2d(invoker_pos)
            .total_cmp(&b.pos.distance_2d(invoker_pos))
            .then(a.entity_handle.cmp(&b.entity_handle))
    });
    state.ally_wards.truncate(MAX_WARD_SLOTS);

    EntitySlotMap::from_canonical_state(state)
}
