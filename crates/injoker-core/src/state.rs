use serde::{Deserialize, Serialize};

/// 3D world position in Dota 2 Source 2 map coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Mirrors a Dire-side coordinate 180 degrees around the map origin so that all
    /// trajectories share a canonical Radiant-perspective coordinate frame.
    pub fn mirror_dire_to_radiant(self) -> Self {
        Self {
            x: if self.x == 0.0 { 0.0 } else { -self.x },
            y: if self.y == 0.0 { 0.0 } else { -self.y },
            z: self.z,
        }
    }

    /// Euclidean distance in the XY plane.
    pub fn distance_2d(self, other: Self) -> f32 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

/// Bitmask capturing crowd-control and status states for a hero unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct StatusFlags(pub u16);

impl StatusFlags {
    pub const EMPTY: Self = Self(0);
    pub const STUNNED: Self = Self(1 << 0);
    pub const SILENCED: Self = Self(1 << 1);
    pub const HEXED: Self = Self(1 << 2);
    pub const ROOTED: Self = Self(1 << 3);
    pub const INVISIBLE: Self = Self(1 << 4);
    pub const MAGIC_IMMUNE: Self = Self(1 << 5);
    pub const DISARMED: Self = Self(1 << 6);
    pub const INVULNERABLE: Self = Self(1 << 7);
    pub const MUTED: Self = Self(1 << 8);
    pub const CHANNELING: Self = Self(1 << 9);

    pub const fn bits(self) -> u16 {
        self.0
    }

    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    pub fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    pub fn remove(&mut self, flag: Self) {
        self.0 &= !flag.0;
    }
}

/// Invoker's three elemental reagent orbs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Orb {
    Quas = 0,
    Wex = 1,
    Exort = 2,
}

impl Orb {
    pub const COUNT: usize = 3;

    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::Quas),
            1 => Some(Self::Wex),
            2 => Some(Self::Exort),
            _ => None,
        }
    }

    pub fn from_ability_name(name: &str) -> Option<Self> {
        match name {
            "invoker_quas" => Some(Self::Quas),
            "invoker_wex" => Some(Self::Wex),
            "invoker_exort" => Some(Self::Exort),
            _ => None,
        }
    }

    pub const fn as_ability_name(self) -> &'static str {
        match self {
            Self::Quas => "invoker_quas",
            Self::Wex => "invoker_wex",
            Self::Exort => "invoker_exort",
        }
    }
}

/// Invoker's 10 invoked spells, canonicalized independent of D/F slot assignment.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InvokerSpell {
    ColdSnap = 0,
    GhostWalk = 1,
    IceWall = 2,
    Emp = 3,
    Tornado = 4,
    Alacrity = 5,
    SunStrike = 6,
    ForgeSpirit = 7,
    ChaosMeteor = 8,
    DeafeningBlast = 9,
}

impl InvokerSpell {
    pub const COUNT: usize = 10;

    pub const ALL: [Self; Self::COUNT] = [
        Self::ColdSnap,
        Self::GhostWalk,
        Self::IceWall,
        Self::Emp,
        Self::Tornado,
        Self::Alacrity,
        Self::SunStrike,
        Self::ForgeSpirit,
        Self::ChaosMeteor,
        Self::DeafeningBlast,
    ];

    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::ColdSnap),
            1 => Some(Self::GhostWalk),
            2 => Some(Self::IceWall),
            3 => Some(Self::Emp),
            4 => Some(Self::Tornado),
            5 => Some(Self::Alacrity),
            6 => Some(Self::SunStrike),
            7 => Some(Self::ForgeSpirit),
            8 => Some(Self::ChaosMeteor),
            9 => Some(Self::DeafeningBlast),
            _ => None,
        }
    }

    pub fn from_ability_name(name: &str) -> Option<Self> {
        match name {
            "invoker_cold_snap" => Some(Self::ColdSnap),
            "invoker_ghost_walk" => Some(Self::GhostWalk),
            "invoker_ice_wall" => Some(Self::IceWall),
            "invoker_emp" => Some(Self::Emp),
            "invoker_tornado" => Some(Self::Tornado),
            "invoker_alacrity" => Some(Self::Alacrity),
            "invoker_sun_strike" => Some(Self::SunStrike),
            "invoker_forge_spirit" => Some(Self::ForgeSpirit),
            "invoker_chaos_meteor" => Some(Self::ChaosMeteor),
            "invoker_deafening_blast" => Some(Self::DeafeningBlast),
            _ => None,
        }
    }

    pub const fn as_ability_name(self) -> &'static str {
        match self {
            Self::ColdSnap => "invoker_cold_snap",
            Self::GhostWalk => "invoker_ghost_walk",
            Self::IceWall => "invoker_ice_wall",
            Self::Emp => "invoker_emp",
            Self::Tornado => "invoker_tornado",
            Self::Alacrity => "invoker_alacrity",
            Self::SunStrike => "invoker_sun_strike",
            Self::ForgeSpirit => "invoker_forge_spirit",
            Self::ChaosMeteor => "invoker_chaos_meteor",
            Self::DeafeningBlast => "invoker_deafening_blast",
        }
    }

    /// Canonical 3-orb combination required to invoke this spell.
    pub const fn required_orbs(self) -> [Orb; 3] {
        match self {
            Self::ColdSnap => [Orb::Quas, Orb::Quas, Orb::Quas],
            Self::GhostWalk => [Orb::Quas, Orb::Quas, Orb::Wex],
            Self::IceWall => [Orb::Quas, Orb::Quas, Orb::Exort],
            Self::Emp => [Orb::Wex, Orb::Wex, Orb::Wex],
            Self::Tornado => [Orb::Wex, Orb::Wex, Orb::Quas],
            Self::Alacrity => [Orb::Wex, Orb::Wex, Orb::Exort],
            Self::SunStrike => [Orb::Exort, Orb::Exort, Orb::Exort],
            Self::ForgeSpirit => [Orb::Exort, Orb::Exort, Orb::Quas],
            Self::ChaosMeteor => [Orb::Exort, Orb::Exort, Orb::Wex],
            Self::DeafeningBlast => [Orb::Quas, Orb::Wex, Orb::Exort],
        }
    }
}

/// Canonicalized active/core item vocabulary for Invoker (35 specific items + `OtherActive`),
/// removing sensitivity to inventory slot order (`0..=5` and TP slot).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanonicalItem {
    Tango = 0,
    HealingSalve = 1,
    Clarity = 2,
    EnchantedMango = 3,
    FaerieFire = 4,
    IronBranch = 5,
    MagicWand = 6,
    Bottle = 7,
    ObserverWard = 8,
    SentryWard = 9,
    DustOfAppearance = 10,
    SmokeOfDeceit = 11,
    TownPortalScroll = 12,
    PhaseBoots = 13,
    PowerTreads = 14,
    BootsOfTravel = 15,
    HandOfMidas = 16,
    UrnOfShadows = 17,
    SpiritVessel = 18,
    WitchBlade = 19,
    Parasma = 20,
    RodOfAtos = 21,
    Gleipnir = 22,
    ForceStaff = 23,
    HurricanePike = 24,
    EulsScepter = 25,
    WindWaker = 26,
    BlinkDagger = 27,
    OrchidMalevolence = 28,
    Bloodthorn = 29,
    BlackKingBar = 30,
    LinkensSphere = 31,
    ScytheOfVyse = 32,
    RefresherOrb = 33,
    ShivasGuard = 34,
    OtherActive = 35,
}

impl CanonicalItem {
    pub const COUNT: usize = 36;

    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::Tango),
            1 => Some(Self::HealingSalve),
            2 => Some(Self::Clarity),
            3 => Some(Self::EnchantedMango),
            4 => Some(Self::FaerieFire),
            5 => Some(Self::IronBranch),
            6 => Some(Self::MagicWand),
            7 => Some(Self::Bottle),
            8 => Some(Self::ObserverWard),
            9 => Some(Self::SentryWard),
            10 => Some(Self::DustOfAppearance),
            11 => Some(Self::SmokeOfDeceit),
            12 => Some(Self::TownPortalScroll),
            13 => Some(Self::PhaseBoots),
            14 => Some(Self::PowerTreads),
            15 => Some(Self::BootsOfTravel),
            16 => Some(Self::HandOfMidas),
            17 => Some(Self::UrnOfShadows),
            18 => Some(Self::SpiritVessel),
            19 => Some(Self::WitchBlade),
            20 => Some(Self::Parasma),
            21 => Some(Self::RodOfAtos),
            22 => Some(Self::Gleipnir),
            23 => Some(Self::ForceStaff),
            24 => Some(Self::HurricanePike),
            25 => Some(Self::EulsScepter),
            26 => Some(Self::WindWaker),
            27 => Some(Self::BlinkDagger),
            28 => Some(Self::OrchidMalevolence),
            29 => Some(Self::Bloodthorn),
            30 => Some(Self::BlackKingBar),
            31 => Some(Self::LinkensSphere),
            32 => Some(Self::ScytheOfVyse),
            33 => Some(Self::RefresherOrb),
            34 => Some(Self::ShivasGuard),
            35 => Some(Self::OtherActive),
            _ => None,
        }
    }

    pub fn from_item_name(name: &str) -> Self {
        match name {
            "item_tango" | "item_tango_single" => Self::Tango,
            "item_flask" => Self::HealingSalve,
            "item_clarity" => Self::Clarity,
            "item_enchanted_mango" => Self::EnchantedMango,
            "item_faerie_fire" => Self::FaerieFire,
            "item_branches" => Self::IronBranch,
            "item_magic_stick" | "item_magic_wand" => Self::MagicWand,
            "item_bottle" => Self::Bottle,
            "item_ward_observer" | "item_ward_dispenser" => Self::ObserverWard,
            "item_ward_sentry" => Self::SentryWard,
            "item_dust" => Self::DustOfAppearance,
            "item_smoke_of_deceit" => Self::SmokeOfDeceit,
            "item_tpscroll" => Self::TownPortalScroll,
            "item_phase_boots" => Self::PhaseBoots,
            "item_power_treads" => Self::PowerTreads,
            "item_travel_boots" | "item_travel_boots_2" => Self::BootsOfTravel,
            "item_hand_of_midas" => Self::HandOfMidas,
            "item_urn_of_shadows" => Self::UrnOfShadows,
            "item_spirit_vessel" => Self::SpiritVessel,
            "item_witch_blade" => Self::WitchBlade,
            "item_devastator" => Self::Parasma,
            "item_rod_of_atos" => Self::RodOfAtos,
            "item_gungir" => Self::Gleipnir,
            "item_force_staff" => Self::ForceStaff,
            "item_hurricane_pike" => Self::HurricanePike,
            "item_cyclone" => Self::EulsScepter,
            "item_wind_waker" => Self::WindWaker,
            "item_blink"
            | "item_overwhelming_blink"
            | "item_swift_blink"
            | "item_arcane_blink" => Self::BlinkDagger,
            "item_orchid" => Self::OrchidMalevolence,
            "item_bloodthorn" => Self::Bloodthorn,
            "item_black_king_bar" => Self::BlackKingBar,
            "item_sphere" => Self::LinkensSphere,
            "item_sheepstick" => Self::ScytheOfVyse,
            "item_refresher" => Self::RefresherOrb,
            "item_shivas_guard" => Self::ShivasGuard,
            _ => Self::OtherActive,
        }
    }

    pub const fn as_canonical_name(self) -> &'static str {
        match self {
            Self::Tango => "item_tango",
            Self::HealingSalve => "item_flask",
            Self::Clarity => "item_clarity",
            Self::EnchantedMango => "item_enchanted_mango",
            Self::FaerieFire => "item_faerie_fire",
            Self::IronBranch => "item_branches",
            Self::MagicWand => "item_magic_wand",
            Self::Bottle => "item_bottle",
            Self::ObserverWard => "item_ward_observer",
            Self::SentryWard => "item_ward_sentry",
            Self::DustOfAppearance => "item_dust",
            Self::SmokeOfDeceit => "item_smoke_of_deceit",
            Self::TownPortalScroll => "item_tpscroll",
            Self::PhaseBoots => "item_phase_boots",
            Self::PowerTreads => "item_power_treads",
            Self::BootsOfTravel => "item_travel_boots",
            Self::HandOfMidas => "item_hand_of_midas",
            Self::UrnOfShadows => "item_urn_of_shadows",
            Self::SpiritVessel => "item_spirit_vessel",
            Self::WitchBlade => "item_witch_blade",
            Self::Parasma => "item_devastator",
            Self::RodOfAtos => "item_rod_of_atos",
            Self::Gleipnir => "item_gungir",
            Self::ForceStaff => "item_force_staff",
            Self::HurricanePike => "item_hurricane_pike",
            Self::EulsScepter => "item_cyclone",
            Self::WindWaker => "item_wind_waker",
            Self::BlinkDagger => "item_blink",
            Self::OrchidMalevolence => "item_orchid",
            Self::Bloodthorn => "item_bloodthorn",
            Self::BlackKingBar => "item_black_king_bar",
            Self::LinkensSphere => "item_sphere",
            Self::ScytheOfVyse => "item_sheepstick",
            Self::RefresherOrb => "item_refresher",
            Self::ShivasGuard => "item_shivas_guard",
            Self::OtherActive => "item_other_active",
        }
    }
}

/// Relative team alignment from Invoker's perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Affiliation {
    Ally,
    Enemy,
}

/// Classification of lane creeps and summons present near Invoker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CreepKind {
    Melee,
    Ranged,
    Flagbearer,
    Siege,
    ForgeSpirit,
    Other,
}

/// Dota 2 river/bounty/wisdom rune classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuneType {
    AmplifyDamage,
    Haste,
    Illusion,
    Invisibility,
    Regeneration,
    Bounty,
    Arcane,
    Water,
    Shield,
    Wisdom,
    Unknown,
}

/// Inventory slot region for Invoker's own items (`Main`, `Backpack`, `TpScroll`, `Neutral`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ItemSlotKind {
    Main,
    Backpack,
    TpScroll,
    Neutral,
}

/// Invoker's own inventory slot snapshot (includes private cooldown & readiness).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ItemSlotState {
    pub item: CanonicalItem,
    pub slot_kind: ItemSlotKind,
    pub cooldown_remaining: f32,
    pub charges: u16,
    pub is_ready: bool,
    pub raw_slot: u8,
}

/// Publicly visible item state for enemy/allied heroes (no hidden cooldowns or stash items).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PublicItemState {
    pub item: CanonicalItem,
    pub charges: u16,
    pub raw_slot: u8,
}

/// Courier status observable by Invoker.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CourierState {
    pub pos: Vec3,
    pub is_alive: bool,
    pub is_delivering: bool,
    pub has_items: bool,
}

/// Full observation of the controlled Invoker unit at a single tick (100% legal player UI info).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvokerState {
    pub entity_handle: u32,
    pub pos: Vec3,
    pub facing_rad: f32,
    pub hp: u32,
    pub max_hp: u32,
    pub mana: f32,
    pub max_mana: f32,
    pub attack_speed: f32,
    pub attack_damage: u16,
    pub armor: f32,
    pub move_speed: u16,
    pub level: u8,
    pub xp: u32,
    pub gold: u32,
    pub net_worth: u32,
    pub last_hits: u16,
    pub denies: u16,
    pub kills: u8,
    pub deaths: u8,
    pub assists: u8,
    pub is_alive: bool,
    pub respawn_time_sec: f32,
    pub is_attacking: bool,
    pub status_flags: StatusFlags,
    /// Levels for `[Quas, Wex, Exort]`.
    pub orb_levels: [u8; 3],
    /// Currently active reagent orbs orbiting Invoker (`[slot0, slot1, slot2]`).
    pub active_orbs: [Option<Orb>; 3],
    /// Spells currently invoked into slots D (`[0]`) and F (`[1]`).
    pub invoked_slots: [Option<InvokerSpell>; 2],
    pub invoke_cooldown: f32,
    /// Remaining cooldowns indexed by `InvokerSpell as usize`.
    pub spell_cooldowns: [f32; InvokerSpell::COUNT],
    pub items: Vec<ItemSlotState>,
    pub courier: Option<CourierState>,
}

/// Allied hero state for full 5v5 observations (empty in 1v1 mid mode).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllyHeroState {
    pub hero_id: u16,
    pub entity_handle: u32,
    pub pos: Vec3,
    pub facing_rad: f32,
    pub hp: u32,
    pub max_hp: u32,
    pub mana: f32,
    pub max_mana: f32,
    pub level: u8,
    pub is_alive: bool,
    pub status_flags: StatusFlags,
    pub ult_cooldown: f32,
    pub tp_cooldown: f32,
    pub items: Vec<PublicItemState>,
}

/// Strictly Anti-Maphack enemy hero state.
///
/// Only contains fields legally visible to Invoker's team (updated when `m_iTaggedAsVisibleByTeam`
/// is set; frozen at last-known state with `time_since_last_seen` advancing while in Fog of War).
/// Hidden fields (Gold, XP, Stash, Ability/Item Cooldowns) are intentionally excluded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnemyHeroState {
    pub hero_id: u16,
    pub entity_handle: u32,
    pub visible: bool,
    pub time_since_last_seen: f32,
    pub pos: Vec3,
    pub facing_rad: f32,
    pub hp: u32,
    pub max_hp: u32,
    pub mana: f32,
    pub max_mana: f32,
    pub attack_damage: u16,
    pub armor: f32,
    pub attack_speed: f32,
    pub move_speed: u16,
    pub level: u8,
    pub is_alive: bool,
    pub is_attacking: bool,
    pub status_flags: StatusFlags,
    /// Publicly visible 6 main inventory slots only (no stash, no cooldowns).
    pub items: Vec<PublicItemState>,
}

/// Observation of a lane creep or summon inside mid lane / interaction radius.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CreepState {
    pub entity_handle: u32,
    pub affiliation: Affiliation,
    pub kind: CreepKind,
    pub pos: Vec3,
    pub hp: u32,
    pub max_hp: u32,
    pub is_attacking: bool,
}

/// Building classification for towers, barracks, and Ancient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructureKind {
    Tower { tier: u8 },
    MeleeBarracks,
    RangedBarracks,
    Ancient,
}

/// Observation of a tower, barracks, or Ancient structure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StructureState {
    pub entity_handle: u32,
    pub affiliation: Affiliation,
    pub kind: StructureKind,
    pub pos: Vec3,
    pub hp: u32,
    pub max_hp: u32,
    pub is_alive: bool,
    pub target_handle: Option<u32>,
}

/// In-flight ranged creep / tower / hero projectile for frame-accurate last-hit & deny timing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectileState {
    pub source_handle: u32,
    pub target_handle: u32,
    pub affiliation: Affiliation,
    pub pos: Vec3,
    pub move_speed: f32,
}

/// Observation of a spawned rune entity within vision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RuneState {
    pub entity_handle: u32,
    pub rune_type: RuneType,
    pub pos: Vec3,
}

/// Allied Observer / Sentry ward state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WardState {
    pub entity_handle: u32,
    pub is_sentry: bool,
    pub pos: Vec3,
    pub remaining_secs: f32,
}

/// Publicly observable Roshan information (never leaks the secret 8–11 min respawn timer).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct RoshanPublicState {
    pub time_since_died: Option<f32>,
    pub aegis_holder_handle: Option<u32>,
}

/// Offline-only ground truth used strictly by `normalizer` to compute training rewards.
///
/// Kept completely outside `TickState` so policy observations never see enemy Gold/XP.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PrivilegedTickTruth {
    pub tick: u32,
    pub invoker_gold: u32,
    pub enemy_mid_gold: Option<u32>,
    pub invoker_xp: u32,
    pub enemy_mid_xp: Option<u32>,
    pub team_net_worth_diff: i32,
    pub enemy_mid_hp_ratio: Option<f32>,
}

/// Per-tick reward decomposition and discounted Return-to-Go (RTG) for Decision Transformer training.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct RewardSignal {
    pub step_reward: f32,
    pub return_to_go: f32,
    pub gold_diff_delta: f32,
    pub xp_diff_delta: f32,
    pub last_hit_delta: i8,
    pub deny_delta: i8,
    pub harass_hp_delta: f32,
    pub kill_death_delta: i8,
}

/// Complete Fog-of-War-compliant observation at a single simulation tick (or sampled frame).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TickState {
    pub tick: u32,
    pub game_time_sec: f32,
    pub is_daytime: bool,
    pub invoker: InvokerState,
    pub allies: Vec<AllyHeroState>,
    /// Enemy hero snapshots (`enemies[0]` is enemy mid in 1v1 mid mode).
    pub enemies: Vec<EnemyHeroState>,
    pub creeps: Vec<CreepState>,
    pub structures: Vec<StructureState>,
    pub projectiles: Vec<ProjectileState>,
    pub runes: Vec<RuneState>,
    pub ally_wards: Vec<WardState>,
    pub ally_glyph_cooldown: f32,
    pub roshan: RoshanPublicState,
    pub reward: RewardSignal,
}
