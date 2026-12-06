use injoker_core::{
    ActionSubject, CanonicalAction, CanonicalActionKind, CanonicalItem, CanonicalTarget,
    InvokerSpell, MAX_TALENT_SLOTS, MinimapCoord, Orb, PolarCoord, RawUnitOrder, TickState, Vec3,
};

use crate::config::NormalizerConfig;
use crate::target::EntitySlotMap;

const ORDER_MOVE_TO_POSITION: i32 = 1;
const ORDER_MOVE_TO_TARGET: i32 = 2;
const ORDER_ATTACK_MOVE: i32 = 3;
const ORDER_ATTACK_TARGET: i32 = 4;
const ORDER_CAST_POSITION: i32 = 5;
const ORDER_CAST_TARGET: i32 = 6;
const ORDER_CAST_TARGET_TREE: i32 = 7;
const ORDER_CAST_NO_TARGET: i32 = 8;
const ORDER_CAST_TOGGLE: i32 = 9;
const ORDER_HOLD_POSITION: i32 = 10;
const ORDER_TRAIN_ABILITY: i32 = 11;
const ORDER_PICKUP_RUNE: i32 = 15;
const ORDER_PURCHASE_ITEM: i32 = 16;
const ORDER_CAST_TOGGLE_AUTO: i32 = 20;
const ORDER_STOP: i32 = 21;
const ORDER_MOVE_TO_DIRECTION: i32 = 28;
const ORDER_CAST_TOGGLE_ALT: i32 = 40;

/// Converts a raw `RawUnitOrder` into a slot-agnostic `CanonicalAction` using raw
/// asymmetric 5v5 coordinates (NO Dire->Radiant mirroring).
pub(crate) fn canonicalize_order(
    order: &RawUnitOrder,
    state: &TickState,
    slot_map: &EntitySlotMap,
    cfg: &NormalizerConfig,
) -> Option<CanonicalAction> {
    let invoker_pos = state.invoker.pos;

    match order.order_type {
        ORDER_MOVE_TO_POSITION => {
            let pos = order.position?;
            Some(make_positional_move(
                order.tick,
                CanonicalActionKind::MovePosition,
                CanonicalActionKind::MoveGlobal,
                invoker_pos,
                pos,
                cfg.local_move_radius,
                order.queue,
            ))
        }
        ORDER_MOVE_TO_DIRECTION => {
            let pos = order.position?;
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::MoveDirection,
                subject: ActionSubject::None,
                target: CanonicalTarget::Polar(PolarCoord::from_delta(
                    pos.x - invoker_pos.x,
                    pos.y - invoker_pos.y,
                )),
                queue: order.queue,
            })
        }
        ORDER_MOVE_TO_TARGET => {
            if let Some((_, target_pos)) = slot_map.resolve(order.target_index) {
                return Some(make_positional_move(
                    order.tick,
                    CanonicalActionKind::MovePosition,
                    CanonicalActionKind::MoveGlobal,
                    invoker_pos,
                    target_pos,
                    cfg.local_move_radius,
                    order.queue,
                ));
            }
            order.position.map(|pos| {
                make_positional_move(
                    order.tick,
                    CanonicalActionKind::MovePosition,
                    CanonicalActionKind::MoveGlobal,
                    invoker_pos,
                    pos,
                    cfg.local_move_radius,
                    order.queue,
                )
            })
        }
        ORDER_ATTACK_MOVE => {
            let pos = order.position?;
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::AttackMove,
                subject: ActionSubject::None,
                target: CanonicalTarget::Polar(PolarCoord::from_delta(
                    pos.x - invoker_pos.x,
                    pos.y - invoker_pos.y,
                )),
                queue: order.queue,
            })
        }
        ORDER_ATTACK_TARGET => {
            if let Some((target_ref, _)) = slot_map.resolve(order.target_index) {
                return Some(CanonicalAction {
                    tick: order.tick,
                    kind: CanonicalActionKind::AttackTarget,
                    subject: ActionSubject::None,
                    target: CanonicalTarget::Unit(target_ref),
                    queue: order.queue,
                });
            }
            order.position.map(|pos| CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::AttackMove,
                subject: ActionSubject::None,
                target: CanonicalTarget::Polar(PolarCoord::from_delta(
                    pos.x - invoker_pos.x,
                    pos.y - invoker_pos.y,
                )),
                queue: order.queue,
            })
        }
        ORDER_CAST_POSITION | ORDER_CAST_TARGET_TREE => {
            let subject = resolve_subject(order.resolved_ability_name.as_deref()?)?;
            let pos = order.position?;
            Some(make_cast_position(
                order.tick,
                subject,
                invoker_pos,
                pos,
                order.queue,
                cfg,
            ))
        }
        ORDER_CAST_TARGET => {
            let subject = resolve_subject(order.resolved_ability_name.as_deref()?)?;
            if let Some((target_ref, _)) = slot_map.resolve(order.target_index) {
                return Some(CanonicalAction {
                    tick: order.tick,
                    kind: CanonicalActionKind::CastTarget,
                    subject,
                    target: CanonicalTarget::Unit(target_ref),
                    queue: order.queue,
                });
            }
            order.position.map(|pos| {
                make_cast_position(order.tick, subject, invoker_pos, pos, order.queue, cfg)
            })
        }
        ORDER_CAST_NO_TARGET => {
            let subject = resolve_subject(order.resolved_ability_name.as_deref()?)?;
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::CastNoTarget,
                subject,
                target: CanonicalTarget::None,
                queue: order.queue,
            })
        }
        ORDER_CAST_TOGGLE | ORDER_CAST_TOGGLE_AUTO | ORDER_CAST_TOGGLE_ALT => {
            let subject = resolve_subject(order.resolved_ability_name.as_deref()?)?;
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::CastToggle,
                subject,
                target: CanonicalTarget::None,
                queue: order.queue,
            })
        }
        ORDER_HOLD_POSITION => Some(CanonicalAction {
            tick: order.tick,
            kind: CanonicalActionKind::HoldPosition,
            subject: ActionSubject::None,
            target: CanonicalTarget::None,
            queue: order.queue,
        }),
        ORDER_STOP => Some(CanonicalAction {
            tick: order.tick,
            kind: CanonicalActionKind::Stop,
            subject: ActionSubject::None,
            target: CanonicalTarget::None,
            queue: order.queue,
        }),
        ORDER_TRAIN_ABILITY => {
            let subject = resolve_subject(order.resolved_ability_name.as_deref()?)?;
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::UpgradeAbility,
                subject,
                target: CanonicalTarget::None,
                queue: order.queue,
            })
        }
        ORDER_PICKUP_RUNE => {
            if let Some((target_ref, _)) = slot_map.resolve(order.target_index)
                && matches!(target_ref, injoker_core::TargetRef::Rune(_))
            {
                return Some(CanonicalAction {
                    tick: order.tick,
                    kind: CanonicalActionKind::PickupRune,
                    subject: ActionSubject::None,
                    target: CanonicalTarget::Unit(target_ref),
                    queue: order.queue,
                });
            }
            order.position.map(|pos| {
                make_positional_move(
                    order.tick,
                    CanonicalActionKind::MovePosition,
                    CanonicalActionKind::MoveGlobal,
                    invoker_pos,
                    pos,
                    cfg.local_move_radius,
                    order.queue,
                )
            })
        }
        ORDER_PURCHASE_ITEM => {
            let item = order
                .resolved_ability_name
                .as_deref()
                .map(CanonicalItem::from_item_name)
                .unwrap_or_else(|| purchase_item_id_to_canonical(order.ability_index));
            Some(CanonicalAction {
                tick: order.tick,
                kind: CanonicalActionKind::BuyItem,
                subject: ActionSubject::Item(item),
                target: CanonicalTarget::None,
                queue: order.queue,
            })
        }
        _ => None,
    }
}

fn make_positional_move(
    tick: u32,
    local_kind: CanonicalActionKind,
    global_kind: CanonicalActionKind,
    invoker_pos: Vec3,
    target_pos: Vec3,
    local_radius: f32,
    queue: bool,
) -> CanonicalAction {
    let dx = target_pos.x - invoker_pos.x;
    let dy = target_pos.y - invoker_pos.y;
    if dx.hypot(dy) > local_radius {
        CanonicalAction {
            tick,
            kind: global_kind,
            subject: ActionSubject::None,
            target: CanonicalTarget::Minimap(MinimapCoord::from_world_pos(target_pos)),
            queue,
        }
    } else {
        CanonicalAction {
            tick,
            kind: local_kind,
            subject: ActionSubject::None,
            target: CanonicalTarget::Polar(PolarCoord::from_delta(dx, dy)),
            queue,
        }
    }
}

fn make_cast_position(
    tick: u32,
    subject: ActionSubject,
    invoker_pos: Vec3,
    target_pos: Vec3,
    queue: bool,
    cfg: &NormalizerConfig,
) -> CanonicalAction {
    let dx = target_pos.x - invoker_pos.x;
    let dy = target_pos.y - invoker_pos.y;
    let dist = dx.hypot(dy);

    let is_global_item = matches!(
        subject,
        ActionSubject::Item(CanonicalItem::TownPortalScroll | CanonicalItem::BootsOfTravel)
    );
    let is_global_sunstrike =
        matches!(subject, ActionSubject::Spell(InvokerSpell::SunStrike))
            && dist > cfg.local_sunstrike_radius;

    if is_global_item || is_global_sunstrike || dist > cfg.local_move_radius {
        CanonicalAction {
            tick,
            kind: CanonicalActionKind::CastGlobalPosition,
            subject,
            target: CanonicalTarget::Minimap(MinimapCoord::from_world_pos(target_pos)),
            queue,
        }
    } else {
        CanonicalAction {
            tick,
            kind: CanonicalActionKind::CastPosition,
            subject,
            target: CanonicalTarget::Polar(PolarCoord::from_delta(dx, dy)),
            queue,
        }
    }
}

pub(crate) fn resolve_subject(name: &str) -> Option<ActionSubject> {
    if let Some(orb) = Orb::from_ability_name(name) {
        return Some(ActionSubject::Orb(orb));
    }
    if name == "invoker_invoke" {
        return Some(ActionSubject::Invoke);
    }
    if let Some(spell) = InvokerSpell::from_ability_name(name) {
        return Some(ActionSubject::Spell(spell));
    }
    if name.starts_with("item_") {
        return Some(ActionSubject::Item(CanonicalItem::from_item_name(name)));
    }
    if name.starts_with("special_bonus_") {
        return Some(ActionSubject::Talent(talent_slot_from_name(name)));
    }
    None
}

fn talent_slot_from_name(name: &str) -> u8 {
    match name {
        "special_bonus_unique_invoker_ice_wall_dps" => 0,
        "special_bonus_unique_invoker_3" => 1,
        "special_bonus_unique_invoker_5" => 2,
        "special_bonus_unique_invoker_9" => 3,
        "special_bonus_unique_invoker_13" => 4,
        "special_bonus_unique_invoker_forged_spirit_armor_reduction" => 5,
        "special_bonus_unique_invoker_2" => 6,
        "special_bonus_unique_invoker_additional_chaos_meteors" => 7,
        other => {
            let hash = other
                .bytes()
                .fold(2_166_136_261u32, |acc, b| (acc ^ u32::from(b)).wrapping_mul(16_777_619));
            (hash % u32::from(MAX_TALENT_SLOTS)) as u8
        }
    }
}

/// Maps numeric Dota 2 item ability IDs seen in `DOTA_UNIT_ORDER_PURCHASE_ITEM`
/// (`ability_index`) onto the 35 canonical Invoker items + `OtherActive`.
pub(crate) fn purchase_item_id_to_canonical(item_id: i32) -> CanonicalItem {
    match item_id {
        44 | 241 => CanonicalItem::Tango,
        39 => CanonicalItem::HealingSalve,
        38 => CanonicalItem::Clarity,
        216 => CanonicalItem::EnchantedMango,
        237 => CanonicalItem::FaerieFire,
        16 => CanonicalItem::IronBranch,
        34 | 36 => CanonicalItem::MagicWand,
        41 => CanonicalItem::Bottle,
        42 | 218 => CanonicalItem::ObserverWard,
        43 => CanonicalItem::SentryWard,
        40 => CanonicalItem::DustOfAppearance,
        188 => CanonicalItem::SmokeOfDeceit,
        46 => CanonicalItem::TownPortalScroll,
        50 => CanonicalItem::PhaseBoots,
        63 => CanonicalItem::PowerTreads,
        48 | 220 => CanonicalItem::BootsOfTravel,
        65 => CanonicalItem::HandOfMidas,
        92 => CanonicalItem::UrnOfShadows,
        267 => CanonicalItem::SpiritVessel,
        534 => CanonicalItem::WitchBlade,
        1806 => CanonicalItem::Parasma,
        206 => CanonicalItem::RodOfAtos,
        1466 => CanonicalItem::Gleipnir,
        102 => CanonicalItem::ForceStaff,
        263 => CanonicalItem::HurricanePike,
        100 => CanonicalItem::EulsScepter,
        610 => CanonicalItem::WindWaker,
        1 | 600 | 603 | 604 => CanonicalItem::BlinkDagger,
        98 => CanonicalItem::OrchidMalevolence,
        250 => CanonicalItem::Bloodthorn,
        116 => CanonicalItem::BlackKingBar,
        123 => CanonicalItem::LinkensSphere,
        96 => CanonicalItem::ScytheOfVyse,
        110 => CanonicalItem::RefresherOrb,
        119 => CanonicalItem::ShivasGuard,
        _ => CanonicalItem::OtherActive,
    }
}
