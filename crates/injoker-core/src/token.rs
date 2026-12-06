use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::action::{
    ActionSubject, CanonicalAction, CanonicalActionKind, CanonicalTarget, TargetRef,
};
use crate::constants::{MINIMAP_GRID_SIZE, POLAR_ANGLE_BINS, POLAR_DIST_BINS};
use crate::state::{CanonicalItem, InvokerSpell, Orb};

/// Errors produced when validating or emitting autoregressive action token sequences.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TokenGrammarError {
    #[error("unexpected token {token:?} in grammar state {state:?}")]
    UnexpectedToken {
        state: GrammarState,
        token: ActionToken,
    },
    #[error("token parameter out of vocabulary bounds: {0}")]
    OutOfRange(&'static str),
    #[error("invalid canonical action combination for {kind:?}: subject={subject:?}, target={target:?}")]
    InvalidCanonicalAction {
        kind: CanonicalActionKind,
        subject: ActionSubject,
        target: CanonicalTarget,
    },
}

/// Run-length delay tokens compressing consecutive `NoOp` ticks.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DelayToken {
    Wait1 = 0,
    Wait2 = 1,
    Wait4 = 2,
    Wait8 = 3,
    Wait16 = 4,
}

impl DelayToken {
    pub const COUNT: usize = 5;

    pub const fn ticks(self) -> u32 {
        match self {
            Self::Wait1 => 1,
            Self::Wait2 => 2,
            Self::Wait4 => 4,
            Self::Wait8 => 8,
            Self::Wait16 => 16,
        }
    }

    pub const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Self::Wait1),
            1 => Some(Self::Wait2),
            2 => Some(Self::Wait4),
            3 => Some(Self::Wait8),
            4 => Some(Self::Wait16),
            _ => None,
        }
    }

    /// Encodes a run of `ticks` consecutive `NoOp` frames using greedy binary decomposition
    /// over `WAIT_16`, `WAIT_8`, `WAIT_4`, `WAIT_2`, `WAIT_1`.
    pub fn encode_noop_run(mut ticks: u32) -> Vec<Self> {
        const TABLE: [(u32, DelayToken); 5] = [
            (16, DelayToken::Wait16),
            (8, DelayToken::Wait8),
            (4, DelayToken::Wait4),
            (2, DelayToken::Wait2),
            (1, DelayToken::Wait1),
        ];

        let mut out = Vec::new();
        for (len, tok) in TABLE {
            while ticks >= len {
                out.push(tok);
                ticks -= len;
            }
        }
        out
    }
}

/// Non-`NoOp` action-type tokens opening an action phrase in `[ActionType] -> [Spell/Item] -> [Pos/Target]`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionTypeToken {
    MovePosition = 0,
    MoveDirection = 1,
    MoveGlobal = 2,
    AttackMove = 3,
    AttackTarget = 4,
    CastNoTarget = 5,
    CastPosition = 6,
    CastGlobalPosition = 7,
    CastTarget = 8,
    CastToggle = 9,
    BuyItem = 10,
    Stop = 11,
    HoldPosition = 12,
    UpgradeAbility = 13,
    PickupRune = 14,
}

impl ActionTypeToken {
    pub const COUNT: usize = 15;

    pub const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Self::MovePosition),
            1 => Some(Self::MoveDirection),
            2 => Some(Self::MoveGlobal),
            3 => Some(Self::AttackMove),
            4 => Some(Self::AttackTarget),
            5 => Some(Self::CastNoTarget),
            6 => Some(Self::CastPosition),
            7 => Some(Self::CastGlobalPosition),
            8 => Some(Self::CastTarget),
            9 => Some(Self::CastToggle),
            10 => Some(Self::BuyItem),
            11 => Some(Self::Stop),
            12 => Some(Self::HoldPosition),
            13 => Some(Self::UpgradeAbility),
            14 => Some(Self::PickupRune),
            _ => None,
        }
    }

    pub const fn from_kind(kind: CanonicalActionKind) -> Option<Self> {
        match kind {
            CanonicalActionKind::NoOp => None,
            CanonicalActionKind::MovePosition => Some(Self::MovePosition),
            CanonicalActionKind::MoveDirection => Some(Self::MoveDirection),
            CanonicalActionKind::MoveGlobal => Some(Self::MoveGlobal),
            CanonicalActionKind::AttackMove => Some(Self::AttackMove),
            CanonicalActionKind::AttackTarget => Some(Self::AttackTarget),
            CanonicalActionKind::CastNoTarget => Some(Self::CastNoTarget),
            CanonicalActionKind::CastPosition => Some(Self::CastPosition),
            CanonicalActionKind::CastGlobalPosition => Some(Self::CastGlobalPosition),
            CanonicalActionKind::CastTarget => Some(Self::CastTarget),
            CanonicalActionKind::CastToggle => Some(Self::CastToggle),
            CanonicalActionKind::BuyItem => Some(Self::BuyItem),
            CanonicalActionKind::Stop => Some(Self::Stop),
            CanonicalActionKind::HoldPosition => Some(Self::HoldPosition),
            CanonicalActionKind::UpgradeAbility => Some(Self::UpgradeAbility),
            CanonicalActionKind::PickupRune => Some(Self::PickupRune),
        }
    }
}

/// Capacity bounds for `TargetRef` and subject slots in the flat token vocabulary.
pub const MAX_ALLY_HERO_SLOTS: u8 = 4;
pub const MAX_ENEMY_HERO_SLOTS: u8 = 5;
pub const MAX_ALLY_CREEP_SLOTS: u8 = 16;
pub const MAX_ENEMY_CREEP_SLOTS: u8 = 16;
pub const MAX_ALLY_STRUCTURE_SLOTS: u8 = 4;
pub const MAX_ENEMY_STRUCTURE_SLOTS: u8 = 4;
pub const MAX_RUNE_SLOTS: u8 = 2;
pub const MAX_FORGE_SPIRIT_SLOTS: u8 = 2;
pub const MAX_TALENT_SLOTS: u8 = 8;

/// Discrete autoregressive action vocabulary (`VOCAB_SIZE = 247`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionToken {
    Pad,
    Bos,
    Eos,
    Delay(DelayToken),
    ActionType(ActionTypeToken),
    Orb(Orb),
    Invoke,
    Spell(InvokerSpell),
    Item(CanonicalItem),
    Talent(u8),
    PolarAngle(u8),
    PolarDist(u8),
    MinimapX(u8),
    MinimapY(u8),
    Target(TargetRef),
}

impl ActionToken {
    pub const VOCAB_SIZE: u16 = 247;

    const PAD_ID: u16 = 0;
    const BOS_ID: u16 = 1;
    const EOS_ID: u16 = 2;
    const DELAY_START: u16 = 3;
    const ACTION_TYPE_START: u16 = 8;
    const ORB_START: u16 = 23;
    const INVOKE_ID: u16 = 26;
    const SPELL_START: u16 = 27;
    const ITEM_START: u16 = 37;
    const TALENT_START: u16 = 73;
    const POLAR_ANGLE_START: u16 = 81;
    const POLAR_DIST_START: u16 = 113;
    const MINIMAP_X_START: u16 = 129;
    const MINIMAP_Y_START: u16 = 161;
    const SELF_HERO_ID: u16 = 193;
    const ALLY_HERO_START: u16 = 194;
    const ENEMY_HERO_START: u16 = 198;
    const ALLY_CREEP_START: u16 = 203;
    const ENEMY_CREEP_START: u16 = 219;
    const ALLY_STRUCTURE_START: u16 = 235;
    const ENEMY_STRUCTURE_START: u16 = 239;
    const RUNE_START: u16 = 243;
    const FORGE_SPIRIT_START: u16 = 245;

    /// Validates that indexed variants lie within the discrete vocabulary bounds.
    pub const fn validate(self) -> Result<Self, TokenGrammarError> {
        match self {
            Self::Talent(idx) if idx >= MAX_TALENT_SLOTS => {
                Err(TokenGrammarError::OutOfRange("Talent index must be < 8"))
            }
            Self::PolarAngle(bin) if bin >= POLAR_ANGLE_BINS => {
                Err(TokenGrammarError::OutOfRange("PolarAngle bin must be < 32"))
            }
            Self::PolarDist(bin) if bin >= POLAR_DIST_BINS => {
                Err(TokenGrammarError::OutOfRange("PolarDist bin must be < 16"))
            }
            Self::MinimapX(bin) if bin >= MINIMAP_GRID_SIZE => {
                Err(TokenGrammarError::OutOfRange("MinimapX bin must be < 32"))
            }
            Self::MinimapY(bin) if bin >= MINIMAP_GRID_SIZE => {
                Err(TokenGrammarError::OutOfRange("MinimapY bin must be < 32"))
            }
            Self::Target(TargetRef::AllyHero(idx)) if idx >= MAX_ALLY_HERO_SLOTS => {
                Err(TokenGrammarError::OutOfRange("AllyHero index must be < 4"))
            }
            Self::Target(TargetRef::EnemyHero(idx)) if idx >= MAX_ENEMY_HERO_SLOTS => {
                Err(TokenGrammarError::OutOfRange("EnemyHero index must be < 5"))
            }
            Self::Target(TargetRef::AllyCreep(idx)) if idx >= MAX_ALLY_CREEP_SLOTS => {
                Err(TokenGrammarError::OutOfRange("AllyCreep index must be < 16"))
            }
            Self::Target(TargetRef::EnemyCreep(idx)) if idx >= MAX_ENEMY_CREEP_SLOTS => Err(
                TokenGrammarError::OutOfRange("EnemyCreep index must be < 16"),
            ),
            Self::Target(TargetRef::AllyStructure(idx)) if idx >= MAX_ALLY_STRUCTURE_SLOTS => Err(
                TokenGrammarError::OutOfRange("AllyStructure index must be < 4"),
            ),
            Self::Target(TargetRef::EnemyStructure(idx)) if idx >= MAX_ENEMY_STRUCTURE_SLOTS => {
                Err(TokenGrammarError::OutOfRange(
                    "EnemyStructure index must be < 4",
                ))
            }
            Self::Target(TargetRef::Rune(idx)) if idx >= MAX_RUNE_SLOTS => {
                Err(TokenGrammarError::OutOfRange("Rune index must be < 2"))
            }
            Self::Target(TargetRef::ForgeSpirit(idx)) if idx >= MAX_FORGE_SPIRIT_SLOTS => Err(
                TokenGrammarError::OutOfRange("ForgeSpirit index must be < 2"),
            ),
            _ => Ok(self),
        }
    }

    /// Maps the token to its bijective integer ID in `0..VOCAB_SIZE`.
    pub const fn to_id(self) -> u16 {
        match self {
            Self::Pad => Self::PAD_ID,
            Self::Bos => Self::BOS_ID,
            Self::Eos => Self::EOS_ID,
            Self::Delay(d) => Self::DELAY_START + (d as u16),
            Self::ActionType(a) => Self::ACTION_TYPE_START + (a as u16),
            Self::Orb(o) => Self::ORB_START + (o as u16),
            Self::Invoke => Self::INVOKE_ID,
            Self::Spell(s) => Self::SPELL_START + (s as u16),
            Self::Item(i) => Self::ITEM_START + (i as u16),
            Self::Talent(idx) => Self::TALENT_START + (clamp_max(idx, MAX_TALENT_SLOTS) as u16),
            Self::PolarAngle(bin) => {
                Self::POLAR_ANGLE_START + (clamp_max(bin, POLAR_ANGLE_BINS) as u16)
            }
            Self::PolarDist(bin) => {
                Self::POLAR_DIST_START + (clamp_max(bin, POLAR_DIST_BINS) as u16)
            }
            Self::MinimapX(bin) => {
                Self::MINIMAP_X_START + (clamp_max(bin, MINIMAP_GRID_SIZE) as u16)
            }
            Self::MinimapY(bin) => {
                Self::MINIMAP_Y_START + (clamp_max(bin, MINIMAP_GRID_SIZE) as u16)
            }
            Self::Target(t) => match t {
                TargetRef::SelfHero => Self::SELF_HERO_ID,
                TargetRef::AllyHero(idx) => {
                    Self::ALLY_HERO_START + (clamp_max(idx, MAX_ALLY_HERO_SLOTS) as u16)
                }
                TargetRef::EnemyHero(idx) => {
                    Self::ENEMY_HERO_START + (clamp_max(idx, MAX_ENEMY_HERO_SLOTS) as u16)
                }
                TargetRef::AllyCreep(idx) => {
                    Self::ALLY_CREEP_START + (clamp_max(idx, MAX_ALLY_CREEP_SLOTS) as u16)
                }
                TargetRef::EnemyCreep(idx) => {
                    Self::ENEMY_CREEP_START + (clamp_max(idx, MAX_ENEMY_CREEP_SLOTS) as u16)
                }
                TargetRef::AllyStructure(idx) => {
                    Self::ALLY_STRUCTURE_START + (clamp_max(idx, MAX_ALLY_STRUCTURE_SLOTS) as u16)
                }
                TargetRef::EnemyStructure(idx) => {
                    Self::ENEMY_STRUCTURE_START + (clamp_max(idx, MAX_ENEMY_STRUCTURE_SLOTS) as u16)
                }
                TargetRef::Rune(idx) => Self::RUNE_START + (clamp_max(idx, MAX_RUNE_SLOTS) as u16),
                TargetRef::ForgeSpirit(idx) => {
                    Self::FORGE_SPIRIT_START + (clamp_max(idx, MAX_FORGE_SPIRIT_SLOTS) as u16)
                }
            },
        }
    }

    /// Reconstructs an `ActionToken` from a vocabulary ID in `0..VOCAB_SIZE`.
    pub const fn from_id(id: u16) -> Option<Self> {
        match id {
            Self::PAD_ID => Some(Self::Pad),
            Self::BOS_ID => Some(Self::Bos),
            Self::EOS_ID => Some(Self::Eos),
            3..=7 => match DelayToken::from_index((id - Self::DELAY_START) as u8) {
                Some(d) => Some(Self::Delay(d)),
                None => None,
            },
            8..=22 => match ActionTypeToken::from_index((id - Self::ACTION_TYPE_START) as u8) {
                Some(a) => Some(Self::ActionType(a)),
                None => None,
            },
            23..=25 => match Orb::from_index((id - Self::ORB_START) as u8) {
                Some(o) => Some(Self::Orb(o)),
                None => None,
            },
            Self::INVOKE_ID => Some(Self::Invoke),
            27..=36 => match InvokerSpell::from_index((id - Self::SPELL_START) as u8) {
                Some(s) => Some(Self::Spell(s)),
                None => None,
            },
            37..=72 => match CanonicalItem::from_index((id - Self::ITEM_START) as u8) {
                Some(i) => Some(Self::Item(i)),
                None => None,
            },
            73..=80 => Some(Self::Talent((id - Self::TALENT_START) as u8)),
            81..=112 => Some(Self::PolarAngle((id - Self::POLAR_ANGLE_START) as u8)),
            113..=128 => Some(Self::PolarDist((id - Self::POLAR_DIST_START) as u8)),
            129..=160 => Some(Self::MinimapX((id - Self::MINIMAP_X_START) as u8)),
            161..=192 => Some(Self::MinimapY((id - Self::MINIMAP_Y_START) as u8)),
            Self::SELF_HERO_ID => Some(Self::Target(TargetRef::SelfHero)),
            194..=197 => Some(Self::Target(TargetRef::AllyHero(
                (id - Self::ALLY_HERO_START) as u8,
            ))),
            198..=202 => Some(Self::Target(TargetRef::EnemyHero(
                (id - Self::ENEMY_HERO_START) as u8,
            ))),
            203..=218 => Some(Self::Target(TargetRef::AllyCreep(
                (id - Self::ALLY_CREEP_START) as u8,
            ))),
            219..=234 => Some(Self::Target(TargetRef::EnemyCreep(
                (id - Self::ENEMY_CREEP_START) as u8,
            ))),
            235..=238 => Some(Self::Target(TargetRef::AllyStructure(
                (id - Self::ALLY_STRUCTURE_START) as u8,
            ))),
            239..=242 => Some(Self::Target(TargetRef::EnemyStructure(
                (id - Self::ENEMY_STRUCTURE_START) as u8,
            ))),
            243..=244 => Some(Self::Target(TargetRef::Rune((id - Self::RUNE_START) as u8))),
            245..=246 => Some(Self::Target(TargetRef::ForgeSpirit(
                (id - Self::FORGE_SPIRIT_START) as u8,
            ))),
            _ => None,
        }
    }
}

const fn clamp_max(val: u8, limit: u8) -> u8 {
    if val < limit { val } else { limit - 1 }
}

/// Post-subject continuation required by the autoregressive action grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FollowUp {
    Done,
    Polar,
    Minimap,
    Target,
}

/// Finite-state machine enforcing `[ActionType] -> [Spell/Item] -> [Pos/Target]` during
/// both dataset validation and constrained model decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GrammarState {
    #[default]
    ExpectActionOrWait,
    ExpectSubject {
        follow_up: FollowUp,
    },
    ExpectPolarAngle,
    ExpectPolarDist,
    ExpectMinimapX,
    ExpectMinimapY,
    ExpectTarget,
}

impl GrammarState {
    /// Transitions the grammar FSM given `token`, returning an error on invalid structure.
    pub fn advance(self, token: ActionToken) -> Result<Self, TokenGrammarError> {
        let token = token.validate()?;
        match (self, token) {
            (Self::ExpectActionOrWait, ActionToken::Bos | ActionToken::Eos) => {
                Ok(Self::ExpectActionOrWait)
            }
            (Self::ExpectActionOrWait, ActionToken::Delay(_)) => Ok(Self::ExpectActionOrWait),
            (Self::ExpectActionOrWait, ActionToken::ActionType(kind)) => match kind {
                ActionTypeToken::Stop | ActionTypeToken::HoldPosition => Ok(Self::ExpectActionOrWait),
                ActionTypeToken::MovePosition
                | ActionTypeToken::MoveDirection
                | ActionTypeToken::AttackMove => Ok(Self::ExpectPolarAngle),
                ActionTypeToken::MoveGlobal => Ok(Self::ExpectMinimapX),
                ActionTypeToken::AttackTarget | ActionTypeToken::PickupRune => {
                    Ok(Self::ExpectTarget)
                }
                ActionTypeToken::CastNoTarget
                | ActionTypeToken::CastToggle
                | ActionTypeToken::BuyItem
                | ActionTypeToken::UpgradeAbility => Ok(Self::ExpectSubject {
                    follow_up: FollowUp::Done,
                }),
                ActionTypeToken::CastPosition => Ok(Self::ExpectSubject {
                    follow_up: FollowUp::Polar,
                }),
                ActionTypeToken::CastGlobalPosition => Ok(Self::ExpectSubject {
                    follow_up: FollowUp::Minimap,
                }),
                ActionTypeToken::CastTarget => Ok(Self::ExpectSubject {
                    follow_up: FollowUp::Target,
                }),
            },
            (
                Self::ExpectSubject { follow_up },
                ActionToken::Orb(_)
                | ActionToken::Invoke
                | ActionToken::Spell(_)
                | ActionToken::Item(_)
                | ActionToken::Talent(_),
            ) => match follow_up {
                FollowUp::Done => Ok(Self::ExpectActionOrWait),
                FollowUp::Polar => Ok(Self::ExpectPolarAngle),
                FollowUp::Minimap => Ok(Self::ExpectMinimapX),
                FollowUp::Target => Ok(Self::ExpectTarget),
            },
            (Self::ExpectPolarAngle, ActionToken::PolarAngle(_)) => Ok(Self::ExpectPolarDist),
            (Self::ExpectPolarDist, ActionToken::PolarDist(_)) => Ok(Self::ExpectActionOrWait),
            (Self::ExpectMinimapX, ActionToken::MinimapX(_)) => Ok(Self::ExpectMinimapY),
            (Self::ExpectMinimapY, ActionToken::MinimapY(_)) => Ok(Self::ExpectActionOrWait),
            (Self::ExpectTarget, ActionToken::Target(_)) => Ok(Self::ExpectActionOrWait),
            _ => Err(TokenGrammarError::UnexpectedToken { state: self, token }),
        }
    }

    /// Returns `true` if `token` is syntactically valid in the current FSM state.
    pub fn is_allowed(self, token: ActionToken) -> bool {
        self.advance(token).is_ok()
    }
}

fn subject_to_token(subject: ActionSubject) -> Option<ActionToken> {
    match subject {
        ActionSubject::None => None,
        ActionSubject::Orb(o) => Some(ActionToken::Orb(o)),
        ActionSubject::Invoke => Some(ActionToken::Invoke),
        ActionSubject::Spell(s) => Some(ActionToken::Spell(s)),
        ActionSubject::Item(i) => Some(ActionToken::Item(i)),
        ActionSubject::Talent(idx) => Some(ActionToken::Talent(idx)),
    }
}

fn invalid_action(action: &CanonicalAction) -> TokenGrammarError {
    TokenGrammarError::InvalidCanonicalAction {
        kind: action.kind,
        subject: action.subject,
        target: action.target,
    }
}

/// Converts a single `CanonicalAction` into an autoregressive token phrase.
///
/// Returns `Ok(None)` for `CanonicalActionKind::NoOp` (caller compresses consecutive `NoOp`
/// ticks into `DelayToken` runs).
pub fn tokenize_action(action: &CanonicalAction) -> Result<Option<Vec<ActionToken>>, TokenGrammarError> {
    if action.kind == CanonicalActionKind::NoOp {
        return Ok(None);
    }

    let action_type =
        ActionTypeToken::from_kind(action.kind).ok_or_else(|| invalid_action(action))?;

    let mut tokens = Vec::with_capacity(4);
    tokens.push(ActionToken::ActionType(action_type));

    match action.kind {
        CanonicalActionKind::Stop | CanonicalActionKind::HoldPosition => {
            if action.subject != ActionSubject::None || action.target != CanonicalTarget::None {
                return Err(invalid_action(action));
            }
        }
        CanonicalActionKind::MovePosition
        | CanonicalActionKind::MoveDirection
        | CanonicalActionKind::AttackMove => {
            let CanonicalTarget::Polar(polar) = action.target else {
                return Err(invalid_action(action));
            };
            if action.subject != ActionSubject::None {
                return Err(invalid_action(action));
            }
            tokens.push(ActionToken::PolarAngle(polar.angle_bin));
            tokens.push(ActionToken::PolarDist(polar.distance_bin));
        }
        CanonicalActionKind::MoveGlobal => {
            let CanonicalTarget::Minimap(coord) = action.target else {
                return Err(invalid_action(action));
            };
            if action.subject != ActionSubject::None {
                return Err(invalid_action(action));
            }
            tokens.push(ActionToken::MinimapX(coord.x_bin));
            tokens.push(ActionToken::MinimapY(coord.y_bin));
        }
        CanonicalActionKind::AttackTarget | CanonicalActionKind::PickupRune => {
            let CanonicalTarget::Unit(unit) = action.target else {
                return Err(invalid_action(action));
            };
            if action.subject != ActionSubject::None {
                return Err(invalid_action(action));
            }
            tokens.push(ActionToken::Target(unit));
        }
        CanonicalActionKind::CastNoTarget
        | CanonicalActionKind::CastToggle
        | CanonicalActionKind::UpgradeAbility => {
            let Some(subject_tok) = subject_to_token(action.subject) else {
                return Err(invalid_action(action));
            };
            if action.target != CanonicalTarget::None {
                return Err(invalid_action(action));
            }
            tokens.push(subject_tok);
        }
        CanonicalActionKind::BuyItem => {
            let ActionSubject::Item(item) = action.subject else {
                return Err(invalid_action(action));
            };
            if action.target != CanonicalTarget::None {
                return Err(invalid_action(action));
            }
            tokens.push(ActionToken::Item(item));
        }
        CanonicalActionKind::CastPosition => {
            let Some(subject_tok) = subject_to_token(action.subject) else {
                return Err(invalid_action(action));
            };
            let CanonicalTarget::Polar(polar) = action.target else {
                return Err(invalid_action(action));
            };
            tokens.push(subject_tok);
            tokens.push(ActionToken::PolarAngle(polar.angle_bin));
            tokens.push(ActionToken::PolarDist(polar.distance_bin));
        }
        CanonicalActionKind::CastGlobalPosition => {
            let Some(subject_tok) = subject_to_token(action.subject) else {
                return Err(invalid_action(action));
            };
            let CanonicalTarget::Minimap(coord) = action.target else {
                return Err(invalid_action(action));
            };
            tokens.push(subject_tok);
            tokens.push(ActionToken::MinimapX(coord.x_bin));
            tokens.push(ActionToken::MinimapY(coord.y_bin));
        }
        CanonicalActionKind::CastTarget => {
            let Some(subject_tok) = subject_to_token(action.subject) else {
                return Err(invalid_action(action));
            };
            let CanonicalTarget::Unit(unit) = action.target else {
                return Err(invalid_action(action));
            };
            tokens.push(subject_tok);
            tokens.push(ActionToken::Target(unit));
        }
        CanonicalActionKind::NoOp => unreachable!(),
    }

    let mut state = GrammarState::ExpectActionOrWait;
    for &tok in &tokens {
        state = state.advance(tok)?;
    }
    debug_assert_eq!(state, GrammarState::ExpectActionOrWait);

    Ok(Some(tokens))
}
