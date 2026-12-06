use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::Path;

use arrow_array::{
    BooleanArray, FixedSizeListArray, Float32Array, Int8Array, Int16Array, ListArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::DataType;
use injoker_core::{ActionToken, GrammarState};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::ExportError;
use crate::schema::{
    ALLY_HERO_FEATURE_DIM, COURIER_FEATURE_DIM, CREEP_FEATURE_DIM, ENEMY_HERO_FEATURE_DIM,
    FORGE_SPIRIT_FEATURE_DIM, HERO_PUBLIC_ITEM_SLOTS, INVOKER_ITEM_FEATURE_DIM,
    PROJECTILE_FEATURE_DIM, RUNE_FEATURE_DIM, STRUCTURE_FEATURE_DIM, WARD_FEATURE_DIM,
};
use crate::writer::action_kind_name;

/// Aggregated token counts grouped by semantic token family.
#[derive(Debug, Clone, Default)]
pub struct TokenCategoryCounts {
    pub delay_tokens: usize,
    pub action_type_tokens: usize,
    pub orb_tokens: usize,
    pub invoke_tokens: usize,
    pub spell_tokens: usize,
    pub item_tokens: usize,
    pub talent_tokens: usize,
    pub polar_coord_tokens: usize,
    pub minimap_coord_tokens: usize,
    pub target_tokens: usize,
}

/// Decoded single-row sample read straight back from a Parquet file for sanity inspection.
#[derive(Debug, Clone)]
pub struct ParquetRowSample {
    pub match_id: u64,
    pub step_idx: u32,
    pub tick: u32,
    pub game_time_sec: f32,
    pub team_id: u8,
    pub inv_pos: [f32; 3],
    pub inv_facing_rad: f32,
    pub inv_hp: u32,
    pub inv_max_hp: u32,
    pub inv_mana: f32,
    pub inv_max_mana: f32,
    pub inv_level: u8,
    pub inv_orb_levels: [u8; 3],
    pub inv_active_orbs: [i8; 3],
    pub inv_invoked_slots: [i8; 2],
    pub enemy_mid_summary: Option<String>,
    pub present_ally_creeps: usize,
    pub present_enemy_creeps: usize,
    pub action_kind: String,
    pub delay_ticks: u32,
    pub decoded_tokens: Vec<String>,
    pub step_reward: f32,
    pub return_to_go: f32,
}

/// Verification summary read directly back from an exported `.parquet` file.
#[derive(Debug, Clone)]
pub struct ParquetInspectionReport {
    pub file_bytes: u64,
    pub num_rows: usize,
    pub num_columns: usize,
    pub fsm_valid_rows: usize,
    pub fsm_invalid_rows: usize,
    pub total_tokens: usize,
    pub categories: TokenCategoryCounts,
    pub top_tokens: Vec<(String, usize)>,
    pub action_kind_counts: BTreeMap<String, usize>,
    pub rtg_min: f32,
    pub rtg_max: f32,
    pub rtg_mean: f32,
    pub rtg_first: f32,
    pub rtg_last: f32,
    pub step_reward_sum: f32,
    pub sample_row: Option<ParquetRowSample>,
}

impl ParquetInspectionReport {
    pub fn fsm_valid_pct(&self) -> f64 {
        if self.num_rows == 0 {
            100.0
        } else {
            (self.fsm_valid_rows as f64) * 100.0 / (self.num_rows as f64)
        }
    }
}

/// Reads back an exported `.parquet` file, verifies 100% of token phrases under the
/// autoregressive `GrammarState` FSM, computes token & RTG statistics, and extracts one concrete sample row.
pub fn inspect_parquet_file(path: &Path) -> Result<ParquetInspectionReport, ExportError> {
    let file_bytes = fs::metadata(path)?.len();
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| ExportError::Format(e.to_string()))?;
    let num_columns = builder.schema().fields().len();
    let reader = builder
        .build()
        .map_err(|e| ExportError::Format(e.to_string()))?;

    let mut num_rows = 0usize;
    let mut fsm_valid_rows = 0usize;
    let mut fsm_invalid_rows = 0usize;
    let mut total_tokens = 0usize;
    let mut categories = TokenCategoryCounts::default();
    let mut token_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut action_kind_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut rtg_min = f32::INFINITY;
    let mut rtg_max = f32::NEG_INFINITY;
    let mut rtg_sum = 0.0f64;
    let mut rtg_first = 0.0f32;
    let mut rtg_last = 0.0f32;
    let mut step_reward_sum = 0.0f64;
    let mut sample_row: Option<ParquetRowSample> = None;
    let mut best_sample_score: Option<u8> = None;

    for batch_res in reader {
        let batch = batch_res.map_err(|e| ExportError::Format(e.to_string()))?;
        let rows = batch.num_rows();

        let match_ids = col_as::<UInt64Array>(&batch, "match_id")?;
        let step_idxs = col_as::<UInt32Array>(&batch, "step_idx")?;
        let ticks = col_as::<UInt32Array>(&batch, "tick")?;
        let times = col_as::<Float32Array>(&batch, "game_time_sec")?;
        let team_ids = col_as::<UInt8Array>(&batch, "team_id")?;
        let inv_pos = col_as::<FixedSizeListArray>(&batch, "inv_pos")?;
        let inv_facing = col_as::<Float32Array>(&batch, "inv_facing_rad")?;
        let inv_hp = col_as::<UInt32Array>(&batch, "inv_hp")?;
        let inv_max_hp = col_as::<UInt32Array>(&batch, "inv_max_hp")?;
        let inv_mana = col_as::<Float32Array>(&batch, "inv_mana")?;
        let inv_max_mana = col_as::<Float32Array>(&batch, "inv_max_mana")?;
        let inv_lvl = col_as::<UInt8Array>(&batch, "inv_level")?;
        let inv_orb_lvls = col_as::<FixedSizeListArray>(&batch, "inv_orb_levels")?;
        let inv_active_orbs = col_as::<FixedSizeListArray>(&batch, "inv_active_orbs")?;
        let inv_slots = col_as::<FixedSizeListArray>(&batch, "inv_invoked_slots")?;
        let enemies_f = col_as::<FixedSizeListArray>(&batch, "enemies_features")?;
        let ally_creeps_f = col_as::<FixedSizeListArray>(&batch, "ally_creeps_features")?;
        let enemy_creeps_f = col_as::<FixedSizeListArray>(&batch, "enemy_creeps_features")?;
        let action_kinds = col_as::<UInt8Array>(&batch, "action_kind")?;
        let _action_queue = col_as::<BooleanArray>(&batch, "action_queue")?;
        let delay_ticks = col_as::<UInt32Array>(&batch, "delay_ticks")?;
        let token_lists = col_as::<ListArray>(&batch, "action_token_ids")?;
        let step_rewards = col_as::<Float32Array>(&batch, "step_reward")?;
        let rtgs = col_as::<Float32Array>(&batch, "return_to_go")?;

        for row in 0..rows {
            let sr = step_rewards.value(row);
            let rtg = rtgs.value(row);
            if num_rows == 0 {
                rtg_first = rtg;
            }
            rtg_last = rtg;
            rtg_min = rtg_min.min(rtg);
            rtg_max = rtg_max.max(rtg);
            rtg_sum += f64::from(rtg);
            step_reward_sum += f64::from(sr);
            num_rows += 1;

            let kind_name = action_kind_name(action_kinds.value(row)).to_owned();
            *action_kind_counts.entry(kind_name.clone()).or_insert(0) += 1;

            let tok_arr = token_lists.value(row);
            let tok_u16 = tok_arr
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| ExportError::Format("action_token_ids child must be UInt16".into()))?;

            let mut fsm = GrammarState::ExpectActionOrWait;
            let mut row_valid = !tok_u16.is_empty();
            let mut decoded_names = Vec::with_capacity(tok_u16.len());

            for i in 0..tok_u16.len() {
                let raw_id = tok_u16.value(i);
                total_tokens += 1;
                match ActionToken::from_id(raw_id) {
                    Some(tok) => {
                        let label = format!("{tok:?}");
                        *token_hist.entry(label.clone()).or_insert(0) += 1;
                        decoded_names.push(label);
                        count_category(&mut categories, tok);
                        match fsm.advance(tok) {
                            Ok(next) => fsm = next,
                            Err(_) => row_valid = false,
                        }
                    }
                    None => {
                        row_valid = false;
                        decoded_names.push(format!("Invalid({raw_id})"));
                    }
                }
            }
            if fsm != GrammarState::ExpectActionOrWait {
                row_valid = false;
            }
            if row_valid {
                fsm_valid_rows += 1;
            } else {
                fsm_invalid_rows += 1;
            }

            let ak_u8 = action_kinds.value(row);
            let en_arr = fsl_f32_slice(&enemies_f, row)?;
            let enemy_visible_count = (0..5)
                .filter(|&e| en_arr[e * ENEMY_HERO_FEATURE_DIM] > 0.5)
                .count();
            let df_arr = inv_slots.value(row);
            let df = df_arr
                .as_any()
                .downcast_ref::<Int8Array>()
                .ok_or_else(|| ExportError::Format("inv_invoked_slots child must be Int8".into()))?;

            let mut score = match ak_u8 {
                0 => 0u8,
                1..=3 => 1u8,
                _ => 2u8,
            };
            if enemy_visible_count > 0 {
                score += 1;
            }
            if times.value(row) > 60.0 {
                score += 1;
            }
            if times.value(row) > 120.0
                && (5..=10).contains(&ak_u8)
                && (df.value(0) >= 0 || df.value(1) >= 0)
            {
                score += 1;
            }

            if best_sample_score.is_none_or(|best| score > best) {
                best_sample_score = Some(score);
                let pos_sl = fsl_f32_slice(&inv_pos, row)?;
                let ol_arr = inv_orb_lvls.value(row);
                let ol = ol_arr
                    .as_any()
                    .downcast_ref::<UInt8Array>()
                    .ok_or_else(|| ExportError::Format("inv_orb_levels child must be UInt8".into()))?;
                let ao_arr = inv_active_orbs.value(row);
                let ao = ao_arr
                    .as_any()
                    .downcast_ref::<Int8Array>()
                    .ok_or_else(|| ExportError::Format("inv_active_orbs child must be Int8".into()))?;

                let ac_sl = fsl_f32_slice(&ally_creeps_f, row)?;
                let ec_sl = fsl_f32_slice(&enemy_creeps_f, row)?;
                let present_ally_creeps = ac_sl
                    .chunks_exact(CREEP_FEATURE_DIM)
                    .filter(|c| c[0] > 0.5)
                    .count();
                let present_enemy_creeps = ec_sl
                    .chunks_exact(CREEP_FEATURE_DIM)
                    .filter(|c| c[0] > 0.5)
                    .count();

                let enemy_mid_summary = if en_arr[0] > 0.5 {
                    Some(format!(
                        "hero_id={} vis={} fog_s={:.1} pos=({:.0},{:.0}) hp_ratio={:.2} lvl={}",
                        en_arr[1] as u16,
                        en_arr[2] > 0.5,
                        en_arr[3],
                        en_arr[4],
                        en_arr[5],
                        en_arr[8],
                        en_arr[12] as u8
                    ))
                } else {
                    None
                };

                sample_row = Some(ParquetRowSample {
                    match_id: match_ids.value(row),
                    step_idx: step_idxs.value(row),
                    tick: ticks.value(row),
                    game_time_sec: times.value(row),
                    team_id: team_ids.value(row),
                    inv_pos: [pos_sl[0], pos_sl[1], pos_sl[2]],
                    inv_facing_rad: inv_facing.value(row),
                    inv_hp: inv_hp.value(row),
                    inv_max_hp: inv_max_hp.value(row),
                    inv_mana: inv_mana.value(row),
                    inv_max_mana: inv_max_mana.value(row),
                    inv_level: inv_lvl.value(row),
                    inv_orb_levels: [ol.value(0), ol.value(1), ol.value(2)],
                    inv_active_orbs: [ao.value(0), ao.value(1), ao.value(2)],
                    inv_invoked_slots: [df.value(0), df.value(1)],
                    enemy_mid_summary,
                    present_ally_creeps,
                    present_enemy_creeps,
                    action_kind: kind_name,
                    delay_ticks: delay_ticks.value(row),
                    decoded_tokens: decoded_names,
                    step_reward: sr,
                    return_to_go: rtg,
                });
            }
        }
    }

    let mut top_tokens: Vec<(String, usize)> = token_hist.into_iter().collect();
    top_tokens.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_tokens.truncate(15);

    if num_rows == 0 {
        rtg_min = 0.0;
        rtg_max = 0.0;
    }

    Ok(ParquetInspectionReport {
        file_bytes,
        num_rows,
        num_columns,
        fsm_valid_rows,
        fsm_invalid_rows,
        total_tokens,
        categories,
        top_tokens,
        action_kind_counts,
        rtg_min,
        rtg_max,
        rtg_mean: if num_rows == 0 {
            0.0
        } else {
            (rtg_sum / (num_rows as f64)) as f32
        },
        rtg_first,
        rtg_last,
        step_reward_sum: step_reward_sum as f32,
        sample_row,
    })
}

fn col_as<'a, T: 'static>(
    batch: &'a arrow_array::RecordBatch,
    name: &str,
) -> Result<&'a T, ExportError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| ExportError::Format(format!("missing Parquet column '{name}'")))?;
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| ExportError::Format(format!("unexpected Arrow array type for '{name}'")))
}

fn fsl_f32_slice(arr: &FixedSizeListArray, row: usize) -> Result<Vec<f32>, ExportError> {
    let child = arr.value(row);
    let f32s = child
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| ExportError::Format("expected Float32Array inside FixedSizeList".into()))?;
    Ok((0..f32s.len()).map(|i| f32s.value(i)).collect())
}

/// Metadata descriptor for a single Arrow column inside an exported Parquet file.
#[derive(Debug, Clone)]
pub struct ParquetSchemaField {
    pub index: usize,
    pub name: String,
    pub data_type: String,
    pub nullable: bool,
}

/// Complete, unsummarized state/tensor dump for one row (`step_idx`) in an exported Parquet file.
#[derive(Debug, Clone)]
pub struct ParquetDetailedRow {
    pub match_id: u64,
    pub step_idx: u32,
    pub tick: u32,
    pub game_time_sec: f32,
    pub team_id: u8,
    pub inv_spell_cooldowns: Vec<f32>,
    pub inv_items_features: Vec<[f32; INVOKER_ITEM_FEATURE_DIM]>,
    pub courier_features: [f32; COURIER_FEATURE_DIM],
    pub forge_spirits_features: Vec<[f32; FORGE_SPIRIT_FEATURE_DIM]>,
    pub ally_creeps_features: Vec<[f32; CREEP_FEATURE_DIM]>,
    pub enemy_creeps_features: Vec<[f32; CREEP_FEATURE_DIM]>,
    pub allies_features: Vec<[f32; ALLY_HERO_FEATURE_DIM]>,
    pub allies_item_ids: Vec<[i16; HERO_PUBLIC_ITEM_SLOTS]>,
    pub enemies_features: Vec<[f32; ENEMY_HERO_FEATURE_DIM]>,
    pub enemies_item_ids: Vec<[i16; HERO_PUBLIC_ITEM_SLOTS]>,
    pub projectiles_features: Vec<[f32; PROJECTILE_FEATURE_DIM]>,
    pub ally_structures_features: Vec<[f32; STRUCTURE_FEATURE_DIM]>,
    pub enemy_structures_features: Vec<[f32; STRUCTURE_FEATURE_DIM]>,
    pub runes_features: Vec<[f32; RUNE_FEATURE_DIM]>,
    pub ally_wards_features: Vec<[f32; WARD_FEATURE_DIM]>,
}

/// Full Arrow schema listing + optional exact row dump from an exported `.parquet` file.
#[derive(Debug, Clone)]
pub struct ParquetDetailedInspection {
    pub file_bytes: u64,
    pub num_rows: usize,
    pub num_columns: usize,
    pub metadata: BTreeMap<String, String>,
    pub schema_fields: Vec<ParquetSchemaField>,
    pub row: Option<ParquetDetailedRow>,
}

fn format_arrow_type(dt: &DataType) -> String {
    match dt {
        DataType::FixedSizeList(field, len) => {
            format!("FixedSizeList<{}; {}>", format_arrow_type(field.data_type()), len)
        }
        DataType::List(field) => format!("List<{}>", format_arrow_type(field.data_type())),
        other => format!("{other:?}"),
    }
}

fn fsl_f32_chunks<const D: usize>(
    arr: &FixedSizeListArray,
    row: usize,
    col_name: &str,
) -> Result<Vec<[f32; D]>, ExportError> {
    let flat = fsl_f32_slice(arr, row)?;
    if flat.len() % D != 0 {
        return Err(ExportError::Format(format!(
            "column '{col_name}' element length {} is not divisible by {D}",
            flat.len()
        )));
    }
    let mut out = Vec::with_capacity(flat.len() / D);
    for chunk in flat.chunks_exact(D) {
        let mut fixed = [0.0f32; D];
        fixed.copy_from_slice(chunk);
        out.push(fixed);
    }
    Ok(out)
}

fn fsl_i16_chunks<const D: usize>(
    arr: &FixedSizeListArray,
    row: usize,
    col_name: &str,
) -> Result<Vec<[i16; D]>, ExportError> {
    let child = arr.value(row);
    let i16s = child
        .as_any()
        .downcast_ref::<Int16Array>()
        .ok_or_else(|| ExportError::Format(format!("expected Int16Array inside '{col_name}'")))?;
    if i16s.len() % D != 0 {
        return Err(ExportError::Format(format!(
            "column '{col_name}' element length {} is not divisible by {D}",
            i16s.len()
        )));
    }
    let mut out = Vec::with_capacity(i16s.len() / D);
    for base in (0..i16s.len()).step_by(D) {
        let mut fixed = [0i16; D];
        for (k, dst) in fixed.iter_mut().enumerate() {
            *dst = i16s.value(base + k);
        }
        out.push(fixed);
    }
    Ok(out)
}

/// Reads full Arrow schema metadata/columns from a Parquet file and, when `target_step_idx`
/// is supplied, extracts the exact unsummarized tensors for that row.
pub fn inspect_parquet_detailed(
    path: &Path,
    target_step_idx: Option<u32>,
) -> Result<ParquetDetailedInspection, ExportError> {
    let file_bytes = fs::metadata(path)?.len();
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    let schema = builder.schema().clone();
    let num_columns = schema.fields().len();
    let metadata: BTreeMap<String, String> = schema
        .metadata()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let schema_fields = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| ParquetSchemaField {
            index,
            name: field.name().clone(),
            data_type: format_arrow_type(field.data_type()),
            nullable: field.is_nullable(),
        })
        .collect();

    let reader = builder
        .build()
        .map_err(|e| ExportError::Format(e.to_string()))?;

    let mut num_rows = 0usize;
    let mut matched_row: Option<ParquetDetailedRow> = None;

    for batch_res in reader {
        let batch = batch_res.map_err(|e| ExportError::Format(e.to_string()))?;
        let rows = batch.num_rows();
        num_rows += rows;

        let Some(target) = target_step_idx else {
            continue;
        };
        if matched_row.is_some() {
            continue;
        }

        let step_idxs = col_as::<UInt32Array>(&batch, "step_idx")?;
        for r in 0..rows {
            if step_idxs.value(r) != target {
                continue;
            }

            let match_ids = col_as::<UInt64Array>(&batch, "match_id")?;
            let ticks = col_as::<UInt32Array>(&batch, "tick")?;
            let times = col_as::<Float32Array>(&batch, "game_time_sec")?;
            let team_ids = col_as::<UInt8Array>(&batch, "team_id")?;

            let inv_spell_cds_arr = col_as::<FixedSizeListArray>(&batch, "inv_spell_cooldowns")?;
            let inv_items_arr = col_as::<FixedSizeListArray>(&batch, "inv_items_features")?;
            let courier_arr = col_as::<FixedSizeListArray>(&batch, "courier_features")?;
            let forge_arr = col_as::<FixedSizeListArray>(&batch, "forge_spirits_features")?;
            let ally_creeps_arr = col_as::<FixedSizeListArray>(&batch, "ally_creeps_features")?;
            let enemy_creeps_arr = col_as::<FixedSizeListArray>(&batch, "enemy_creeps_features")?;
            let allies_arr = col_as::<FixedSizeListArray>(&batch, "allies_features")?;
            let allies_items_arr = col_as::<FixedSizeListArray>(&batch, "allies_item_ids")?;
            let enemies_arr = col_as::<FixedSizeListArray>(&batch, "enemies_features")?;
            let enemies_items_arr = col_as::<FixedSizeListArray>(&batch, "enemies_item_ids")?;
            let proj_arr = col_as::<FixedSizeListArray>(&batch, "projectiles_features")?;
            let ally_struct_arr = col_as::<FixedSizeListArray>(&batch, "ally_structures_features")?;
            let enemy_struct_arr = col_as::<FixedSizeListArray>(&batch, "enemy_structures_features")?;
            let runes_arr = col_as::<FixedSizeListArray>(&batch, "runes_features")?;
            let wards_arr = col_as::<FixedSizeListArray>(&batch, "ally_wards_features")?;

            let courier_features = fsl_f32_chunks::<COURIER_FEATURE_DIM>(courier_arr, r, "courier_features")?
                .into_iter()
                .next()
                .unwrap_or([0.0; COURIER_FEATURE_DIM]);

            matched_row = Some(ParquetDetailedRow {
                match_id: match_ids.value(r),
                step_idx: step_idxs.value(r),
                tick: ticks.value(r),
                game_time_sec: times.value(r),
                team_id: team_ids.value(r),
                inv_spell_cooldowns: fsl_f32_slice(inv_spell_cds_arr, r)?,
                inv_items_features: fsl_f32_chunks::<INVOKER_ITEM_FEATURE_DIM>(
                    inv_items_arr,
                    r,
                    "inv_items_features",
                )?,
                courier_features,
                forge_spirits_features: fsl_f32_chunks::<FORGE_SPIRIT_FEATURE_DIM>(
                    forge_arr,
                    r,
                    "forge_spirits_features",
                )?,
                ally_creeps_features: fsl_f32_chunks::<CREEP_FEATURE_DIM>(
                    ally_creeps_arr,
                    r,
                    "ally_creeps_features",
                )?,
                enemy_creeps_features: fsl_f32_chunks::<CREEP_FEATURE_DIM>(
                    enemy_creeps_arr,
                    r,
                    "enemy_creeps_features",
                )?,
                allies_features: fsl_f32_chunks::<ALLY_HERO_FEATURE_DIM>(
                    allies_arr,
                    r,
                    "allies_features",
                )?,
                allies_item_ids: fsl_i16_chunks::<HERO_PUBLIC_ITEM_SLOTS>(
                    allies_items_arr,
                    r,
                    "allies_item_ids",
                )?,
                enemies_features: fsl_f32_chunks::<ENEMY_HERO_FEATURE_DIM>(
                    enemies_arr,
                    r,
                    "enemies_features",
                )?,
                enemies_item_ids: fsl_i16_chunks::<HERO_PUBLIC_ITEM_SLOTS>(
                    enemies_items_arr,
                    r,
                    "enemies_item_ids",
                )?,
                projectiles_features: fsl_f32_chunks::<PROJECTILE_FEATURE_DIM>(
                    proj_arr,
                    r,
                    "projectiles_features",
                )?,
                ally_structures_features: fsl_f32_chunks::<STRUCTURE_FEATURE_DIM>(
                    ally_struct_arr,
                    r,
                    "ally_structures_features",
                )?,
                enemy_structures_features: fsl_f32_chunks::<STRUCTURE_FEATURE_DIM>(
                    enemy_struct_arr,
                    r,
                    "enemy_structures_features",
                )?,
                runes_features: fsl_f32_chunks::<RUNE_FEATURE_DIM>(
                    runes_arr,
                    r,
                    "runes_features",
                )?,
                ally_wards_features: fsl_f32_chunks::<WARD_FEATURE_DIM>(
                    wards_arr,
                    r,
                    "ally_wards_features",
                )?,
            });
            break;
        }
    }

    Ok(ParquetDetailedInspection {
        file_bytes,
        num_rows,
        num_columns,
        metadata,
        schema_fields,
        row: matched_row,
    })
}

fn count_category(counts: &mut TokenCategoryCounts, tok: ActionToken) {
    match tok {
        ActionToken::Delay(_) => counts.delay_tokens += 1,
        ActionToken::ActionType(_) => counts.action_type_tokens += 1,
        ActionToken::Orb(_) => counts.orb_tokens += 1,
        ActionToken::Invoke => counts.invoke_tokens += 1,
        ActionToken::Spell(_) => counts.spell_tokens += 1,
        ActionToken::Item(_) => counts.item_tokens += 1,
        ActionToken::Talent(_) => counts.talent_tokens += 1,
        ActionToken::PolarAngle(_) | ActionToken::PolarDist(_) => counts.polar_coord_tokens += 1,
        ActionToken::MinimapX(_) | ActionToken::MinimapY(_) => counts.minimap_coord_tokens += 1,
        ActionToken::Target(_) => counts.target_tokens += 1,
        ActionToken::Pad | ActionToken::Bos | ActionToken::Eos => {}
    }
}
