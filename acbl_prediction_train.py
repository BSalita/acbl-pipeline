"""
Train ACBL prediction models.

Takes 6h/8.5h for 15m/14m rows x 5963/5963 columns.
Uses 2.8TB/1TB of memory/pagefile and < 1GB of dedicated GPU memory.
Predict Declarer_Direction, Contract, Pct_NS.

WARNING: if pytorch is acting weird, try closing notebook/server (close vscode) and try again.
Make sure 'gpu' is being used to train. If not, try:
  1. pip uninstall torch torchvision torchaudio -y
  2. pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
"""

import os
# Silence GT 1030 / multi-GPU mismatch warnings by only exposing the primary GPU (index 0).
# Set BEFORE importing torch. Override by exporting CUDA_VISIBLE_DEVICES yourself.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# Confusion/bar charts are matplotlib windows on this same python.exe. Clicking
# their close box while the next target is training does not run the GUI loop,
# so the window paints as hung and Windows logs AppHangTransient (2026-09-15
# 08:31, killed tournament Pct_NS at epoch 7). Use Agg unless the caller
# already chose a backend. Override with MPLBACKEND if you really want GUI.
os.environ.setdefault("MPLBACKEND", "Agg")

import sys
# Windows powershell defaults to cp1252; force UTF-8 so the various status-line
# emoji/glyphs printed below (âœ…, ðŸ“Š, ðŸ“¦, ðŸ”, â€¦) don't crash the script with
# UnicodeEncodeError. Same fix as in acbl_hp_search_lib.py.
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import polars as pl
from collections import defaultdict
import pathlib
import re
import pickle
import gc
import time
from typing import Any, Optional, Dict, List, Tuple, Union
import numpy as np

_SRC_DIR = pathlib.Path(__file__).resolve().parent.parent
_MLBRIDGE = _SRC_DIR / 'mlBridge'
if not _MLBRIDGE.is_dir():
    raise FileNotFoundError(f'mlBridge not found at {_MLBRIDGE}')
for _p in (_SRC_DIR, _MLBRIDGE):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.append(_s)

import mlBridge
from mlBridge.mlBridgeAiLib import (
    generate_and_save_schema,
    df_to_scaled_tensors,
    train_model_from_df,
    train_model_from_tensors,
    create_torch_shards,
    shuffled_train_row_order,
    train_model_from_shards,
    predict_model,
    analyze_prediction_results,
    display_feature_importances,
)
# Feature-pruning rules for Pct_NS (kept in the HP search lib so that
# acbl_prediction_train.py and acbl_hp_search_pct_ns.py prune identically).
from acbl_hp_search_lib import PCT_NS_DROP_PATTERNS, prune_pct_ns_features

rootPath = pathlib.Path('e:/bridge/data')
acblPath = rootPath.joinpath('acbl')
savedModelsPath = acblPath.joinpath('SavedModels')
# Where debug_input_*/debug_predictions_* and rank metrics go. --out-dir
# moves these and savedModelsPath elsewhere (e.g. for an A/B run that must
# not overwrite the models postmortem-acbl serves).
outputPath = acblPath

# Model inputs that are exact copies of other inputs. Each
# EV_<pair>_<dir>_<strain>_<level>_<vul>_<tricks>_<score> is defined as
# Probs_<pair>_<dir>_<strain>_<tricks> * score (mlBridgeAugmentLib, the
# per-trick EV terms), so after z-scoring it is the Probs column again, up to
# sign. 3,920 of ~6,040 columns; checked 2026-10-24 on 57,912 tournament rows
# (max relative gap 4e-8). Not read at all, which also keeps the club train
# frame from paging (~1.4 TB decoded with them, ~0.35 TB without). Pct_NS
# already pruned these. The per-contract EV sums and *_Max columns stay.
# mlBridge no longer stores these columns; the pattern is for files made before that.
DUPLICATE_INPUT_PATTERNS = [
    r'^EV_(NS|EW)_[NESW]_[CDHSN]_[1-7]_(V|NV)_\d+_-?\d+$',
]


def _input_columns(parquet_file: pathlib.Path, y_name: str, *, keep_ev_duplicates: bool) -> list:
    """Columns to read for y_name: drop the duplicate EV inputs (unless asked
    not to) and, for Pct_NS, the families prune_pct_ns_features drops anyway."""
    import re
    patterns = [] if keep_ev_duplicates else list(DUPLICATE_INPUT_PATTERNS)
    if y_name == 'Pct_NS':
        patterns += PCT_NS_DROP_PATTERNS
    regexes = [re.compile(p) for p in patterns]
    names = list(pl.read_parquet_schema(parquet_file))
    if keep_ev_duplicates and not any(re.match(p, c) for p in DUPLICATE_INPUT_PATTERNS for c in names):
        raise ValueError(
            f"--keep-ev-duplicates: {parquet_file.name} does not hold the EV_..._<tricks>_<score> columns. "
            "mlBridge no longer stores them; they are scaled copies of the Probs_* columns. "
            "Train without this option.")
    keep = [c for c in names if not any(rx.match(c) for rx in regexes)]
    print(f"   Reading {len(keep):,} of {len(names):,} columns from {parquet_file.name} "
          f"({len(names) - len(keep):,} skipped: duplicate EV inputs"
          f"{' + Pct_NS pruned families' if y_name == 'Pct_NS' else ''})")
    return keep

y_names = ['Declarer_Direction', 'Contract', 'Pct_NS']

def _align_inference_features(predict_df: pl.DataFrame, schema: dict, y_name: str) -> pl.DataFrame:
    """Add missing columns with safe defaults and select features in the schema's training order.

    Mirrors the alignment block already used inline in train_predictions(), so OOF / test
    inference uses the same logic as the main pipeline.
    """
    expected_dtypes = schema.get("feature_dtypes")
    if not expected_dtypes:
        raise ValueError("Schema missing 'feature_dtypes'")
    expected_features = list(expected_dtypes.keys())

    def default_for_dtype(dtype_str):
        if dtype_str is None:
            return None
        ds = str(dtype_str).lower()
        if "int" in ds:
            return 0
        if "float" in ds:
            return 0.0
        if "bool" in ds:
            return False
        return None

    out = predict_df
    missing = [c for c in expected_features if c not in out.columns]
    for col in missing:
        out = out.with_columns(pl.lit(default_for_dtype(expected_dtypes.get(col))).alias(col))

    extra = [c for c in out.columns if c not in expected_features and c != y_name]
    if extra:
        out = out.drop(extra)
    return out.select(expected_features)


def _train_oof_classifier_fold(
    train_df: pl.DataFrame,
    predict_df: pl.DataFrame,
    y_name: str,
    club_or_tournament: str,
    fold_id: int,
    *,
    layers,
    dropout: float,
    epochs: int,
    bs: int,
    lr: float,
    weight_decay: float,
    use_amp: bool,
    shard_rows_count: int,
    early_stop_patience: int,
    class_weights,
    device: str,
) -> pl.DataFrame:
    """Train a throw-away classifier on `train_df`; return predictions on `predict_df`.

    Used for OOF stacking. Saves under a unique model_name and cleans up shards after.
    `predict_df` row order is preserved in the returned DataFrame.
    """
    import math
    import json as _json
    import importlib
    from mlBridge.mlBridgeAiLib import (
        generate_and_save_schema,
        create_torch_shards,
        train_model_from_shards,
        predict_model,
    )

    model_name = f"acbl_{club_or_tournament}_oof_{y_name.lower()}_fold{fold_id}_torch_model"
    print(f"   [OOF/{y_name} fold {fold_id}] Training on {len(train_df):,} rows; predicting {len(predict_df):,} rows")

    split_indicator_cols = ['is_train_set', 'is_val_set', 'is_test_set']
    train_features_df = train_df.drop([c for c in split_indicator_cols if c in train_df.columns], strict=False)

    schema_d = generate_and_save_schema(
        train_features_df,
        savedModelsPath,
        model_name,
        y_name,
        layers=layers,
        dropout=dropout,
        apply_scaling_parameters=True,
        y_range=None,
        verbose=False,
    )

    for p in savedModelsPath.glob(f"{model_name}_shard_*.pt"):
        if p.is_file():
            p.unlink()

    num_rows = len(train_features_df)
    est_shards = math.ceil(num_rows / shard_rows_count) if shard_rows_count else 0
    effective_shard_rows = shard_rows_count if est_shards >= 2 else max(1, num_rows // 2)
    create_torch_shards(
        train_features_df,
        schema_d,
        shard_rows_count=effective_shard_rows,
        apply_scaling=True,
    )
    del train_features_df
    gc.collect()

    train_model_from_shards(
        schema_d,
        epochs=epochs,
        bs=bs,
        lr=lr,
        use_amp=use_amp,
        weight_decay=weight_decay,
        device=device,
        seed=42 + fold_id,
        early_stop_patience=early_stop_patience,
        class_weights=class_weights,
        verbose=False,
    )

    schema_path = pathlib.Path(savedModelsPath) / f"{model_name}_schema.json"
    with open(schema_path, "r") as f:
        schema = _json.load(f)
    features_df = _align_inference_features(predict_df, schema, y_name)
    pred_df = predict_model(savedModelsPath, model_name, features_df)

    for p in savedModelsPath.glob(f"{model_name}_shard_*.pt"):
        if p.is_file():
            p.unlink()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()
    return pred_df


def generate_oof_predictions(
    working_df: pl.DataFrame,
    y_name: str,
    club_or_tournament: str,
    *,
    layers,
    dropout: float,
    epochs: int,
    bs: int,
    lr: float,
    weight_decay: float,
    use_amp: bool,
    shard_rows_count: int,
    early_stop_patience: int,
    class_weights,
    device: str,
) -> pl.DataFrame:
    """Run 2-fold OOF for a classifier and return predictions aligned to `working_df` row order.

    Splits deterministically on row_index % 2. Returns a DataFrame with one row per input row,
    in the same order, containing at least `{y_name}_Pred` (predicted class label).
    """
    n = len(working_df)
    df_with_idx = working_df.with_row_index("_oof_row_idx")
    fold_a = df_with_idx.filter(pl.col("_oof_row_idx") % 2 == 0)
    fold_b = df_with_idx.filter(pl.col("_oof_row_idx") % 2 == 1)
    print(f"   [OOF/{y_name}] 2-fold split: fold_a={len(fold_a):,}, fold_b={len(fold_b):,} (total={n:,})")

    common_kwargs = dict(
        layers=layers,
        dropout=dropout,
        epochs=epochs,
        bs=bs,
        lr=lr,
        weight_decay=weight_decay,
        use_amp=use_amp,
        shard_rows_count=shard_rows_count,
        early_stop_patience=early_stop_patience,
        class_weights=class_weights,
        device=device,
    )

    pred_b = _train_oof_classifier_fold(
        train_df=fold_a.drop("_oof_row_idx"),
        predict_df=fold_b.drop("_oof_row_idx"),
        y_name=y_name, club_or_tournament=club_or_tournament, fold_id=0,
        **common_kwargs,
    )
    pred_a = _train_oof_classifier_fold(
        train_df=fold_b.drop("_oof_row_idx"),
        predict_df=fold_a.drop("_oof_row_idx"),
        y_name=y_name, club_or_tournament=club_or_tournament, fold_id=1,
        **common_kwargs,
    )

    # Assert row counts match what we predicted on (predict_model preserves row order/count
    # by default; if it ever drops rows we want to fail loudly rather than misalign labels).
    assert len(pred_a) == len(fold_a), f"OOF fold A: predicted {len(pred_a)} rows but expected {len(fold_a)}"
    assert len(pred_b) == len(fold_b), f"OOF fold B: predicted {len(pred_b)} rows but expected {len(fold_b)}"

    pred_a = pred_a.with_columns(fold_a["_oof_row_idx"].alias("_oof_row_idx"))
    pred_b = pred_b.with_columns(fold_b["_oof_row_idx"].alias("_oof_row_idx"))
    combined = pl.concat([pred_a, pred_b], how="diagonal_relaxed").sort("_oof_row_idx").drop("_oof_row_idx")
    return combined


def check_prediction_variance(pred_df, target_col: str, pred_col: str) -> float:
    """Print std of actual vs predictions and return variance ratio (pred_std/actual_std)."""
    actual_std = float(pred_df[target_col].std())
    pred_std = float(pred_df[pred_col].std())
    ratio = pred_std / actual_std if actual_std != 0 else float('nan')
    print("\n\U0001F4CA VARIANCE ANALYSIS:")
    print(f"   Actual std: {actual_std:.6f}")
    print(f"   Predicted std: {pred_std:.6f}")
    print(f"   Variance ratio: {ratio:.3f}")
    if np.isnan(ratio):
        print("   534 WARNING: Actual std is zero or NaN.")
    elif ratio < 0.3:
        print("   534 SEVERE: Predictions severely underfit (ratio < 0.3)")
    elif ratio < 0.5:
        print("   7e0 MODERATE: Predictions somewhat underfit (ratio < 0.5)")
    elif ratio > 1.2:
        print("   7e0 MODERATE: Predictions may be overfitting (ratio > 1.2)")
    else:
        print("   7e2 GOOD: Prediction variance is reasonable")
    return ratio

# Shard loader for 5c training (mlBridgeAiLib.SHARD_LOADERS). See --shard-loader.
# 'staged' since 2026-12-15: identical weights and loss on club Declarer_Direction,
# club Contract and tournament Pct_NS; club classifier epochs 668 -> 460 s on
# average (data/acbl-pipeline-speedups/README.md). ACBL_SHARD_LOADER=prefetch
# or --shard-loader prefetch restores the earlier loader.
SHARD_LOADER_DEFAULT = os.environ.get("ACBL_SHARD_LOADER", "staged")


def _parse_cli_args():
    import argparse
    parser = argparse.ArgumentParser(description="Train ACBL prediction models.")
    parser.add_argument("--club", action="store_true", help="Process club data only")
    parser.add_argument("--tournament", action="store_true", help="Process tournament data only")
    parser.add_argument(
        "--target", "-y", action="append", choices=y_names, default=None,
        help=("Restrict training to one or more targets. Repeat the flag to train "
              "several (e.g. --target Pct_NS). Default: train all three."),
    )
    parser.add_argument(
        "--input-suffix", default="_v2",
        help=("Suffix on the input prediction parquet filenames. Must match the "
              "--output-suffix passed to acbl_prediction_data.py. Default '_v2' "
              "matches the current acbl_prediction_data.py default. Pass '' to "
              "read the legacy un-suffixed files."),
    )
    parser.add_argument(
        "--reuse-shards", action="store_true",
        help=("If this model's shard_*.pt files and schema.json already exist, "
              "skip schema regen and shard rewrite and train from the leftover "
              "shards. Use after an OOM/reboot mid-5c. Later targets without "
              "shards still rebuild as usual."),
    )
    parser.add_argument(
        "--save-debug-input", action="store_true",
        help=("Also write debug_input_{club,tournament}_{target}.parquet (the full "
              "test frame, ~27 GB per club target). Off by default; the "
              "debug_predictions_* files are always written."),
    )
    parser.add_argument(
        "--keep-ev-duplicates", action="store_true",
        help=("Also train on the 3,920 EV_..._<tricks>_<score> columns, which are "
              "scaled copies of Probs_* columns (the behavior before 2026-10-24). "
              "mlBridge no longer stores them: with a file that does not hold them "
              "the run stops."),
    )
    parser.add_argument(
        "--out-dir", type=pathlib.Path, default=None,
        help=("Write models, schemas, shards and importances to OUT_DIR/SavedModels "
              "and debug_*/rank-metric files to OUT_DIR, instead of e:/bridge/data/acbl. "
              "Use for experiments so the served models are not overwritten."),
    )
    parser.add_argument(
        "--shard-loader", choices=["prefetch", "staged"], default=SHARD_LOADER_DEFAULT,
        help=("How training batches reach the GPU. 'staged' copies batches from "
              "the memory-mapped shards into four reusable pinned buffers and "
              "moves them on a separate CUDA stream; 'prefetch' reads each whole "
              "shard into memory first (the loader before 2026-12-15). Same "
              "batches, loss and weights either way. Default from "
              f"ACBL_SHARD_LOADER, else {SHARD_LOADER_DEFAULT!r}."),
    )
    parser.add_argument(
        "--keep-row-order", action="store_true",
        help=("Write the training shards in train-file order (date order, one "
              "session's rows together), as before 2026-11-15. Default: mix the "
              "training rows with a seeded shuffle; the validation shard (the "
              "newest rows) is the same either way."),
    )
    args = parser.parse_args()
    if not args.club and not args.tournament:
        modes = ["club", "tournament"]
    else:
        modes = []
        if args.club:
            modes.append("club")
        if args.tournament:
            modes.append("tournament")
    targets = args.target if args.target else list(y_names)
    return (modes, targets, args.input_suffix, args.reuse_shards, args.save_debug_input,
            args.keep_ev_duplicates, args.out_dir, not args.keep_row_order, args.shard_loader)


def _reusable_shards(saved_models_path: pathlib.Path, model_name: str):
    """Return (shard_paths, schema_path) if this model has a contiguous leftover shard set."""
    schema_file = saved_models_path / f"{model_name}_schema.json"
    shards = sorted(saved_models_path.glob(f"{model_name}_shard_*.pt"))
    if not schema_file.exists() or len(shards) < 2:
        return None, schema_file
    prefix = f"{model_name}_shard_"
    idxs = []
    for p in shards:
        try:
            idxs.append(int(p.name[len(prefix):-3]))
        except ValueError:
            return None, schema_file
    if idxs != list(range(len(idxs))):
        return None, schema_file
    return shards, schema_file


SPLIT_INDICATOR_COLS = ['is_train_set', 'is_val_set', 'is_test_set']

# Contract can train on Declarer_Direction's shards: both drop only the other
# targets, so X is the same and only y differs.
SHARD_REUSE_TARGETS = {'Contract': 'Declarer_Direction'}
SCHEMA_FEATURE_KEYS = ('numerical_feature_cols', 'categorical_feature_cols',
                       'feature_dtypes', 'apply_scaling')


def _schema_from_shared_shards(train_file: pathlib.Path, shared: dict, model_name: str,
                               y_name: str, *, layers, dropout, y_range,
                               keep_ev_duplicates: bool):
    """Write y_name's schema without loading the full train frame.

    Feature lists and dtypes come from a few rows prepared like the normal
    path; they must equal the shard owner's. Scaling and category mappings
    are copied from the owner (same rows and columns). Classes come from the
    full y column. Returns (schema, y_frame), or (None, None) to fall back.
    """
    import json
    cols = _input_columns(train_file, y_name, keep_ev_duplicates=keep_ev_duplicates)
    try:
        head = pl.read_parquet(train_file, columns=cols, n_rows=1000)
        head = _prepare_target_frame(_cast_enums_to_categorical(head), y_name, for_training=True)
        schema = generate_and_save_schema(
            head, savedModelsPath, model_name, y_name,
            layers=layers, dropout=dropout, apply_scaling_parameters=True,
            y_range=y_range, verbose=False,
        )
    except Exception as exc:
        print(f"[shard reuse] off: schema from sample rows failed: {exc}")
        return None, None
    src = shared['schema']
    # json.dumps so dict key order counts too.
    diff = [k for k in SCHEMA_FEATURE_KEYS if json.dumps(schema.get(k)) != json.dumps(src.get(k))]
    if diff or schema.get('model_type') != src.get('model_type'):
        print(f"[shard reuse] off: {y_name} features differ from {shared['y_name']} ({diff or 'model_type'})")
        return None, None
    y_df = _cast_enums_to_categorical(pl.read_parquet(train_file, columns=[y_name]))
    if y_df.height != shared['rows']:
        print(f"[shard reuse] off: {y_df.height:,} rows vs {shared['rows']:,} in the shards")
        return None, None
    for k in ('scaling_params', 'cat_feature_info', 'category_mappings'):
        schema[k] = src[k]
    # Same class list as generate_and_save_schema_classification.
    classes = sorted(set(c for c in y_df[y_name].to_list() if c is not None), key=lambda x: str(x))
    schema['classes'] = classes
    schema['class_to_idx'] = {c: i for i, c in enumerate(classes)}
    with open(savedModelsPath / f"{model_name}_schema.json", "w") as f:
        json.dump(schema, f)
    return schema, y_df


def _swap_shard_targets(src_shards: list, schema: dict, y_df: pl.DataFrame) -> list:
    """Rewrite each source shard with y from y_df under schema's model name.

    X tensors are copied as is; y is built by the same code create_torch_shards
    uses. Each source shard is deleted once its copy is written, so disk holds
    about one shard set. New files are .tmp until all are written, so an
    interrupted swap never leaves a partial set that --reuse-shards would take.
    """
    import torch
    from mlBridge.mlBridgeAiLib import _shard_tensors, resolve_shards_path
    y_schema = {**schema, 'numerical_feature_cols': [], 'categorical_feature_cols': []}
    model_name = schema['model_name']
    tmp_paths = []
    offset = 0
    for i, src in enumerate(src_shards):
        payload = torch.load(src, map_location='cpu', mmap=True)
        n = int(payload['y'].shape[0])
        payload['y'] = _shard_tensors(y_df.slice(offset, n), y_schema, apply_scaling=True)['y']
        offset += n
        tmp = resolve_shards_path(savedModelsPath, model_name, i).with_suffix('.pt.tmp')
        torch.save(payload, tmp)
        del payload
        gc.collect()
        src.unlink()
        tmp_paths.append(tmp)
        print(f"   [shard reuse] {i + 1}/{len(src_shards)} {src.name} -> {tmp.with_suffix('').name}")
    if offset != y_df.height:
        raise RuntimeError(f"Shards hold {offset:,} rows but {schema['target_column']} has {y_df.height:,}")
    return [p.rename(p.with_suffix('')) for p in tmp_paths]


def _log_mem(label: str) -> None:
    try:
        import psutil
        proc = psutil.Process()
        mem = proc.memory_info()
        vm = psutil.virtual_memory()
        print(
            f"[Memory - {label}] "
            f"Process RSS={mem.rss / (1024**3):.1f}GB "
            f"| System {vm.used / (1024**3):.1f}/{vm.total / (1024**3):.1f}GB "
            f"({vm.percent}%)"
        )
    except Exception as exc:
        print(f"[Memory - {label}] unavailable: {exc}")


def _cast_enums_to_categorical(df: pl.DataFrame) -> pl.DataFrame:
    enum_cols = [c for c, dt in df.schema.items() if isinstance(dt, pl.Enum)]
    if not enum_cols:
        return df
    print(f"  Casting {len(enum_cols)} Enum -> Categorical for trainer compat: "
          f"{enum_cols[:8]}{'...' if len(enum_cols) > 8 else ''}")
    return df.with_columns(
        [pl.col(c).cast(pl.String).cast(pl.Categorical) for c in enum_cols]
    )


def _prepare_target_frame(df: pl.DataFrame, y_name: str, *, for_training: bool) -> pl.DataFrame:
    """Drop leakage targets / split indicators. One frame in, one frame out — no extra copies kept."""
    other = [t for t in y_names if t != y_name and t in df.columns]
    if other:
        df = df.drop(other)
    if y_name == 'Pct_NS':
        df = prune_pct_ns_features(df, verbose=for_training)
    if for_training:
        missing = [c for c in SPLIT_INDICATOR_COLS if c not in df.columns]
        for col in missing:
            print(f"WARNING: Split indicator '{col}' not found in training frame")
        present = [c for c in SPLIT_INDICATOR_COLS if c in df.columns]
        if present:
            print(f"Excluded {len(present)} split indicator columns from training features")
            df = df.drop(present)
    return df


def train_predictions(club_or_tournament, targets: Optional[List[str]] = None,
                      input_suffix: str = "_v2", reuse_shards: bool = False,
                      save_debug_input: bool = False, keep_ev_duplicates: bool = False,
                      shuffle_rows: bool = True, shard_loader: Optional[str] = None):
    """Train ACBL prediction models for the requested targets (default: all three).

    `shuffle_rows` mixes the training rows when the shards are written. The
    train file is in date order with one session's rows together (step 5b), and
    the shard trainer reads shards in file order, so without it a batch is a
    handful of sessions and every epoch walks 2017..2025 in order. Measured
    2026-11-15 on tournament Declarer_Direction: see RESULTS.md.

    `targets` controls which y-variables are trained this run. Targets are still
    iterated in the canonical `y_names` order so any cross-target dependencies
    (e.g. classifier OOF caches) are produced before they could be consumed.

    `input_suffix` selects which generation of prediction parquets to read.
    Default '_v2' matches `acbl_prediction_data.py --output-suffix _v2`.
    """
    t = time.time()
    selected_targets = [y for y in y_names if y in (targets or y_names)]
    print(f"\nProcessing {club_or_tournament} prediction training... "
          f"targets={selected_targets}  input_suffix='{input_suffix}'"
          f"  reuse_shards={reuse_shards}  shuffle_rows={shuffle_rows}"
          f"  shard_loader={shard_loader or SHARD_LOADER_DEFAULT}")

    # Load train and test one at a time. Holding both club frames plus a
    # working copy (~488 GB) plus a 24 GB shard is what froze the 512 GB box
    # mid-5c on 2026-09-13.
    acbl_prediction_data_train_filename = f"acbl_{club_or_tournament}_prediction_data_train{input_suffix}.parquet"
    acbl_prediction_data_train_file = acblPath.joinpath(acbl_prediction_data_train_filename)
    if not acbl_prediction_data_train_file.exists():
        raise FileNotFoundError(
            f"Training parquet not found: {acbl_prediction_data_train_file}. "
            f"Re-run acbl_prediction_data.py --{club_or_tournament} "
            f"--output-suffix '{input_suffix}', or pass --input-suffix to match an "
            f"existing file."
        )
    acbl_prediction_data_test_filename = f"acbl_{club_or_tournament}_prediction_data_test{input_suffix}.parquet"
    acbl_prediction_data_test_file = acblPath.joinpath(acbl_prediction_data_test_filename)
    if not acbl_prediction_data_test_file.exists():
        raise FileNotFoundError(
            f"Test parquet not found: {acbl_prediction_data_test_file}. "
            f"Re-run acbl_prediction_data.py --{club_or_tournament} "
            f"--output-suffix '{input_suffix}', or pass --input-suffix to match an "
            f"existing file."
        )


    # for y_name in y_names:

    #     # Keep only the current target; drop other targets to avoid leakage
    #     other_targets = [t for t in y_names if t != y_name and t in model_df.columns]
    #     working_df = model_df.select(pl.exclude(other_targets))
    #     working_test_df = df_test.select(pl.exclude(other_targets))

    #     # Verify split indicators are preserved in working dataframes
    #     assert 'is_train_set' in working_df.columns, "Split indicators missing from training data"
    #     assert 'is_test_set' in working_test_df.columns, "Split indicators missing from test data"
    #     print(f"âœ… Split indicators preserved for {y_name}")

    #     # save model-ready data (includes split indicators as metadata)
    #     acbl_club_model_data_filename = f"acbl_{club_or_tournament}_working_{y_name.lower()}.parquet"
    #     acbl_club_model_data_file = acblPath.joinpath(acbl_club_model_data_filename)
    #     working_df.write_parquet(acbl_club_model_data_file)
    #     print(f"Saved {acbl_club_model_data_filename}: shape:{working_df.shape} size:{acbl_club_model_data_file.stat().st_size}")

    #model_df.select(pl.col('^.*Elo.*$')).columns

    import importlib
    import mlBridge.mlBridgeAiLib
    importlib.reload(mlBridge.mlBridgeAiLib)
    from mlBridge.mlBridgeAiLib import predict_model

    # â”€â”€ Classifier prediction caches (currently unused by Pct_NS) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Reserved for future stacking experiments. We still populate
    # `test_classifier_preds[y]` (full-model test predictions for each classifier
    # `y`) at no extra cost, but the per-row OOF generation step is skipped â€” see
    # the note where Pct_NS's `targets_to_keep` is set, and the OOF block at the
    # end of this loop. `oof_classifier_preds` is intentionally left empty.
    oof_classifier_preds: Dict[str, pl.DataFrame] = {}
    test_classifier_preds: Dict[str, pl.DataFrame] = {}
    # Shards built this run that a later target may reuse (SHARD_REUSE_TARGETS).
    shared_shards: Optional[dict] = None

    for y_name in selected_targets:

        print('\n', "=" * 50)

        # Drop other targets that would be leakage (determined at same time or after current target).
        #
        # Pct_NS now uses ONLY pre-board information: hand-record data (deals, hands, HCP,
        # suit lengths, distribution/total points, quick tricks, double-dummy tricks, par
        # score, par contracts, expected values, LTC, etc.) and seating data (which players
        # are at which seat, master points, Elo and other quality metrics). It must NOT see
        # any results or auction-derived signals. In particular, Contract and
        # Declarer_Direction are auction outcomes and are excluded â€” even though they are
        # temporally prior to Pct_NS, they are not "knowable before the boards start to be
        # played" and were creating an information channel from the auction into the
        # regressor (previously bridged via OOF stacking, see comments below).
        # The upstream parquet (acbl_prediction_data.py, game_state=5) already restricts
        # columns to game-state levels 0â€“4 (board / deal / event / players / session), so
        # the only remaining results-leakage risk is the two classification targets.
        model_name = f"acbl_{club_or_tournament}_predicted_{y_name.lower()}_torch_model"
        print(f"{model_name=}")
        working_df_for_training = None
        working_test_df = None

        # takes 10m/
        # Define architecture first so it can be saved in schema
        # Use more moderate architecture to prevent NaN issues
        # optimal_layers = [1536, 768, 384, 192]
        # optimal_dropout = 0.10
        # optimal_epochs = 20
        # optimal_lr = 3e-4
        # optimal_weight_decay = 1e-5
        # optimal_bs = 1024  # use 512 if VRAM constrained

        # Per-target hyperparameter overrides come from the
        # acbl_hp_search_<target>.py coordinate-descent searches. Anything not
        # explicitly overridden falls through to the shared defaults below.
        optimal_layers = [2048, 1024, 512, 256]
        optimal_dropout = 0.10
        optimal_epochs = 20 # 3
        optimal_lr = 1e-3 # reduce LR to improve stability
        optimal_weight_decay = 1e-4 #1e-5
        optimal_bs = 8192
        # 2M rows/shard OOM'd club Declarer_Direction on 2026-08-19 (44.9 GiB
        # per-shard numpy alloc on top of the ~1.5 TB materialized df exceeded
        # the 2.27 TB commit limit after the L: pagefile was removed). 1M rows
        # halves the transient; total shard bytes on disk are unchanged.
        optimal_shard_rows_count = 1_000_000
        optimal_use_amp =  False # False
        optimal_y_range = None
        # Early-stopping patience (epochs without val_loss improvement). 0 disables.
        optimal_early_stop_patience = 3

        # â”€â”€ Declarer_Direction (club): hp search results, 18 trials, 156.9 min â”€
        # Best test_accuracy = 0.6016 (vs 0.5923 with old defaults). Smaller
        # network won by ~1pp; weight_decay was unnecessary; longer patience
        # helped weaker configs converge but didn't help the winner. See
        # e:/bridge/data/acbl/acbl_hp_search_declarer_direction_club.csv.
        if y_name == 'Declarer_Direction':
            optimal_layers = [1024, 512, 256, 128]
            optimal_weight_decay = 0.0
            optimal_early_stop_patience = 5

        # â”€â”€ Contract (club): hp search results, 17 trials, 158.6 min â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Best test_accuracy = 0.3131 (vs 0.1942 with old defaults; +11.9 pp).
        # The biggest single win was DISABLING inverse-frequency class
        # weighting â€” the gentler sqrt/log variants also hurt accuracy. Higher
        # dropout (0.20) and lower lr (3e-4) added small additional gains.
        # See e:/bridge/data/acbl/acbl_hp_search_contract_club.csv.
        if y_name == 'Contract':
            optimal_dropout = 0.20
            optimal_lr = 3e-4
            optimal_weight_decay = 0.0
            optimal_early_stop_patience = 5

        # â”€â”€ Pct_NS (club): from acbl_hp_search_pct_ns.py --club â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # 20-trial coordinate-descent search on the pruned 1347-feature input
        # (acbl_hp_search_pct_ns_club.csv). Best test_mae=0.263274,
        # variance_ratio=0.165, best_val_loss=0.092705 @ epoch 17.
        #   - The smallest of 4 candidate architectures won. Pre-board signal is
        #     limited; bigger nets just memorize noise without generalizing.
        #   - lr 3e-4 (3Ã— the manual quick-fix). The pruned input is well-
        #     conditioned enough to tolerate a faster step.
        #   - y_range=(0,1) saturated again (test_mae=0.434, ~"predict the
        #     mean"). Sigmoid bound stays off â€” clip downstream if needed.
        #   - weight_decay and bs were essentially flat across candidates;
        #     winners shown but Â±0.0005 in mae either way.
        if y_name == 'Pct_NS':
            optimal_layers = [512, 256, 128]
            optimal_dropout = 0.05
            optimal_lr = 3e-4
            optimal_weight_decay = 1e-4
            optimal_bs = 8192
            optimal_y_range = None
            optimal_early_stop_patience = 5
        # optimal_grad_accum_steps = 2
        # optimal_num_workers = 16
        # optimal_pin_memory = True

        import json
        leftover_shards, leftover_schema = _reusable_shards(savedModelsPath, model_name)
        reusing_shards = bool(reuse_shards and leftover_shards)
        swap_y_df = None
        row_order = None  # set when this target's shards are written with mixed rows
        if (not reusing_shards and shared_shards is not None
                and SHARD_REUSE_TARGETS.get(y_name) == shared_shards['y_name']):
            print(f"Trying to reuse {shared_shards['y_name']} shards for {y_name}...")
            schema_d, swap_y_df = _schema_from_shared_shards(
                acbl_prediction_data_train_file, shared_shards, model_name, y_name,
                layers=optimal_layers, dropout=optimal_dropout, y_range=optimal_y_range,
                keep_ev_duplicates=keep_ev_duplicates,
            )
        if reusing_shards:
            shard_bytes = sum(p.stat().st_size for p in leftover_shards)
            print(f"Reusing {len(leftover_shards)} leftover shards "
                  f"({shard_bytes / (1024**3):.1f} GB) and {leftover_schema.name}")
            with open(leftover_schema, "r", encoding="utf-8") as f:
                schema_d = json.load(f)
        elif swap_y_df is not None:
            print(f"Schema {model_name}_schema.json written from {shared_shards['y_name']}'s features "
                  f"and {swap_y_df.height:,} {y_name} labels; skipping the train load")
        else:
            _log_mem(f"{club_or_tournament}/{y_name} before train load")
            print(f"Loading {acbl_prediction_data_train_filename} for {y_name} shards...")
            working_df_for_training = pl.read_parquet(
                acbl_prediction_data_train_file,
                columns=_input_columns(acbl_prediction_data_train_file, y_name,
                                       keep_ev_duplicates=keep_ev_duplicates),
            )
            print(f"Loaded {acbl_prediction_data_train_filename}: "
                  f"shape:{working_df_for_training.shape} "
                  f"size:{acbl_prediction_data_train_file.stat().st_size}")
            working_df_for_training = _cast_enums_to_categorical(working_df_for_training)
            f64 = working_df_for_training.select(pl.col(pl.Float64)).columns
            assert f64 == [], f"Float64 columns in train frame: {f64}"
            working_df_for_training = _prepare_target_frame(
                working_df_for_training, y_name, for_training=True
            )
            print(f"   Training on {len(working_df_for_training.columns)} features "
                  f"(including target '{y_name}')")
            _log_mem(f"{club_or_tournament}/{y_name} after train prepare")
            schema_d = generate_and_save_schema(
                working_df_for_training,
                savedModelsPath,
                model_name,
                y_name,
                layers=optimal_layers,
                dropout=optimal_dropout,
                apply_scaling_parameters=True,
                y_range=optimal_y_range,
                verbose=True
            )
        model_type = schema_d['model_type']
        print(f"Model type detected: {model_type}")
        print(f"ðŸ—ï¸ Architecture saved in schema: {optimal_layers} (dropout={optimal_dropout}, y_range={optimal_y_range})")

        # Verify schema contains correct architecture
        schema_layers = schema_d.get('mlp_layers', schema_d.get('layers', []))
        print(f"ðŸ” Schema layers: {schema_layers}")
        if schema_layers != optimal_layers:
            print(f"âš ï¸ WARNING: Schema layers don't match! Expected {optimal_layers}, got {schema_layers}")

        if swap_y_df is not None:
            # Drop every other shard set (and any interrupted swap), then
            # rewrite the shared shards with this target's y.
            keep = set(shared_shards['shards'])
            for p in list(savedModelsPath.glob("*model_shard_*.pt")) + list(savedModelsPath.glob("*model_shard_*.pt.tmp")):
                if p.is_file() and p not in keep:
                    p.unlink()
            swap_started = time.time()
            if shared_shards.get('row_order') is not None:
                # The shared shards hold the rows in this order, not file order.
                swap_y_df = swap_y_df[pl.Series(shared_shards['row_order'], dtype=pl.UInt32)]
            _swap_shard_targets(shared_shards['shards'], schema_d, swap_y_df)
            print(f"Rewrote {len(shared_shards['shards'])} {shared_shards['y_name']} shards with "
                  f"{y_name} targets in {time.time() - swap_started:.1f}s")
            swap_y_df = None
        elif not reusing_shards:
            # remove all shards to free up space.
            print("Removing all shards to free up space...")
            for p in savedModelsPath.glob("*model_shard_*.pt"):
                if p.is_file():
                    p.unlink()

            # Create shards from training data WITHOUT split indicators
            # Ensure at least 2 shards so validation has data
            import math
            num_rows = len(working_df_for_training)
            est_shards = math.ceil(num_rows / optimal_shard_rows_count) if optimal_shard_rows_count else 0
            effective_shard_rows_count = optimal_shard_rows_count
            if est_shards < 2 and num_rows > 0:
                effective_shard_rows_count = max(1, num_rows // 2)
                print(f"[shards] Adjusted shard_rows_count from {optimal_shard_rows_count:,} to {effective_shard_rows_count:,} to ensure a validation shard (rows={num_rows:,})")
            if shuffle_rows:
                # The trainer validates on the last shard; keep those rows (the
                # newest) in place and mix all the others.
                row_order = shuffled_train_row_order(num_rows, effective_shard_rows_count, n_valid_shards=1)
                print(f"[shards] Training rows mixed with a seeded shuffle; "
                      f"last shard (validation) left in file order")
            create_torch_shards(
                working_df_for_training,  # WITHOUT split indicators
                schema_d,
                shard_rows_count=effective_shard_rows_count,
                apply_scaling=True,  # Enable scaling of features
                row_order=row_order,
            )
            print("Feature scaling enabled for inputs; targets remain unscaled")
            print("Split indicators excluded from training shards")
        # Only shards built from this run's train frame are offered to a later
        # target; leftover (--reuse-shards) or swapped sets are not.
        shared_shards = None
        if working_df_for_training is not None and y_name in SHARD_REUSE_TARGETS.values():
            built, _ = _reusable_shards(savedModelsPath, model_name)
            if built:
                shared_shards = {'y_name': y_name, 'schema': schema_d,
                                 'shards': built, 'rows': len(working_df_for_training),
                                 'row_order': row_order}

        # takes 10m/12m
        # Remove old shards if they exist. Determine scale parameters, scale, create shard files.
        # todo: CategoricalRemappingWarning: Local categoricals have different encodings, expensive re-encoding is done to perform this merge operation.
        #     Consider using a StringCache or an Enum type if the categories are known in advance. shard_df.select(
        # This will automatically detect that 'Pct_NS' is regression and 'Declarer_Direction' is classification
        device = 'cuda' # 'cuda' or 'cpu'

        # CUDA diagnostics to catch unintended CPU fallback
        try:
            import torch, sys
            print(f"[CUDA] requested={device} available={torch.cuda.is_available()} exe={sys.executable}")
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available in this process. Check environment/kernel.")
        except Exception as e:
            print(f"[CUDA] diagnostic error: {e}")

        # Check actual target distribution (only while the train frame is still loaded)
        if model_type == 'regression' and working_df_for_training is not None:
            target_stats = working_df_for_training[y_name].describe()
            print(f"Target distribution: {target_stats}")
            actual_min = float(working_df_for_training[y_name].min())
            actual_max = float(working_df_for_training[y_name].max())
            print(f"Actual range: {actual_min:.3f} to {actual_max:.3f}")

        # Class weights: disabled for both classifiers.
        # The hp search (acbl_hp_search_contract.py, 17 trials) showed that
        # ALL inverse-frequency variants â€” full, sqrt, and log â€” degraded
        # Contract test_accuracy vs unweighted training:
        #   class_weights=None              â†’ 0.3131
        #   class_weights=log_inverse_freq  â†’ 0.3087  (-0.4 pp)
        #   class_weights=sqrt_inverse_freq â†’ 0.2788  (-3.4 pp)
        #   class_weights=inverse_freq (old)â†’ 0.1942  (-11.9 pp; broke training)
        # The model learns the natural class distribution better than any
        # reweighting. Declarer_Direction is balanced across N/E/S/W and was
        # never weighted. To re-enable an experiment, see compute_class_counts
        # + class_weights_from_counts in acbl_hp_search_lib.py.
        class_weights: Optional[List[float]] = None

        # Free the train frame before shard training. Test is loaded only after
        # epochs finish, so training peak is one 24 GB shard plus the model.
        working_df_for_training = None
        gc.collect()
        _log_mem(f"{club_or_tournament}/{y_name} before train_model_from_shards")

        # Adjust batch size for small dataset
        # optimal_bs = 512  # Smaller batch to add gradient noise
        # print(f"ðŸ”§ Adjusting batch size from 32768 to {optimal_bs} for dataset size {len(working_df)}")

        try:
            import matplotlib.pyplot as plt
            plt.close('all')
        except Exception:
            pass
        target_started = time.time()
        model, model_path, stats = train_model_from_shards(
            schema_d,
            # Training-only parameters (do not affect inference)
            epochs=optimal_epochs,
            bs=optimal_bs,
            lr=optimal_lr,
            use_amp=optimal_use_amp,  # Disable AMP to prevent numerical instability
            weight_decay=optimal_weight_decay,  # Minimal regularization
            device=device,
            seed=42,
            early_stop_patience=optimal_early_stop_patience,
            class_weights=class_weights,
            shard_loader=shard_loader or SHARD_LOADER_DEFAULT,
            verbose=True
        )
        pth = pathlib.Path(model_path) if model_path else savedModelsPath / f"{model_name}.pth"
        if not pth.is_file() or pth.stat().st_mtime < target_started - 1:
            raise RuntimeError(
                f"Training did not write a fresh model for {model_name}: {pth}"
            )

        _log_mem(f"{club_or_tournament}/{y_name} after train, before test load")
        print(f"Loading {acbl_prediction_data_test_filename} for {y_name} eval...")
        working_test_df = pl.read_parquet(
            acbl_prediction_data_test_file,
            columns=_input_columns(acbl_prediction_data_test_file, y_name,
                                   keep_ev_duplicates=keep_ev_duplicates),
        )
        print(f"Loaded {acbl_prediction_data_test_filename}: "
              f"shape:{working_test_df.shape} "
              f"size:{acbl_prediction_data_test_file.stat().st_size}")
        working_test_df = _cast_enums_to_categorical(working_test_df)
        working_test_df = _prepare_target_frame(
            working_test_df, y_name, for_training=False
        )

        print(f"Capturing input data for model: {model_name}")

        # Save input data for debugging
        input_capture_path = outputPath.joinpath(
            f"debug_input_{club_or_tournament}_{y_name.lower()}.parquet"
        )
        if save_debug_input:
            working_test_df.write_parquet(input_capture_path)
            print(f"âœ… Input data saved to: {input_capture_path}")
            print(f"   Shape: {working_test_df.shape}")
            print(f"   Columns: {len(working_test_df.columns)}")
        else:
            print(f"Skipping {input_capture_path.name} (pass --save-debug-input to write it)")

        # === Schema alignment + prediction ===
        import json
        from pathlib import Path

        schema_path = Path(savedModelsPath) / f"{model_name}_schema.json"
        print(f"Loading schema from: {schema_path}")
        with open(schema_path, "r") as f:
            schema = json.load(f)

        expected_dtypes = schema.get("feature_dtypes")
        if not expected_dtypes:
            raise ValueError(f"Schema missing 'feature_dtypes'. Keys: {list(schema.keys())}")
        expected_features = list(expected_dtypes.keys())
        print(f"Expected features: {len(expected_features)}")

        # Identify differences vs inference df
        extra = [c for c in working_test_df.columns if c not in expected_features]
        missing = [c for c in expected_features if c not in working_test_df.columns]
        print(f"Extra columns ({len(extra)}): {extra}")
        print(f"Missing columns ({len(missing)}): {missing}")

        # Add missing columns with safe defaults
        def default_for_dtype(dtype_str):
            if dtype_str is None: return None
            ds = str(dtype_str).lower()
            if "int" in ds: return 0
            if "float" in ds: return 0.0
            if "bool" in ds: return False
            return None

        if missing:
            for col in missing:
                dtype = expected_dtypes.get(col)
                working_test_df = working_test_df.with_columns(pl.lit(default_for_dtype(dtype)).alias(col))
                print(f"  Added missing column: {col} with dtype {dtype}")

        # Preserve target (if present) and drop only truly extra features
        y_series = working_test_df[y_name] if y_name in working_test_df.columns else None
        extra_features = [c for c in extra if c != y_name]
        if extra_features:
            working_test_df = working_test_df.drop(extra_features)
            print(f"  Dropped {len(extra_features)} extra columns (kept target '{y_name}')")

        # Select features in training order
        features_df = working_test_df.select(expected_features)

        # Predict on features-only df
        prediction_df = predict_model(savedModelsPath, model_name, features_df, device=device)

        # Attach target back for evaluation/analysis (if preserved)
        if y_series is not None:
            prediction_df = prediction_df.with_columns([y_series.alias(y_name)])

        # Save predictions for debugging
        predictions_capture_path = outputPath.joinpath(
            f"debug_predictions_{club_or_tournament}_{y_name.lower()}.parquet"
        )
        prediction_df.write_parquet(predictions_capture_path)
        print(f"âœ… Predictions saved to: {predictions_capture_path}")
        print(f"   Shape: {prediction_df.shape}")

        print(prediction_df)

        if model_type == 'regression':
            # Quick variance check
            check_prediction_variance(prediction_df, y_name, f"{y_name}_Pred")

        match y_name:
            case 'Contract':
                # only need level strain for confusion matrix
                contract_df = prediction_df.with_columns([
                    pl.col(y_name).cast(pl.Utf8).str.slice(0, 2).cast(pl.Categorical).alias('Level_Strain'),
                    pl.col(f'{y_name}_Pred').cast(pl.Utf8).str.slice(0, 2).cast(pl.Categorical).alias('Level_Strain_Pred'),
                ])
                analyze_prediction_results(contract_df, 'Level_Strain', create_plots=False)
            case _:
                analyze_prediction_results(prediction_df, y_name, create_plots=False)

        fi = display_feature_importances(savedModelsPath, model_name, top_n=50, bottom_n=50, return_df=False)
        print(fi.head(10))
        acbl_club_model_data_importance_filename = savedModelsPath.joinpath(f"{model_name}_importance.csv")
        acbl_club_model_data_importance_file = acblPath.joinpath(acbl_club_model_data_importance_filename)
        fi.write_csv(acbl_club_model_data_importance_file, quote_style='non_numeric', include_bom=True)
        print(f"Saved {acbl_club_model_data_importance_filename}: shape:{fi.shape} size:{acbl_club_model_data_importance_file.stat().st_size}")

        # â”€â”€ OOF stacking generation: disabled â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Pct_NS no longer consumes Declarer_Direction or Contract as features (see
        # `targets_to_keep` above), so there is no downstream consumer for OOF
        # predictions. The 2-fold OOF generation step (~equal in cost to the main
        # classifier training itself) is therefore skipped. Only the full-model test
        # predictions are cached, in case future code re-enables stacking.
        if y_name in ('Declarer_Direction', 'Contract'):
            pred_col = f"{y_name}_Pred"
            if pred_col in prediction_df.columns:
                test_classifier_preds[y_name] = prediction_df.select([pred_col])
                print(f"ðŸ“¦ Cached full-model test predictions for {y_name}: {len(prediction_df):,} rows")

        # Free per-target intermediates and GPU cache
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        working_test_df = None
        for _v in ['prediction_df', 'features_df', 'y_series', 'contract_df']:
            if _v in locals():
                try:
                    del locals()[_v]
                except Exception:
                    pass
        gc.collect()
        _log_mem(f"{club_or_tournament}/{y_name} after eval freed")

    if 'Pct_NS' in selected_targets:
        import json
        import acbl_prediction_rank_eval
        ranking = acbl_prediction_rank_eval.evaluate_ranking(
            club_or_tournament, input_suffix, predictions_dir=outputPath)
        rank_path = outputPath.joinpath(f"acbl_{club_or_tournament}_prediction_rank_metrics.json")
        rank_path.write_text(json.dumps({"side": club_or_tournament, "ranking": ranking}, indent=2), encoding="utf-8")
        print(f"{club_or_tournament} section-rank Spearman: model {ranking['model_raw']['mean_spearman']:.4f}, "
              f"Elo line {ranking['elo_line_raw']['mean_spearman']:.4f}. Wrote {rank_path}")

    print(f"{club_or_tournament} elapsed time in seconds: {time.time()-t}")
    print("-" * 70, "\n")


if __name__ == "__main__":
    mlBridge.pd_options_display()
    (cli_modes, cli_targets, cli_suffix, cli_reuse_shards, cli_save_debug_input,
     cli_keep_ev_duplicates, cli_out_dir, cli_shuffle_rows, cli_shard_loader) = _parse_cli_args()
    if cli_out_dir is not None:
        outputPath = cli_out_dir
        savedModelsPath = cli_out_dir.joinpath('SavedModels')
        outputPath.mkdir(parents=True, exist_ok=True)
        print(f"Writing models to {savedModelsPath} and debug/rank files to {outputPath}")
    savedModelsPath.mkdir(parents=True, exist_ok=True)

    from mlBridge import print_started, print_ended
    program_start_time = print_started()

    try:
        for club_or_tournament in cli_modes:
            train_predictions(club_or_tournament, targets=cli_targets,
                              input_suffix=cli_suffix, reuse_shards=cli_reuse_shards,
                              save_debug_input=cli_save_debug_input,
                              keep_ev_duplicates=cli_keep_ev_duplicates,
                              shuffle_rows=cli_shuffle_rows,
                              shard_loader=cli_shard_loader)
    except KeyboardInterrupt:
        print("Interrupted during training", file=sys.stderr, flush=True)
        sys.exit(130)

    print_ended(program_start_time)

# # important! make sure saved model files are moved to the proper place for inferencing.

# # ðŸ” DEBUG COMPARISON CELL - Read captured data and compare accuracy
# print("=" * 80)
# print("ðŸ” DEBUGGING CAPTURED DATA AND PREDICTIONS")
# print("=" * 80)

# # Define paths for captured data
# debug_files = {}
# for y_name in y_names:
#     input_path = acblPath.joinpath(f"debug_input_{y_name.lower()}.parquet")
#     predictions_path = acblPath.joinpath(f"debug_predictions_{y_name.lower()}.parquet")
    
#     if input_path.exists() and predictions_path.exists():
#         debug_files[y_name] = {
#             'input_path': input_path,
#             'predictions_path': predictions_path
#         }
#         print(f"âœ… Found debug files for {y_name}")
#     else:
#         print(f"âŒ Missing debug files for {y_name}")
#         if not input_path.exists():
#             print(f"   Missing: {input_path}")
#         if not predictions_path.exists():
#             print(f"   Missing: {predictions_path}")

# print(f"\nðŸ“Š Found debug files for {len(debug_files)} targets: {list(debug_files.keys())}")

# # Process each captured dataset
# for y_name, paths in debug_files.items():
#     print(f"\n{'='*60}")
#     print(f"ðŸŽ¯ ANALYZING {y_name.upper()}")
#     print(f"{'='*60}")
    
#     # Load captured input data
#     print(f"ðŸ“¥ Loading input data from: {paths['input_path']}")
#     captured_input_df = pl.read_parquet(paths['input_path'])
#     print(f"   Input shape: {captured_input_df.shape}")
    
#     # Load captured predictions
#     print(f"ðŸ“¥ Loading predictions from: {paths['predictions_path']}")
#     captured_predictions_df = pl.read_parquet(paths['predictions_path'])
#     print(f"   Predictions shape: {captured_predictions_df.shape}")
    
#     # Show basic info about the captured data
#     print(f"\nðŸ“Š INPUT DATA SUMMARY:")
#     print(f"   Columns: {len(captured_input_df.columns)}")
#     print(f"   Rows: {len(captured_input_df):,}")
#     if 'Date' in captured_input_df.columns:
#         date_range = captured_input_df['Date'].describe()
#         print(f"   Date range: {date_range}")
    
#     print(f"\nðŸ“Š PREDICTIONS SUMMARY:")
#     pred_col = f"{y_name}_Pred"
#     if pred_col in captured_predictions_df.columns:
#         if y_name == 'Pct_NS':  # Regression
#             pred_stats = captured_predictions_df[pred_col].describe()
#             actual_stats = captured_predictions_df[y_name].describe()
#             print(f"   Predicted {pred_col}: {pred_stats}")
#             print(f"   Actual {y_name}: {actual_stats}")
            
#             # Calculate accuracy metrics for regression
#             mse = ((captured_predictions_df[pred_col] - captured_predictions_df[y_name]) ** 2).mean()
#             mae = (captured_predictions_df[pred_col] - captured_predictions_df[y_name]).abs().mean()
#             print(f"   MSE: {mse:.6f}")
#             print(f"   MAE: {mae:.6f}")
            
#             # Variance analysis
#             check_prediction_variance(captured_predictions_df, y_name, pred_col)
            
#         else:  # Classification (Contract, Declarer_Direction)
#             # Show prediction distribution
#             pred_counts = captured_predictions_df[pred_col].value_counts().sort(pred_col)
#             actual_counts = captured_predictions_df[y_name].value_counts().sort(y_name)
#             print(f"   Unique predictions: {captured_predictions_df[pred_col].n_unique()}")
#             print(f"   Unique actuals: {captured_predictions_df[y_name].n_unique()}")
            
#             # Calculate accuracy
#             accuracy = (captured_predictions_df[pred_col] == captured_predictions_df[y_name]).mean()
#             print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            
#             # Show top predictions vs actuals
#             print(f"\n   Top 10 predicted values:")
#             print(pred_counts.head(10))
#             print(f"\n   Top 10 actual values:")
#             print(actual_counts.head(10))
    
#     # ðŸ”„ RE-RUN PREDICTION ON CAPTURED INPUT FOR COMPARISON
#     print(f"\nðŸ”„ RE-RUNNING PREDICTION ON CAPTURED INPUT...")
#     model_name = f"acbl_{club_or_tournament}_predicted_{y_name.lower()}_torch_model"
    
#     try:
#         # Re-run prediction using the same input
#         new_prediction_df = predict_model(savedModelsPath, model_name, captured_input_df)
#         new_prediction_df = new_prediction_df.with_columns([
#             captured_input_df[y_name].alias(y_name),
#         ])
        
#         print(f"âœ… New prediction completed")
#         print(f"   New predictions shape: {new_prediction_df.shape}")
        
#         # Compare old vs new predictions
#         print(f"\nðŸ” COMPARING OLD vs NEW PREDICTIONS:")
        
#         if pred_col in captured_predictions_df.columns and pred_col in new_prediction_df.columns:
#             # Check if predictions are identical
#             old_preds = captured_predictions_df[pred_col]
#             new_preds = new_prediction_df[pred_col]
            
#             if y_name == 'Pct_NS':  # Regression - use tolerance for floating point comparison
#                 tolerance = 1e-6
#                 identical = (old_preds - new_preds).abs().max() < tolerance
#                 max_diff = (old_preds - new_preds).abs().max()
#                 mean_diff = (old_preds - new_preds).abs().mean()
#                 print(f"   Max difference: {max_diff:.8f}")
#                 print(f"   Mean difference: {mean_diff:.8f}")
#                 print(f"   Identical (within {tolerance}): {identical}")
#             else:  # Classification - exact comparison
#                 identical = (old_preds == new_preds).all()
#                 different_count = (old_preds != new_preds).sum()
#                 print(f"   Identical predictions: {identical}")
#                 print(f"   Different predictions: {different_count:,} out of {len(old_preds):,}")
                
#                 if different_count > 0:
#                     print(f"   Percentage different: {different_count/len(old_preds)*100:.4f}%")
            
#             # Compare accuracies
#             if y_name != 'Pct_NS':  # Classification accuracy
#                 old_accuracy = (captured_predictions_df[pred_col] == captured_predictions_df[y_name]).mean()
#                 new_accuracy = (new_prediction_df[pred_col] == new_prediction_df[y_name]).mean()
#                 print(f"   Old accuracy: {old_accuracy:.6f} ({old_accuracy*100:.4f}%)")
#                 print(f"   New accuracy: {new_accuracy:.6f} ({new_accuracy*100:.4f}%)")
#                 print(f"   Accuracy difference: {new_accuracy - old_accuracy:.6f}")
#             else:  # Regression metrics
#                 old_mse = ((captured_predictions_df[pred_col] - captured_predictions_df[y_name]) ** 2).mean()
#                 new_mse = ((new_prediction_df[pred_col] - new_prediction_df[y_name]) ** 2).mean()
#                 print(f"   Old MSE: {old_mse:.8f}")
#                 print(f"   New MSE: {new_mse:.8f}")
#                 print(f"   MSE difference: {new_mse - old_mse:.8f}")
        
#     except Exception as e:
#         print(f"âŒ Error re-running prediction: {str(e)}")
#         print(f"   This might indicate a problem with the model or input data")

# print(f"\n{'='*80}")
# print("ðŸŽ¯ DEBUGGING SUMMARY COMPLETE")
# print("ðŸ“ Use this information to compare with results from the other program")
# print("ðŸ” Look for differences in:")
# print("   - Input data shape and content")
# print("   - Prediction distributions")
# print("   - Accuracy metrics")
# print("   - Consistency between runs")
# print("="*80)
# # Test the updated schema generation with feature dtypes
# print("=" * 80)
# print("ðŸ§ª TESTING UPDATED SCHEMA GENERATION WITH FEATURE DTYPES")
# print("=" * 80)

# # Create a small test dataframe to verify schema generation
# test_df = model_df.head(100).select([
#     'Contract', 'Declarer_Direction', 'Pct_NS',  # targets
#     'Board', 'Dealer', 'Vul_NS', 'Vul_EW',      # basic features
#     'C_ED7', 'C_WH2', 'QT_W',                   # sample features of different types
#     'Date'                                       # date feature
# ])

# print(f"ðŸ“Š Test dataframe shape: {test_df.shape}")
# print(f"ðŸ“Š Test dataframe schema:")
# for col, dtype in test_df.schema.items():
#     print(f"  {col}: {dtype}")

# # Test schema generation for Contract (classification)
# print(f"\nðŸ”§ Testing schema generation for Contract (classification)...")
# test_model_name = "test_contract_schema"
# test_schema = generate_and_save_schema(
#     test_df, 
#     savedModelsPath, 
#     test_model_name, 
#     'Contract',
#     layers=[64, 32],  # Small architecture for test
#     dropout=0.1,
#     apply_scaling_parameters=True,
#     verbose=True
# )

# print(f"\nâœ… Schema generated successfully!")
# print(f"ðŸ“‹ Schema keys: {list(test_schema.keys())}")

# # Check if feature_dtypes is in the schema
# if 'feature_dtypes' in test_schema:
#     print(f"\nðŸŽ¯ SUCCESS: feature_dtypes found in schema!")
#     print(f"ðŸ“Š Number of features with dtypes: {len(test_schema['feature_dtypes'])}")
#     print(f"ðŸ“Š Sample feature dtypes:")
#     for i, (feature, dtype) in enumerate(test_schema['feature_dtypes'].items()):
#         if i < 10:  # Show first 10
#             print(f"  {feature}: {dtype}")
#         elif i == 10:
#             print(f"  ... and {len(test_schema['feature_dtypes']) - 10} more features")
#             break
# else:
#     print(f"âŒ ERROR: feature_dtypes not found in schema!")

# # Verify schema version
# schema_version = test_schema.get('schema_version', 'unknown')
# print(f"\nðŸ“‹ Schema version: {schema_version}")
# if schema_version == "1.1":
#     print(f"âœ… Schema version updated correctly to 1.1")
# else:
#     print(f"âš ï¸  Schema version is {schema_version}, expected 1.1")

# # Clean up test schema file
# test_schema_file = savedModelsPath / f"{test_model_name}_schema.json"
# if test_schema_file.exists():
#     test_schema_file.unlink()
#     print(f"\nðŸ§¹ Cleaned up test schema file: {test_schema_file}")

# print(f"\n{'='*80}")
# print(f"ðŸŽ‰ SCHEMA TESTING COMPLETE")
# print(f"{'='*80}")

# # ðŸ“‹ SUMMARY: Training Schema Enhanced with Feature Dtypes

# print("=" * 80)
# print("ðŸ“‹ TRAINING SCHEMA ENHANCEMENT SUMMARY")
# print("=" * 80)

# print("""
# ðŸŽ¯ CHANGES MADE:

# 1. âœ… Enhanced generate_and_save_schema_core() function in mlBridgeAiLib.py
#    - Added 'feature_dtypes' mapping to schema
#    - Maps each training feature to its original Polars dtype
#    - Enables precise dtype tracking for training features

# 2. âœ… Updated schema version from "1.0" to "1.1"
#    - Reflects the new feature dtype information
#    - Maintains backward compatibility awareness

# 3. âœ… Enhanced verbose output
#    - Shows count of features with recorded dtypes
#    - Provides better visibility into schema contents

# 4. âœ… Updated both library files
#    - mlBridgeAiLib.py (main file)
#    - mlBridgeAiLib copy.py (backup/alternative file)

# 5. âœ… Added test cell to verify functionality
#    - Tests schema generation with sample data
#    - Validates feature_dtypes presence and content
#    - Confirms schema version update

# ðŸ“Š SCHEMA STRUCTURE (New in v1.1):
# {
#   "schema_version": "1.1",
#   "feature_column_list": [...],
#   "target_column": "...",
#   "feature_dtypes": {
#     "feature1": "Float32",
#     "feature2": "Boolean", 
#     "feature3": "Int32",
#     "feature4": "Categorical",
#     ...
#   },
#   ... (existing fields)
# }

# ðŸ”§ USAGE:
# - The feature_dtypes field contains a mapping of feature_name -> dtype_string
# - Dtype strings are Polars dtype representations (e.g., "Float32", "Boolean", "Categorical")
# - This enables precise tracking of what dtypes were used during training
# - Useful for debugging, validation, and ensuring consistency between training and inference

# ðŸŽ‰ BENEFITS:
# - Better debugging capabilities for dtype mismatches
# - Precise documentation of training feature types
# - Enhanced schema validation possibilities
# - Improved reproducibility and consistency tracking
# """)

# print("=" * 80)
# print("âœ… SCHEMA ENHANCEMENT COMPLETE")
# print("=" * 80)

