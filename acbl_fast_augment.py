"""Exact fast paths for two step 3a calculations (acbl_hand_records_augment.py).

1. Suit-length arrays (mlBridgeAugmentLib.add_suit_length_arrays). A 13-card
   hand has only 560 ordered suit shapes. The original function runs once on a
   560-row table of every shape (same column dtypes as the input) and its six
   output columns are gathered by each row's shape. Per seat.
2. Best contracts by expected value
   (mlBridgeAugmentLib.identify_best_contracts_by_ev). The 54 row-wise maxima
   over the 280 EV_{pair}_{declarer}_{strain}_{level}_{vul} columns and the
   name of the first column holding each maximum, computed with NumPy
   (max/argmax keep the first column on ties, as Polars arg_max does).

Both fall back to the original function whenever the input is outside the
domain checked to match it: nulls, NaN or infinite values, negative zero,
other dtypes, missing or extra EV columns, a different EV column order, or a
suit shape that is not one of the 560. Outputs (names, order, dtypes, values)
are identical to the original; see data/acbl-pipeline-speedups/README.md.

install() replaces the two functions in mlBridgeAugmentLib for this process
only. The augmenter looks them up by name when it runs, so nothing else
changes. ACBL_FAST_3A=0 (or acbl_hand_records_augment.py --no-fast-3a) keeps
the original functions.
"""
from __future__ import annotations

import itertools
import re
from typing import Callable, Dict, List, Tuple

import numpy as np
import polars as pl

_STATS: Dict[str, int] = {'sl_fast': 0, 'sl_fallback': 0, 'ev_fast': 0, 'ev_fallback': 0}


# --------------------------------------------------------------------------
# Suit-length arrays
# --------------------------------------------------------------------------

def _sl_inputs(d: str) -> List[str]:
    return [f'SL_{d}_{s}' for s in 'CDHS']


def _shape_index(c, d, h, s) -> np.ndarray:
    return c + 14 * (d + 14 * (h + 14 * s))


_SL_LOOKUPS: Dict[Tuple, Tuple[np.ndarray, pl.DataFrame]] = {}


def _sl_lookup(direction: str, dtypes: Tuple, reference: Callable) -> Tuple[np.ndarray, pl.DataFrame]:
    key = (direction, dtypes, reference)
    hit = _SL_LOOKUPS.get(key)
    if hit is not None:
        return hit
    names = _sl_inputs(direction)
    shapes = [(*v, 13 - sum(v)) for v in itertools.product(range(14), repeat=3) if sum(v) <= 13]
    arr = np.asarray(shapes, dtype=np.int64)
    table = pl.DataFrame({n: pl.Series(n, arr[:, i]).cast(dt) for i, (n, dt) in enumerate(zip(names, dtypes))})
    ix = np.full(14 ** 4, -1, dtype=np.int64)
    ix[_shape_index(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])] = np.arange(len(arr))
    out = reference(table, direction)
    if out.height != len(arr):
        raise RuntimeError('suit-length reference changed the row count')
    added = out.select([c for c in out.columns if c not in table.columns])
    _SL_LOOKUPS[key] = (ix, added)
    return ix, added


def add_suit_length_arrays_fast(df: pl.DataFrame, direction: str, reference: Callable) -> pl.DataFrame:
    names = _sl_inputs(direction)
    if df.height == 0 or direction not in ('N', 'E', 'S', 'W') or any(n not in df.columns for n in names):
        _STATS['sl_fallback'] += 1
        return reference(df, direction)
    cols = [df.get_column(n) for n in names]
    if any((not c.dtype.is_integer()) or c.null_count() for c in cols):
        _STATS['sl_fallback'] += 1
        return reference(df, direction)
    vals = [c.to_numpy().astype(np.int64, copy=False) for c in cols]
    if any(v.min() < 0 or v.max() > 13 for v in vals):
        _STATS['sl_fallback'] += 1
        return reference(df, direction)
    ix, added = _sl_lookup(direction, tuple(c.dtype for c in cols), reference)
    rows = ix[_shape_index(*vals)]
    if rows.min() < 0:  # a hand that does not hold 13 cards
        _STATS['sl_fallback'] += 1
        return reference(df, direction)
    _STATS['sl_fast'] += 1
    gathered = added.select(pl.all().gather(pl.Series(rows, dtype=pl.UInt32)))
    return df.with_columns(gathered.get_columns())


# --------------------------------------------------------------------------
# Best contracts by EV
# --------------------------------------------------------------------------

_PAIRS = ['NS', 'EW']
_STRAINS = 'SHDCN'
_VULS = ['NV', 'V']
# Canonical input order: pair, declarer in that pair, strain, level, vulnerability.
EV_COLUMNS = [f'EV_{p}_{d}_{s}_{l}_{v}' for p in _PAIRS for d in p for s in _STRAINS
              for l in range(1, 8) for v in _VULS]
_EV_ALL = re.compile(r'^EV_(NS|EW)_[NESW]_[SHDCN]_[1-7]_(NV|V)$')
_CHUNK_ROWS = 250_000


def _ev_groups() -> List[Tuple[str, str, Tuple]]:
    """(output name, vul, index into the (pair, declarer, strain) axes), in the
    insertion order of identify_best_contracts_by_ev's dict."""
    out = []
    for vi, v in enumerate(_VULS):
        out.append((f'EV_{v}_Max', v, ()))
        for pi, p in enumerate(_PAIRS):
            out.append((f'EV_{p}_{v}_Max', v, (pi,)))
            for di, d in enumerate(p):
                out.append((f'EV_{p}_{d}_{v}_Max', v, (pi, di)))
                for si, s in enumerate(_STRAINS):
                    out.append((f'EV_{p}_{d}_{s}_{v}_Max', v, (pi, di, si)))
    return out


_GROUPS = _ev_groups()
# Names of the candidate columns for each group, in input order.
_GROUP_NAMES: Dict[str, pl.Series] = {}
for _name, _v, _sel in _GROUPS:
    _cands = [c for c in EV_COLUMNS if c.endswith(f'_{_v}')]
    _grid = np.array(_cands, dtype=object).reshape(2, 2, 5, 7)[_sel].reshape(-1)
    _GROUP_NAMES[_name] = pl.Series(_name + '_Col', list(_grid), dtype=pl.String)


def _ev_eligible(df: pl.DataFrame) -> bool:
    if df.height == 0:
        return False
    matched = [c for c in df.columns if _EV_ALL.match(c)]
    if matched != EV_COLUMNS:
        return False
    return all(df.schema[c] == pl.Float32 for c in EV_COLUMNS)


def _ev_chunk(view: pl.DataFrame) -> Dict[str, pl.Series] | None:
    n = view.height
    # m[v][row, k]: k runs over (pair, declarer, strain, level) for vul v.
    m = np.empty((2, n, 140), dtype=np.float32)
    for j, name in enumerate(EV_COLUMNS):
        m[j % 2, :, j // 2] = view.get_column(name).to_numpy()
    if not np.isfinite(m).all() or (np.signbit(m) & (m == 0)).any():
        return None
    out: Dict[str, pl.Series] = {}
    levels = {}
    for vi, v in enumerate(_VULS):
        # One pass per level: the maximum of a group is the maximum of its
        # subgroups' maxima, and the first subgroup holding it contains the
        # first column holding it, so ties resolve as a flat argmax would.
        vals = m[vi].reshape(n, 20, 7)          # (pair, declarer, strain) x level
        idx = vals.argmax(axis=2)
        vals = np.take_along_axis(vals, idx[:, :, None], axis=2)[:, :, 0]
        levels[(v, 3)] = (vals, idx)            # per strain: index within 7
        for size, width, depth in ((5, 7, 2), (2, 35, 1), (2, 70, 0)):
            groups = vals.reshape(n, -1, size)
            pick = groups.argmax(axis=2)
            vals = np.take_along_axis(groups, pick[:, :, None], axis=2)[:, :, 0]
            idx = pick * width + np.take_along_axis(idx.reshape(n, -1, size), pick[:, :, None], axis=2)[:, :, 0]
            levels[(v, depth)] = (vals, idx)
    for name, v, sel in _GROUPS:
        vals, idx = levels[(v, len(sel))]
        flat = int(np.ravel_multi_index(sel, (2, 2, 5)[:len(sel)])) if sel else 0
        out[name] = pl.Series(name, vals[:, flat], dtype=pl.Float32)
        out[name + '_Col'] = _GROUP_NAMES[name].gather(pl.Series(idx[:, flat], dtype=pl.UInt32))
    return out


def identify_best_contracts_by_ev_fast(df: pl.DataFrame, reference: Callable) -> pl.DataFrame:
    if not _ev_eligible(df):
        _STATS['ev_fallback'] += 1
        return reference(df)
    order = [c for name, _, _ in _GROUPS for c in (name, name + '_Col')]
    view = df.select(EV_COLUMNS)
    parts = []
    for start in range(0, view.height, _CHUNK_ROWS):
        chunk = view.slice(start, _CHUNK_ROWS).rechunk()
        cols = _ev_chunk(chunk)
        if cols is None:
            _STATS['ev_fallback'] += 1
            return reference(df)
        parts.append(pl.DataFrame([cols[c] for c in order]))
    _STATS['ev_fast'] += 1
    return pl.concat(parts, rechunk=False)


# --------------------------------------------------------------------------

def install(lib) -> None:
    """Replace the two functions in the mlBridgeAugmentLib module `lib`."""
    if getattr(lib, '_acbl_fast_3a_installed', False):
        return
    ref_sl = lib.add_suit_length_arrays
    ref_ev = lib.identify_best_contracts_by_ev

    def add_suit_length_arrays(df, direction):
        return add_suit_length_arrays_fast(df, direction, ref_sl)

    def identify_best_contracts_by_ev(df):
        return identify_best_contracts_by_ev_fast(df, ref_ev)

    add_suit_length_arrays.__doc__ = ref_sl.__doc__
    identify_best_contracts_by_ev.__doc__ = ref_ev.__doc__
    lib.add_suit_length_arrays = add_suit_length_arrays
    lib.identify_best_contracts_by_ev = identify_best_contracts_by_ev
    lib._acbl_fast_3a_installed = True


def stats() -> Dict[str, int]:
    return dict(_STATS)
