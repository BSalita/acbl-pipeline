# ACBL Model Training Results

Append-only log of prediction-model training runs (`acbl_prediction_train.py`,
stage 5c of `acbl_all.bat`). One dated entry per run, newest first.

Purpose: longitudinal comparison across retrains. Raw console output lives in
`logs/`; numbers that justify code decisions (architectures, thresholds) stay
as comments next to the code they justify (see e.g. the hp-search notes in
`acbl_prediction_train.py`).

Reading the metrics:

- **Declarer_Direction / Contract** (classification): accuracy on the held-out
  test split vs the majority-class baseline. Macro F1 is heavily penalized by
  rare classes (doubled/redoubled contracts), so accuracy + lift is the
  headline number.
- **Pct_NS** (regression): MAE and variance ratio (pred_std / actual_std).
  Single-board matchpoint percentage is mostly noise; the empirical ceiling
  found by hp search (17 trials, 2026-04) is MAE ~0.263, variance ratio ~0.165.
  Matching that ceiling is success, not underfitting to be "fixed".

---

## 2026-12-20 (full retrain after the 2a double-dummy token fix)

Data: rebuilt from step 2a on 2026-12-19 after c85f3e6/bcc9a16, which keep
hand records whose ACBL double-dummy summary has split or malformed tokens
(they were dropped before). Tournament board results grew by about 24%; club
barely changed. No existing result was lost or changed. Step 4 ran the joint
club + tournament player Elo with the K decay of 2026-12-17. Test cutoff
2026-01-01, so the test rows differ from the 2026-12-03 models' (new rows in
them).

| | 2026-12-03 models | 2026-12-20 |
|---|---|---|
| Club Declarer_Direction accuracy | 0.6670 | 0.6664 |
| Club Contract accuracy | 0.4331 | 0.4332 |
| Club Pct_NS MAE | 0.2583 | 0.2581 |
| Club section-rank Spearman (model / Elo line) | 0.4807 / 0.4751 | 0.4840 / 0.4781 |
| Tournament Declarer_Direction accuracy | 0.6571 | 0.6586 |
| Tournament Contract accuracy | 0.4467 | 0.4461 |
| Tournament Pct_NS MAE | 0.2504 | 0.2506 |
| Tournament section-rank Spearman (model / Elo line) | 0.4251 / 0.4217 | 0.4396 / 0.4376 |

Level with the 2026-12-03 models within 0.002 on every accuracy and MAE; the
section-rank Spearman rose with the Elo line. Published to prod on
2026-12-20.

### Time (retrain)

10 h 37 m for all 6 models (2026-12-20 02:53 -> 13:29): club 8 h 18 m,
tournament 2 h 19 m, with the staged shard loader (03b9ff0); nothing else
heavy running. Club Declarer_Direction epochs took 274 to 502 s (445 to 928 s
on 2026-12-03). The 2026-12-01 and 2026-12-03 retrains took 13.5 h and 12.6 h.
The whole rebuild from 2a to the end of 5c took about 18.5 h; per-step times
are in the TIME tags of `acbl_all.bat`.

---

## 2026-11-15 (full retrain on the 2026-11-14 data; two training defects fixed)

Data: rebuilt from step 2a on 2026-11-14 with the repeated club hand records
removed. Club 61,291,826 train + 12,055,473 test rows, tournament 17,697,878 +
1,283,106, test cutoff 2026-01-01. 5c reads 2,122 (club) / 2,116 (tournament)
of 6,042 columns; Pct_NS is pruned to 1,341 / 1,335 inputs. The test rows are
not the ones the October models were scored on (six more weeks of data, no
repeated club results), so the October column is a guide, not an exact
comparison.

Two full runs of all six models:

1. 2026-11-14 14:07 to 2026-11-15 00:49 (10 h 42 m). These models had the two
   defects below. Kept with their test predictions in
   `F:\bridge\data\acbl\SavedModels_20261114_unscaled_pair_elo`.
2. 2026-11-15 02:32 to 13:31 (10 h 59 m), with both fixes. These are the models
   now in `SavedModels`. Log: `logs/acbl_all_20261115_retrain_5c/5c.log`.

Contract accuracy below is an exact match (level, strain, declarer, doubling),
computed from `debug_predictions_*_contract.parquet`. The 5c log's Contract
"Accuracy" compares level and strain only and is listed separately.

| Test set | 2026-10 models | 2026-11-14 (both defects) | 2026-11-15 retrain |
|---|---|---|---|
| Club Declarer_Direction accuracy | 0.6644 | 0.6622 | 0.6648 |
| Club Declarer_Direction macro F1 | 0.664 | 0.664 | 0.669 |
| Club Declarer_Direction best val_acc (epoch) | | 0.6730 (20) | 0.6747 (18) |
| Club Contract accuracy | 0.3795 | 0.3771 | 0.3793 |
| Club Contract, level and strain only | | 0.4296 | 0.4320 |
| Club Contract best val_acc (epoch) | | 0.3848 (19) | 0.3872 (19) |
| Club Pct_NS MAE | 0.2595 | 0.2588 | 0.2589 |
| Club Pct_NS variance ratio | 0.167 | 0.211 | 0.194 |
| Club section rank Spearman, model / seat-Elo line | 0.456 / 0.433 | 0.458 / 0.436 | 0.462 / 0.436 |
| Tournament Declarer_Direction accuracy | 0.6574 | 0.6393 | 0.6568 |
| Tournament Declarer_Direction macro F1 | 0.657 | 0.638 | 0.656 |
| Tournament Contract accuracy | 0.3843 | 0.3715 | 0.3829 |
| Tournament Contract, level and strain only | | 0.4411 | 0.4472 |
| Tournament Pct_NS MAE | 0.2514 | 0.2514 | 0.2514 |
| Tournament Pct_NS variance ratio | 0.164 | 0.163 | 0.163 |
| Tournament section rank Spearman, model / seat-Elo line | | 0.368 / 0.339 | 0.372 / 0.339 |

The 2026-10 column is the 2026-10-08 run, except the tournament classifiers,
which are the 2026-10-24 A/B models. Majority baselines for the retrain: club
Declarer_Direction 0.2635 (N), club Contract 0.0408 (3NN, 412 test classes),
tournament Declarer_Direction 0.2623 (N), tournament Contract 0.0433 (3NN,
378 test classes). 72,724 club test rows have a null direction and count as
misses. Rank metrics: club 110,870 section/directions and 1,013,170 pairs,
tournament 12,063 and 123,351.

Epochs in the retrain: the club models ran all 20 (best epoch 18, 19 and 16 for
Declarer_Direction, Contract and Pct_NS). Tournament Declarer_Direction stopped
at 17 (best 12), Contract ran 20 (best 18), Pct_NS stopped at 15 (best 10).

### The two defects

**1. Pair ratings were not scaled.** `Elo_R_NS_EventStart` and
`Elo_R_EW_EventStart` hold a few NaN values (club train 150,249 and 176,065 of
61.3M rows; tournament train 12,907 and 13,865 of 17.7M). Polars `mean()` and
`std()` return NaN when any value is NaN, and `compute_scaling_parameters`
(`mlBridge/mlBridgeAiLib.py`) then fell back to mean 0 and std 1, so both
columns went into all six models at about 1500 while every other input was
near 0. The scaler now treats NaN as missing and prints the affected columns.
In the retrained schemas the two columns have mean about 1510 and std about 36
(club), 1506 and 29 (tournament).

**2. The training rows were in date order.** Step 5b has written the train file
in date order with a session's rows together since 2026-10-24, so that the
last shard (validation) is the newest data. The shard trainer reads shards in
file order and does not shuffle, so each epoch ended on the newest year. 5c now
mixes the training rows with a seeded shuffle when it writes the shards and
leaves the validation shard in file order (`--keep-row-order` turns it off).
The 2026-11-14 run was the first full 5c run on date-ordered files.

Each fix was checked on the tournament classifiers before the full retrain:

| Tournament test accuracy | Declarer_Direction | Contract |
|---|---|---|
| 2026-10-24 A/B models | 0.6574 | 0.3843 |
| 2026-11-14, both defects | 0.6393 | 0.3715 |
| Scaler fix only | 0.6489 | not run |
| Scaler fix and shuffle | 0.6568 | 0.3829 |

The two-model test takes about 56 minutes:
`acbl_prediction_train.py --tournament --target Declarer_Direction --target Contract --out-dir F:\bridge\data\acbl\<name>`.
The full retrain reproduced the test accuracy of both models (same seed).

### Time (retrain)

| Model | Load | Shards and epochs | Eval |
|---|---|---|---|
| Club Declarer_Direction | 9 m | 38 m + 3 h 31 m (20 epochs, about 645 s each) | 7 m |
| Club Contract | reuses the shards | 3 h 58 m (target rewrite + 20 epochs) | 7 m |
| Club Pct_NS | 8 m | 1 h 06 m (20 epochs, about 2 m each) | 3 m |
| Tournament Declarer_Direction | 2 m | 27 m (17 epochs, about 55 s each) | 1 m |
| Tournament Contract | reuses the shards | 26 m (20 epochs) | under 1 m |
| Tournament Pct_NS | 2 m | 15 m (15 epochs) | under 1 m |

Club 9 h 46 m, tournament 1 h 12 m. Writing shards in shuffled order costs
about 32 s per 1M-row shard. The club classifiers' 62 shards take about
0.5 TiB.

### Not done

- The NaN pair ratings themselves were still produced upstream when these
  models were trained: 2,055 club and 186 tournament pairs have a NaN latest
  rating in `acbl_{club,tournament}_pair_elo_ratings.parquet`. Cause, found
  later the same day: step 4 took the session-start and session-end pair
  ratings per pair number, and pair numbers repeat in every section of a
  session. So 31% of tournament rows and 4% of club rows carry the rating of
  another pair with the same number (median error 22 points in the tournament
  pair file, 90th percentile 62), and NaN where that pair had an unknown
  player. Both model inputs `Elo_R_NS_EventStart` and `Elo_R_EW_EventStart`
  are affected in every model to date. Fixed in
  `mlBridgeAugmentLib.compute_event_start_end_elo_columns` (per pair of player
  ids); it takes effect at the next step 4 run, and the models need a retrain
  after that to use the corrected inputs.
- A missing rating still enters the models as 0 before scaling, which is about
  41 (club) and 51 (tournament) standard deviations below the mean for these
  two columns. Unchanged from earlier runs and not tested.
- The joint contract/declarer pick (`acbl_prediction_rank_eval.py`) was not
  measured again for these models.

---

## 2026-10-24 (tournament A/B: drop the 3,920 duplicate EV inputs)

Each `EV_<pair>_<dir>_<strain>_<level>_<vul>_<tricks>_<score>` input is
`Probs_<pair>_<dir>_<strain>_<tricks>` × score, so after z-scoring it is the
`Probs` column again (checked on 57,912 rows: max relative gap 4e-8). 5c now
skips them (`DUPLICATE_INPUT_PATTERNS` in `acbl_prediction_train.py`;
`--keep-ev-duplicates` restores them). Pct_NS already pruned them, so only the
two classifiers change. A/B: tournament Declarer_Direction and Contract
retrained on the same 2026-10-19 train/test parquets as the 2026-10-20 models,
written to `F:\bridge\data\acbl\ab_5c_ev_dedup` (served models untouched).
Same code otherwise (no shard reuse or prefetch yet). The machine was busy
with other test jobs, so times are pessimistic.

| Tournament test (1.27M rows) | 2026-10-20 (6,030 inputs) | 2026-10-24 (2,110 inputs) |
|---|---|---|
| Declarer_Direction accuracy | 0.6516 | 0.6574 |
| Declarer_Direction macro F1 | 0.6510 | 0.6568 |
| Declarer_Direction best val_acc | 0.6701 | 0.6742 |
| Contract accuracy | 0.3822 | 0.3843 |
| Contract macro F1 | 0.0735 | 0.0739 |
| Contract best val_acc | 0.3987 | 0.4011 |
| Epoch time, 20 epochs each (DD / Contract) | 1.55 h / 2.05 h | 0.79 h / 0.55 h |
| Shard size | ~24 GB | 8.4 GB |

Both runs: 20 epochs, no early stop. The two runs agree on 87.1% (DD) and
80.6% (Contract) of test predictions. The whole A/B run (load, shards, 20
epochs and eval for both models) took 1.87 h.

Accuracy went up slightly, not down. A likely reason: 14 copies of each
`Probs` column acted like a larger learning rate on those inputs (not
tested separately). Club classifiers are
not retrained yet; at club size the train frame drops from ~1.4 TB to
~0.35 TB decoded, so it should no longer page.

---

## 2026-10-20 (evaluation only, no retrain: contract level bias)

Prompted by a postmortem report (club session 993420: boards 13, 14, and 22
predicted at game, played in a part-score). Measured on the held-out
`debug_predictions_{club,tournament}_contract.parquet` (club models from
2026-10-08, tournament from 2026-10-20). Buckets: game is any contract
below the 6 level that scores game (3NT or higher, 4H/4S or higher, 5C/5D);
slam is the 6 or 7 level.

| Bucket | Club actual | Club predicted | Tournament actual | Tournament predicted |
|---|---|---|---|---|
| Pass | 60,268 | 82,909 | 14 | 0 |
| Part-score | 5,363,773 | 4,376,431 (-18%) | 634,761 | 526,201 (-17%) |
| Game | 4,387,562 | 5,485,267 (+25%) | 594,924 | 721,091 (+21%) |
| Slam | 256,521 | 123,517 (-52%) | 42,571 | 24,978 (-41%) |

| Share of actual bucket (club) | Predicted part-score | Predicted game | Predicted slam |
|---|---|---|---|
| Part-score | 69.0% | 30.0% | 0.0% |
| Game | 14.7% | 84.2% | 1.0% |
| Slam | 1.2% | 69.1% | 29.6% |

The mean level error is near zero (club pred - actual -0.023, tournament
-0.002), so this is not an overall level bias. It is a pull toward game from
both sides: part-scores are predicted up to game and slams down to game.
Likely cause: the contract model picks the single most probable contract.
Game probability is concentrated in a few classes (3NN/3NE/3NW/3NS and the
4-major contracts are the most frequent classes), while part-score
probability is spread over many (1N, 2-level suits, 3-minor), so argmax
favors game even when part-score as a whole is more likely.

**Fix (2026-10-20, inference only):** `joint_contract_and_declarer` in
`mlBridge/ffbridge_prediction_features.py` now picks the pass-out,
part-score, game, or slam bucket with the most total probability first, then
the best contract inside it. Measured on about 300,000 held-out rows each:

| | ACBL club argmax | ACBL club bucket first | FFBridge argmax | FFBridge bucket first |
|---|---|---|---|---|
| Predicted game (actual 43.7% / 51.8%) | 54.4% | 44.4% | 63.8% | 55.9% |
| Predicted part-score (actual 53.2% / 42.7%) | 43.7% | 54.5% | 33.1% | 41.4% |
| Predicted pass-out (actual 0.59% / 0.53%) | 0.70% | 0.10% | 0.00% | 0.00% |
| Right bucket | 74.5% | 77.1% | 74.7% | 76.4% |
| Exact contract | 37.9% | 37.2% | 38.9% | 38.4% |
| Declarer seat (played boards) | 66.4% | 66.7% | 66.8% | 66.8% |

The cost is about 0.6 points of exact-contract accuracy. Choosing the exact
level first instead (sum over strains and seats) removed less of the bias
(ACBL club 52.2% predicted game).

### FFBridge contract model: bigger network (2026-10-21)

The FFBridge contract model was still improving at its last epoch (16).
`ffbridge_prediction_train.py` now trains it with 1024/512/256 layers for up
to 96 epochs (best epoch 93, 2 minutes on CUDA). Same 300,000 test rows,
bucket-first pick, declarer model unchanged:

| | 512/256/128, 16 epochs | 1024/512/256, 96 epochs | Best possible per deal |
|---|---|---|---|
| Exact contract | 38.4% | 40.4% | 48.0% |
| Right bucket | 76.4% | 76.9% | 77.4% |
| Level too high / too low | 19.2% / 26.3% | 19.7% / 24.5% | 19.5% / 20.4% |
| Declarer seat (played boards) | 66.8% | 68.0% | |

"Best possible per deal" predicts each deal's most common contract, looked
up in the test results (181 tables play each FFBridge deal). Tried and not
kept: 2048-wide layers (overfit by epoch 30), dropout 0.10, per-suit HCP and
losing-trick counts per hand (+0.2 points), the 52-card layout (worse), a
bigger declarer model (+0.2 points), and the archived single-dummy EV grid
(within seed noise, and it only covers 2024 deals).

### Prediction range for pair session percentages

`acbl_prediction_rank_eval.py` now writes `ranking.interval`: the board-level
error SD of the served (section-centered) prediction and the widening factor
that makes 1.96 x widening x board_sd / sqrt(boards) cover 95% of held-out
pair sessions (8+ boards). One pair's board errors move together, so the plain
board_sd / sqrt(boards) is too narrow.

| Side | Pairs | board_sd | widening | 95% coverage plain / widened | Pair error SD |
|---|---|---|---|---|---|
| club | 847,653 | 0.3022 | 1.0873 | 92.9% / 95.0% | 0.0687 |
| tournament | 122,611 | 0.2943 | 1.0903 | 92.7% / 95.0% | 0.0730 |

postmortem-acbl's Overall Rankings Predictions uses the club spread
0.3022 x 1.0873 = 0.3286 (Pct_Pred_SD = 0.3286 / sqrt(Boards)). Update that
constant in `default.favorites.json` after a club retrain.

### Follow-up for the next retrain

More epochs for the ACBL club contract model are probably not worth a
retrain. 2026-10-21 test on a 3.8M-row spread sample of the club train file
(production layers and lr, constant learning rate), joint pick with the
production declarer model, bucket-first, same 320,000 test rows:

| Club contract model | Exact | Right bucket | Level too high / too low | Seat |
|---|---|---|---|---|
| Production, 61.7M rows, 20 epochs | 37.4% | 77.2% | 18.7% / 27.8% | 66.9% |
| Sample, 20 epochs (best epoch 17) | 34.3% | 76.2% | 20.7% / 27.5% | 64.9% |
| Sample, up to 60 epochs (best epoch 24) | 34.5% | 76.1% | 21.0% / 26.9% | 65.0% |

Rows matter far more than epochs. The sample overfits by epoch 17-24, so it
cannot show where the full club run would stop; the full tournament run
(17.7M rows, 2026-10-19 log) was still improving at epoch 20, by 0.2 points
of validation accuracy over its last 5 epochs.

---

## 2026-10-19 → 2026-10-20 (tournament retrain without ids and dates)

5b tournament rebuilt (22 min) so the test parquet keeps the String
`event_id` / `session_id` / `section_id` (6,035 sections, no duplicate
section/board/NS-pair rows). 5c tournament retrained all 3 targets (7h 29m)
with `Date`, `game_date`, `section_id`, and `Club` added to the schema
blacklist. Tournament models had only used `Date` and `game_date` of these.
Club is not retrained yet (waiting for full October data); the served club
models still take `section_id`, `Club`, and dates as inputs.

| Metric (tournament test, 1.27M rows) | 2026-10-08 | 2026-10-20 |
|---|---|---|
| Declarer_Direction accuracy | 0.6522 | 0.6516 |
| Contract alone / joint (318k sample) | 0.3826 / 0.3830 | 0.3823 / 0.3824 |
| Declarer alone / joint (318k sample) | 0.6529 / 0.6598 | 0.6511 / 0.6580 |
| Pct_NS board MAE (constant 0.5: 0.2554) | 0.2514 | 0.2516 |
| Pct_NS variance ratio | 0.164 | 0.145 |

Accuracy is unchanged within noise, so the dates were not carrying signal.

### Tournament rank (first measurement; 11,965 section/directions, 122,366 pairs)

| Ranker | Spearman | Pair session-% MAE |
|---|---|---|
| Pct_NS model | 0.375 | 0.0575 |
| Same, section-centered | 0.375 | 0.0573 |
| Same, board-centered | 0.376 | 0.0573 |
| Seat-Elo gap line | 0.338 | 0.0584 |
| Constant 50% | | 0.0636 |

The model beats Elo alone by +0.037 (club: +0.023 on the old club models).

### Caveats / follow-ups

Found while fixing the out-of-range Pct_NS rows (`drop_out_of_range_pct`,
2026-10-20). Both are left as is for now:

- **Pct_NS + Pct_EW != 1 on in-range rows**: 14,021 tournament rows (of 19.0M)
  and 38,857 club rows (of 71.8M) in the model-data shards. Each side is
  within [0,1]; the pattern (e.g. MP 4.24 / 3.52 on a top of 8) looks like
  ACBL adjusted or factored scores, which are real recorded results, so they
  are kept. Open question: whether adjusted scores (average-plus /
  average-minus) belong in the Pct_NS training target at all.
- **Club MP_Top can be understated**: club data has no ACBL top, so
  `add_board_matchpoint_top` in `mlBridge/mlBridgeAugmentLib.py` uses
  tables-in-frame - 1. When some of a board's rows are missing from our data,
  the top is too small and every Pct on that board is inflated, not just the
  rows that end up above 1.0 (which are now dropped). Not measured. Fixing it
  means deriving the club top from ACBL's matchpoints (e.g. the board's max
  MP_NS + MP_EW) instead of the row count, in ACBL code rather than the
  shared library, which FFBridge and postmortem also use.

---

## 2026-10-18 (evaluation only, no retrain: club rank and joint pick)

`acbl_prediction_rank_eval.py` on the current `_v2` test parquets and
SavedModels. Joint pick = argmax of log P(contract) + 0.3 x log P(declarer of
that contract's seat); weight 0.3 picked on a tune half, checked on a report
half (weight 1.0 cost 0.14 points of contract accuracy).

### Club rank (92,573 section/directions, pairs with >= 8 boards)

| Ranker | Spearman | Pair session-% MAE |
|---|---|---|
| Pct_NS model (mean of board predictions) | 0.456 | 0.0556 |
| Same, section-centered | 0.456 | 0.0544 |
| Same, board-centered | 0.456 | 0.0544 |
| Seat-Elo gap line (fit on 2025+) | 0.433 | |

Section centering is rank-neutral within a direction (ACBL matchpoints within
section and direction), so only the MAE moves. Tournament prediction data has
no session or section id, so it is not ranked. 5c now writes
`acbl_club_prediction_rank_metrics.json` after club Pct_NS.

### Joint contract/declarer pick (served by postmortem-acbl)

| Mode | Rows | Contract alone -> joint | Declarer alone -> joint | Models agree |
|---|---|---|---|---|
| club | 305k | 0.3787 -> 0.3787 | 0.6630 -> 0.6644 | 85.4% -> 100% |
| tournament | 318k | 0.3826 -> 0.3830 | 0.6529 -> 0.6598 | 83.6% -> 100% |

---

## 2026-07-10 → 2026-07-11 (full retrain, both modes, all 3 targets)

- Hardware: RTX 5080, 192 GB RAM, NVMe E:
- Input: `_v2` prediction parquets (test cutoff 2026-01-01)
  - club: 55,239,033 train / 4,331,680 test rows x 6,042 cols
    (train file salvaged 2026-07-08: one reboot-corrupted row group dropped,
    122,880 rows = 0.22% of May–Jun 2023)
  - tournament: 15,522,539 train / 419,448 test rows x 6,033 cols
- Wall clock: 30.4 h total (club 23.5 h, tournament 6.7 h); 20 epochs,
  early-stop patience 5. Per-step breakdown in `acbl_all.bat` 5c TIME tag.

### Club

| Target | Test metric | Baseline | Notes |
|---|---|---|---|
| Declarer_Direction | accuracy 0.6536 (macro F1 0.657) | majority 0.2615 | lift +0.39; best val epoch 18/20 |
| Contract | accuracy 0.4235 (macro F1 0.200) | majority 0.1513 | 36 effective classes; low macro F1 = rare-class imbalance, not weak model |
| Pct_NS | MAE 0.2593, variance ratio 0.168 | mean-prediction MAE ~0.25 | at hp-search ceiling (0.263 / 0.165); pruned to 1,347 features |

### Tournament

| Target | Test metric | Baseline | Notes |
|---|---|---|---|
| Declarer_Direction | accuracy 0.6422 (macro F1 0.642) | majority 0.2614 | lift +0.38 |
| Contract | accuracy 0.4364 (macro F1 0.195) | majority 0.1596 | schema has 413 classes, 36 in test |
| Pct_NS | MAE 0.2543, variance ratio 0.134 | mean-prediction MAE ~0.25 | early stop at epoch 15 (best epoch 10) |

### Assessment

- Both classifiers healthy: smooth val-loss curves, no overfit
  (club DD train/val acc 0.657/0.660), club and tournament agree within
  ~1 pt, predicted label distributions match real bridge frequencies
  (3N/4M dominate Contract; N/E/S/W balanced for DD).
- Feature importances sensible: Dealer + per-seat Elo dominate the
  classifiers; MasterPoints + Elo dominate Pct_NS.
- Pct_NS at its documented empirical ceiling on both modes.

### Caveats / follow-ups

- **Pct_NS target outliers**: club max 1.38, tournament max 9.99 — a
  matchpoint percentage should be <= 1.0. Upstream data-quality bug
  (9.99 looks like a sentinel). Clean before next retrain. FIXED 2026-10-20:
  `drop_out_of_range_pct` drops rows with Pct_NS or Pct_EW outside [0,1] in
  tournament cleaning (4,756 of 32.7M rows) and in club step 2 after
  augmentation; takes effect on the next run from stage 2 (tournament) or
  step 2 (club).
- **`session_id` / `event_id` in top-10 classifier importances**: raw IDs
  acting as time/venue proxies. FIXED 2026-07-12: added
  `^(event_id|session_id|group_id|session_number)$` to the default
  `blacklist_patterns` in `mlBridge/mlBridgeAiLib.py`; takes effect
  automatically on the next 5c training run (no 5a/5b rerun needed).
- Tournament Contract schema carries 413 classes but only 36 appear in
  test; collapsing ultra-rare doubled/redoubled variants would likely
  nudge accuracy up.
