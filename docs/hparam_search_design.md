# Hyperparameter search design

Status: **design agreed** (2026-12-18); **step 1 (config changes) implemented** (2026-12-19),
steps 2–7 not started. Nothing is retrained until this search, the study redesign and the
augmentation rewrite are settled (see `.claude/plan.md`).

Where the code differs from the text below, these deviations win (decided while implementing
step 1):
- `optim.lr` **keeps its default** (1e-4). A (backbone, method) pair without a `TUNED_LR` entry
  falls back to it instead of failing to load, so existing configs keep loading while the table is
  empty.
- `trainer.max_steps` has a **provisional default of 140 000** (about 50 epochs of folds 0–3
  (11 210 images) at effective batch 4, the old schedule) until the reference run measures `N`.
- No `val_check_interval` field: `trainer.num_val_checks` (default 10) sets how many validations
  a run has, evenly spaced every `trainer.val_every_n_steps = max_steps // num_val_checks`
  optimizer steps. `max_steps` must be a multiple of `num_val_checks`. `train.py` passes
  `val_check_interval = val_every_n_steps × accumulation` micro-batches and
  `check_val_every_n_epoch=None`.
- The effective batch is `data.effective_batch_size` (default 4) with
  `data.accumulate_grad_batches` derived from it and `data.batch_size`. `data.batch_size` has no
  dataclass default: the loader fills `MICRO_BATCH[backbone]`.
- **The last training step is always validated** (`callbacks.ValidateAtMaxSteps`). Lightning
  counts the validation interval in micro-batches and takes an optimizer step on the partial
  accumulation at each epoch end, so with accumulation the scheduled validations fall slightly
  behind the step grid and may miss `max_steps`. That drift is accepted; only the final
  validation is forced (`tests/test_step_schedule.py`).
- `results.yaml` `selection` also records `step` (optimizer step of the tested weights).
- Golden files are unchanged: the defaults that the golden test sees (LR, model) did not change.

## Approach

Three established methods, each covering one requirement:

| Requirement | Method | Source |
|---|---|---|
| Hierarchical: most important values first; most stay at defaults | Staged tuning; hyperparameters split into fixed / nuisance / scientific | Godbole et al., *Deep Learning Tuning Playbook* (2023) |
| Fast | Successive halving, with schedule length as the low-fidelity budget | Jamieson & Talwalkar (2016); Li et al., ASHA (2020) |
| Restricted: adopt a non-default value only if it matters | Significance gate against seed noise (2σ) | Probst, Boulesteix & Bischl, *Tunability* (JMLR 2019) |

The backbone and adaptation method are the **scientific** variables. The LR is the only
**nuisance** variable searched with training. Everything else is fixed, or set once per dataset
and architecture with no training (box statistics, or inference-time settings tuned on a trained
model).

Tuned values are never specific to a data split: the planned splits (1%, 10%, 1 fold, full) all
use the same values. Tuning runs on the full training set (folds 0–3), validates on fold 4 and
scores on `val/bbox_map_50`. The test set is never used for any choice.

## Global rules (all runs, search and study)

- **Fixed step budget.** Every run trains for `N` optimizer steps (warmup + cosine to `N`),
  whatever the split, so the schedule and LR keep their meaning across splits; small splits just
  repeat images more often. `N` replaces `max_epochs`.
- **Fixed effective batch size of 4** on every GPU. The micro-batch is set **per backbone** (the
  same on every GPU), and gradient accumulation fills up to 4:

  | Backbone | Micro-batch | Accumulation |
  |---|---|---|
  | resnet50 | 2 | 2 |
  | convnext_small | 2 | 2 |
  | swin_v2_b | 1 | 4 |

  Measured on an RTX 2080 Ti (11 GB; ~10.7 GiB usable), 1024 px, fp16, worst-case tile (193
  crowns), peak reserved memory per training step: resnet50 at batch 2: 7.1 (full), 8.2 (lora),
  4.8 GiB (frozen); convnext_small at batch 2: 8.9, 9.1, 3.8 GiB; swin_v2_b at batch 2: full and
  lora run out of memory, frozen 4.6 GiB; swin_v2_b at batch 1: 8.3 (full), 7.5 GiB (lora).
  BatchNorm in the body is frozen for every pretrained run, so accumulation is close to a true
  batch of 4.
- **Early stopping and best-checkpoint selection stay** (patience in validation checks, as now).
  Validation runs every `steps / 10` optimizer steps of the run, so patience means the same in a
  short search run and a full run. A search trial's score is `selection.best_val_score`.
- **Fixed, never searched:** precision (fp16), `img_size` (1024, set by the dataset), AdamW betas,
  `warmup_frac` (0.1), `weight_decay` (0.05), `layer_decay` (0.75), `llrd_num_layers` (follows the
  backbone's depth), LoRA `rank` 16 / `alpha` 32 / `dropout` 0.05 / `target_modules`
  (`LORA_TARGETS`), FPN `out_channels`, and every training-time RPN/ROI value not listed below
  (IoU thresholds, sampling sizes, pre/post-NMS top-n for training): torchvision defaults.

## Levels

| Level | Values | How they're set | Training cost |
|---|---|---|---|
| **Dataset + arch** (once per dataset and architecture) | `rpn.anchor_sizes`, `rpn.aspect_ratios` | Percentiles of crown-box sizes and aspect ratios in training folds 0–3. Replace the defaults only if they clearly cover more boxes (anchor IoU ≥ 0.7 with some anchor) | none |
| | `roi_heads.detections_per_img` | At least the max crowns per tile in train/val (193 → the current 200 already fits) | none |
| | `roi_heads.nms_thresh`, `model.roi_heads.mask_threshold` | Grid over saved/re-run fold-4 predictions of the reference model (below). `nms_thresh` by val bbox mAP50, `mask_threshold` by val segm mAP50. `score_thresh` stays low (0.05) because a low threshold maximises mAP | inference only |
| | `N` (`trainer.max_steps`) | Learning curve of the reference run (below) | the reference run |
| **Backbone × strategy** | `optim.lr` | Successive-halving search per (backbone, method), 9 searches (below) | ~9.3 run-equivalents |

The planned split into a backbone level (LR, weight decay) and a strategy level (layer decay, LoRA
rank) was dropped:
- The best LR depends on both backbone and method (LoRA usually wants several times the LR of
  full fine-tuning), so the LR is tuned per pair.
- Weight decay, layer decay and LoRA rank stay at literature defaults; testing them is not worth
  the runs.

## Steps

1. **Code changes** (next section).
2. **Anchor statistics** → dataset+arch defaults in `io/config.py`.
3. **Reference run:** convnext_small + full, default values, full training set, generous
   `max_steps` cap, validation every ~2k steps.
   - `N` = the first step where val bbox mAP50 is within 0.5 pt of the run's best.
   - Fold-4 predictions of its `model.pt` give the inference thresholds.
4. **LR search, convnext_small + full** (as below). This checks the pipeline on one pair before
   launching the rest.
5. **Seed noise σ:** the round-2 winner of step 4 (N/3 steps, seed `s1`) plus the same config with
   seeds `s2` and `s3`. σ = the standard deviation of the three `best_val_score`s.
6. **The other 8 LR searches**, in parallel as SLURM arrays.
7. **Transfer check:** round 1 of the convnext_small + lora grid on the 1% split. Report whether
   the full-set winner is within 2σ of the 1% winner. Needs the 1% split, which comes with the
   study redesign.

### LR search (successive halving)

Each round is a **fresh run with its own full warmup + cosine schedule** of the round's length,
never a resumed one: a cut-short cosine run hasn't decayed its LR yet, which biases the ranking
towards high LRs.

| Method | Grid (1-2-5 series) | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| full | 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4 | 6 runs at N/9 | top 2 at N/3 | winner at N |
| lora | 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3 | 6 runs at N/9 | top 2 at N/3 | winner at N |
| frozen | 1e-4, 2e-4, 5e-4, 1e-3 | 4 runs at N/9 | — | winner at N |

- If a round-1 winner lies on a grid edge, add two points past that edge at the same fidelity
  before moving on.
- The grids are a starting proposal, centred on typical values per method; adjust them after the
  convnext + full search if needed.
- **Round 3 is the study run:** the winner at `N` on the full set with seed `s1` is the same
  config as that pair's full-set study run, so it goes into the study's group, not the search
  group, and is not repeated.

### Cost (in full-length-run equivalents)

| Item | Cost |
|---|---|
| full and lora searches (6 pairs × (6/9 + 2/3)) | 8.0 |
| frozen searches (3 × 4/9) | 1.3 |
| Round 3 (9 runs at N) | 0, these are study runs |
| Seed noise (2 extra seeds at N/3) | 0.7 |
| Transfer check (6 at N/9) | 0.7 |
| **Total** | **~10.7**, plus the reference run |

## Code changes (smallest set)

- **`TrainerCfg`:**
  - `max_steps` replaces `max_epochs`.
  - `val_check_interval` is a step count, so `check_val_every_n_epoch=None`.
  - Add `accumulate_grad_batches`, or derive it from a fixed effective batch of 4 ÷
    `data.batch_size`; the loader checks that 4 is divisible by the micro-batch.
  - Gotcha: Lightning's `max_steps` counts optimizer steps, but `val_check_interval` counts
    micro-batches, so convert it with the accumulation factor.
- **`io/config.py` tables,** filled in by `_fill_dependent_defaults` when a config doesn't set the
  value (same pattern as `LORA_TARGETS`):
  - `MICRO_BATCH[backbone]` → `data.batch_size`;
  - `TUNED_LR[(backbone, method)]` → `optim.lr`. `optim.lr` loses its dataclass default; a missing
    table entry is a load error until that pair is tuned.
  - The resolved values are saved in each run's `config.yaml`. Dataset+arch values (anchors,
    thresholds, `N`) become the plain dataclass defaults.
- **Two offline scripts** under `scripts/hparams/`:
  - `anchor_stats.py`: box statistics → anchors;
  - `tune_inference.py`: `io.load_model` + fold 4, a grid over `nms_thresh` / `mask_threshold`.
- **Search rounds are plain sweep files** (`configs/hparams/lr_<backbone>_<method>_r<k>.yaml`):
  a `grid:` over `optim.lr` (and `experiment.seed_tag` for the noise runs), fixed
  `trainer.max_steps`, and group `hpo_r<k>`. They run with `sbatch --array` →
  `train.py --index $SLURM_ARRAY_TASK_ID`, and `collect.py --group hpo_r<k>` ranks them (it
  already has an `lr` column). Promoting runs to the next round is done by hand. Add a
  `promote` helper only if that becomes tedious.
- **Run names:** they don't contain the LR or `max_steps`, so grid points of one round become
  `<name>`, `<name>_v2`, ... Tell them apart by the `lr` / `sweep_index` columns of `collect.py`.
- **Golden tests:** new anchor defaults change the first training losses, so re-record
  `tests/golden/` with `GOLDEN_RECORD=1` as an intended change.

## Future datasets and architectures

- A new dataset or architecture reruns only the zero/low-training dataset+arch level (anchors,
  thresholds, `N`). Its values then move from plain dataclass defaults to a table keyed by dataset,
  added when the second dataset arrives, not before.
- `TUNED_LR` stays keyed by (backbone, method). If a second architecture changes the best LRs, the
  key gains `arch`.
- A new backbone adds a `MICRO_BATCH` entry (measured on the 12 GB card) and runs 3 LR searches.

## Risks and open points

- **N comes from full fine-tuning.** LoRA and frozen may converge more slowly. Check their round-3
  validation curves; if they are still rising at `N`, raise `N`.
- **N from a long cosine run is conservative.** At an intermediate step of the long run the LR
  hasn't decayed, so a run that ends at that step would score higher. The plateau found is
  therefore later than needed: it costs compute, not quality.
- **Short-schedule ranking can be noisy.** Round 3 of every search is a full run, which shows
  whether the cheap ranking held; the 2σ noise estimate shows how far apart round-1 scores must be
  to mean anything.
- **GPUs differ.** Seeded results differ between GPU models. Run all rounds of one search on the
  same GPU type where possible, and record it (it is in `metadata.yaml`).
- **Validation memory** wasn't measured; it is lower than in training (no gradients).
- **The 1% split doesn't exist yet** (splits are fold lists today). The transfer check waits for
  it.
