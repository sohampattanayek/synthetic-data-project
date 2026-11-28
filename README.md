# Monitoring Synthetic Data Fidelity During CTGAN Training

**Research question:** can fidelity metrics computed *during* training detect when a tabular GAN (CTGAN) starts producing worse data, earlier and more reliably than loss curves or a fixed epoch budget?

CTGAN training is unstable. Sample quality does not improve monotonically with epochs, and failures such as mode collapse are usually found only after training finishes. This project trains CTGAN with a per-epoch hook that samples from the generator, scores the samples against held-out real data, keeps the best checkpoint, and optionally stops early when a change detector fires.

> Status: student research project, not yet a finished paper. Done so far: a 5-seed pilot (below), a planted-failure study with 10 seeds on Adult (learning-rate spikes of four sizes), detectors that only use past checks, stopping and roll-back rules, a second model (TVAE) and two more datasets (credit-card default, Covertype; 5 seeds each). The failure is planted; no failure that starts by itself mid-run has been found. The sections below describe the pilot; the later tables are in `results/` and can be rebuilt with `bash reproduce.sh`. See [Roadmap](#roadmap).

## What it does

```
train k epochs ─► sample synthetic rows ─► score vs. held-out real data ─► update detector
      ▲                                                                       │
      └──────────── continue (save checkpoint if best so far) ◄── no ─── alarm? ── yes ─► stop, restore best checkpoint
```

**Metrics** (all effect sizes; 0 = indistinguishable from real, higher = worse; see `validator.py`):

| Metric | Captures |
|---|---|
| KS statistic per numeric column | marginal distribution shape |
| Jensen–Shannon divergence (shared bins, base 2) | marginal distribution shape |
| Total variation distance per categorical column | category frequencies |
| Excess point mass | samples piling up on a single value (a common tabular-GAN failure) |
| Correlation-matrix distance | pairwise numeric relationships |
| Classifier two-sample test (C2ST) | joint structure: can a classifier tell real rows from synthetic? |

p-values are deliberately **not** used for decisions: with large samples a KS test rejects negligible differences, with small samples it accepts large ones, and repeatedly retraining until a test passes inflates false passes.

Every run also reports a **noise floor**: the same metrics computed between two samples of *real* data. A synthetic score near the floor is about as good as the metrics can detect.

**Detectors** (`monitor.py`): `none` (just keep the best checkpoint), `patience` (stop after no improvement for N checks), and `cusum` (one-sided CUSUM on degradation relative to the best score so far).

**Downstream utility:** a classifier is trained on synthetic data and tested on real held-out data (train-synthetic-test-real), compared with training on real data.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_experiment.py --epochs 100                 # baseline: log metrics, keep best checkpoint
python run_experiment.py --epochs 100 --detector cusum
python run_experiment.py --epochs 100 --lr 2e-3 --name high_lr   # try to induce degradation
```

The UCI Adult dataset downloads automatically on first run. Each run writes `metrics.csv`, `summary.json` and `fidelity_over_training.png` to `results/<name>/`.

## Pilot results

CTGAN on UCI Adult (10,000 rows, split 60/20/20 train/validation/test), default settings, 5 seeds, 150 epochs. Every 3 epochs, 2,000 synthetic rows are scored against the validation split, and downstream utility is measured as TSTR accuracy (train a classifier on the synthetic rows, test it on real validation rows).

```bash
for s in 0 1 2 3 4; do python run_experiment.py --epochs 150 --check-every 3 --seed $s --name pilot_s$s; done
python analyze_pilot.py results/pilot_s{0,1,2,3,4} --out results/pilot_summary
```

![Pilot over training](results/pilot_summary/pilot_over_training.png)

Spearman correlation with per-check TSTR (mean ± sd over 5 seeds). Metrics are "lower is better", so a useful one correlates negatively.

| Quantity | Levels | Check-to-check changes |
|---|---|---|
| Epoch number (time trend alone) | 0.75 ± 0.07 | — |
| Generator loss | 0.12 ± 0.10 | 0.04 ± 0.25 |
| Mean KS statistic | −0.55 ± 0.12 | −0.08 ± 0.15 |
| Mean JSD | −0.63 ± 0.08 | 0.01 ± 0.14 |
| Correlation distance | −0.54 ± 0.12 | −0.00 ± 0.07 |
| C2ST | −0.47 ± 0.13 | −0.18 ± 0.21 |
| Aggregate fidelity score | −0.23 ± 0.13 | 0.04 ± 0.10 |

What the pilot shows:

- **Losses don't track utility.** Generator loss falls steeply for ~70 epochs while TSTR stays flat near 0.73; TSTR then rises to ~0.81 while the loss climbs back up.
- **Several fidelity metrics track utility over a whole run, but no better than the epoch number does.** Most of the agreement is a shared time trend.
- **No metric tracks check-to-check changes in utility.** Part of this is probably noise in per-check TSTR (2,000 synthetic rows).
- **The naive aggregate score is the weakest signal.** Averaging in metrics that don't track utility (categorical TVD, excess point mass) dilutes the ones that do. C2ST is saturated near 1 throughout.
- **Restoring the best-scoring checkpoint was worse than keeping the final epoch** (test TSTR 0.795 vs 0.812 on average; worse in 4 of 5 seeds). Training on real data gives 0.856. At default settings quality was still improving at epoch 150, so there was no degradation to detect.

Takeaway: the default setting is the easy case. Comparing stopping rules only makes sense where quality actually degrades, so induced-failure and fragile regimes come next.

## Change-point analysis

`changepoints.py` treats each logged metric as a time series (one point every 3 epochs) and asks where it changes.

- **Natural breaks (pilot runs):** CUSUM for a change in mean, plus binary segmentation. TSTR shifts up (0.73 to 0.79) around epoch 86 on average; mean KS shifts down around epoch 79, at or before the TSTR break in 4 of 5 seeds. The generator loss turns from falling to rising around epoch 62, but that slope change is not significant.
- **Planted break:** the same 5 seeds rerun with both learning rates multiplied by 100 after epoch 90 (`--spike-epoch 90 --spike-factor 100`). An online one-sided CUSUM on the aggregate fidelity score or mean KS raises an alarm at the next check (epoch 93) in 5/5 seeds, with no false alarms before the spike or in the unspiked runs. The same detector on generator loss also fires in all 5 unspiked runs, because the loss rises naturally late in training. TSTR detects the spike in only 2 of 5.

```bash
for s in 0 1 2 3 4; do python run_experiment.py --epochs 150 --check-every 3 --seed $s --spike-epoch 90 --name spike90_s$s; done
python changepoints.py --pilot results/pilot_s{0,1,2,3,4} --spiked results/spike90_s{0,1,2,3,4} --out results/changepoints
```

![Change points](results/changepoints/changepoints.png)

## Files

| File | Purpose |
|---|---|
| `validator.py` | fidelity metrics and the aggregate score |
| `monitor.py` | per-epoch training hook, checkpointing, change detectors |
| `data.py` | dataset download and loading (Adult, credit-card default, Covertype; `--dataset`) |
| `run_experiment.py` | runs one experiment and writes results |
| `plot_results.py` | redraws a run's figure from its saved metrics |
| `analyze_pilot.py` | aggregates several runs: correlations with utility, checkpoint selection, summary figure |
| `changepoints.py` | offline CUSUM / binary segmentation on metric series; online CUSUM on planted-break runs |
| `run_queue.sh` | restartable batch of training runs: matched controls plus learning-rate spikes ×3, ×10, ×30, ×100 at epoch 90 |
| `severity.py` | detection rate, delay and damage against spike size; noise in per-check TSTR |
| `dependence.py` | serial dependence between checks (long-run variance) and BIC comparison of constant, trend, mean-shift and broken-trend models |
| `stopping_rules.py` | simulates stopping and checkpoint-selection rules on the logged runs |
| `mmd_analysis.py` | MMD with a product kernel and the per-column view of the spiked runs |
| `trend_changes.py` | change-in-trend analysis with `ruptures`, refit at every check |
| `causal_detection.py` | CUSUM detectors that only use past checks (fixed, expanding and rolling reference) |
| `loss_shape.py` | whether each series over a normal run is better described by a smooth curve or a change point |
| `rollback_analysis.py` | roll back to a checkpoint and continue: does training recover? |
| `realistic_failure.py` | settings that are bad from the first epoch (learning rate too high, batch too small) |
| `tvae_analysis.py` | the spike study on a second generator (TVAE); also used for the other datasets via `--runs` |
| `reproduce.sh` | rebuilds every analysis table from the logged runs (about a minute; no retraining). `bash reproduce.sh /tmp/check --compare` checks them against `results/` |
| `paper/` | draft paper (LaTeX, IEEE conference format); `python paper/make_figures.py results paper/figures` rebuilds its main figure from the logged runs |
| `mantis_export.py` | writes real and synthetic rows at several epochs to CSV for a Mantis map |
| `map_separation.py` | measures how well groups of rows separate on an exported Mantis map (10-nearest-neighbour on the 2-D positions) |
| `dataset_baselines.py` | largest-class rate and train-on-real accuracy per dataset and seed (needs the raw files in `data/`) |
| `paper/make_datasets_figure.py` | figure and LaTeX tables for credit default and Covertype, from `results/` |

## Roadmap

- [x] Pilot: 5 seeds on Adult with per-check downstream utility
- [x] Estimate how much of per-check TSTR variation is sampling noise (`results/severity/`)
- [x] Planted break (learning-rate spike at a known epoch) with online CUSUM; spike sizes x3 to x100, 10 seeds
- [x] Settings that are bad from the start (high learning rate, small batch): the monitor does not see these (`results/realistic/`)
- [ ] A failure that starts by itself partway through a run (none found yet)
- [x] Compare detectors on detection delay and false alarms, using only past checks (`results/causal/`)
- [x] Stopping rules and roll-back-and-continue (`results/stopping10/`, `results/rollback_analysis/`)
- [x] Second model: TVAE (`results/tvae_analysis/`, `results/tvae_stopping/`)
- [x] More datasets: credit-card default and Covertype, 5 seeds each (`results/datasets_analysis/`)
- [ ] Study how to weight metrics in the aggregate score

## Limitations

- The aggregate score is an unweighted mean of metrics; the right combination is an open question.
- CUSUM drift and threshold values are hand-picked, not calibrated.
- The per-epoch hook relies on CTGAN's internal training loop, so the `ctgan` version is pinned.
- The only mid-run failure tested is a planted learning-rate spike. A run that is set up badly from the first epoch is not detected.
- Most results are on Adult with CTGAN (10 seeds). TVAE and the two other datasets have 5 seeds each and fewer analyses.
- On credit-card default and Covertype, a classifier trained on the synthetic data is no better than always predicting the largest class, even in normal runs, so the utility numbers there say little; the fidelity-based alarms are the usable part.
- One detector (aggregate score, expanding reference) gave a false alarm on 1 of 5 normal runs on each new dataset; the generator loss alarmed on 5 of 5 normal credit runs.

## References

- Xu et al., *Modeling Tabular Data using Conditional GAN*, NeurIPS 2019.
- Patki et al., *The Synthetic Data Vault*, IEEE DSAA 2016.
- Lopez-Paz & Oquab, *Revisiting Classifier Two-Sample Tests*, ICLR 2017.
- Page, *Continuous Inspection Schemes*, Biometrika 1954.
- Becker & Kohavi, *Adult* dataset, UCI Machine Learning Repository, 1996.

## Acknowledgments

The README and documentation of this code was created with the assistance of Claude

## License

GPL-3.0. See `LICENSE`.
