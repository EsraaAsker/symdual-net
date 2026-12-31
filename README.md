# SymDual-Net

Code, participant partitions and result tables for a study of mirror-invariant assessment of knee rehabilitation exercises from wearable sensors on both legs. The network encodes both legs with one shared encoder after reflecting one of them across the sagittal plane, and averages over the exchange of the legs, so its output does not depend on which leg is the injured one.

The three datasets are public and are not copied here. Please get them from their authors and follow their terms: [KneE-PAD](https://doi.org/10.5281/zenodo.12112951), [PHYTMO](https://doi.org/10.5281/zenodo.6319979) and [GAITEX](https://doi.org/10.5281/zenodo.15729056).

The method is a research prototype. It is not a medical device.

## Reproducing the study


Python 3.13 with torch 2.16.0 (CPU), scikit-learn 1.10.0, scipy 1.18.1, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2. Run every script from the folder that contains `scripts/` and `data/`; all paths are relative to it. The checksums in `FROZEN2.json` and `FROZEN3.json` belong to the script versions before the paths were made relative.

| Step | Command | Output |
|---|---|---|
| 1. KneE-PAD input (256 samples per trial) | `trialcache.py`; `prep_nn.py` for the original network | `data/trial256.npy`, `data/o_*.npy` |
| 2. Download PHYTMO and GAITEX members | `ext_get.py`, `ext_get2.py` | `ext/` |
| 3. Build PHYTMO and GAITEX inputs | `ext_build.py ph`, `ext_build.py gx` | `data/ph.npz`, `data/gx.npz` |
| 4. Train any network | `tall.py DATASET SPLIT CONFIG SEED [--epochs 20 for ph]` | `runs2/*.npz`, `runs2/*.pt` |
| 5. Original network (MS-CNN-Transformer) | `base_train.py SPLIT SEED` | `runs/*__base__*` |
| 6. Score the test sets (needs `FROZEN2.json`) | `eval5.py` | `out5/*.csv` |
| 7. Settings of published GAITEX studies | `pubset.py` | console |
| 8. Occlusion and leg exchange | `explain5.py DATASET SPLIT` | `out5/ex/*.csv` |
| 9. Standardisation per person, 16-dimensional version | `tall4.py`, then `ana4.py norm`, `ana4.py xt` | `out4/*.csv` |
| 10. Identity analysis | `probe4.py` | `out4/probe_*.csv` |
| 11. Occlusion of the type-of-error output | `xai_type.py kp`, `xai_type.py gx` | `out4/xai_type.csv` |
| 12. Post hoc values: trees against networks, two groups of patients, weight-transfer intervals, calibration by exercise | `posthoc7.py` | console |
| 13. Figures of the article | `article_figures/schem.py`, `article_figures/figs.py`, `article_figures/type.py` | `figures/` |

`CONFIG`: `sym+noctx+dual` is SymDual-Net. Ablations add `+noinv+noflip`, `+noshared`, `+noodd`, `+notilt`, `+noemg`, `+noimu`. Published families: `fcn`, `unitcnn`, `cnnbilstm`, `gru`, `tf`; `+mirror` trains them on both leg orders. `q12all.json` lists the runs added for seeds 2 and 3; the runs of seed 1 use the same configurations.
`SPLIT`: KneE-PAD `subject_independent_fold0-4` (new people), `sd42-45` (known people); others `g0-4` (new people), `l0-18` (GAITEX, leave one person out), `r0-4` (GAITEX, folds share people).
The PHYTMO fold assignment and the seeds are fixed inside `tall.py`.

`eval5.py` and `audit5.py` compute every table twice with independent code; `seedrange5.py` compares all seeds.

`results_v6/predictions.csv.gz` holds the error score of every network of the main comparisons for every tested repetition (columns: dataset, model, seed, repetition, participant, exercise, execution, score; 0.5 is the threshold). The tables and intervals of the main comparisons can be calculated from it without training. Trained weights are not part of this repository because of their size.

## Added experiments

The plan was written before the runs (`scripts/v5/PROTOCOL.md`); every departure from it is listed in `scripts/v5/DEVIATIONS.md`. Result tables are in `results_v5/`. Run the scripts from the main folder. Lists of training runs have the form `DATASET SPLIT CONFIG SEED`, one per line, for example `xargs -P4 -L1 python scripts/v5/tall5.py < results_v5/runs_patient_out.txt`.

| Question | Scripts in `scripts/v5/` | Output in `results_v5/` |
|---|---|---|
| Trees on all three datasets | `trees5.py`, `treerows.py`, `treefold.py`, `e1.py` | `e1_trees.csv`, `tree_folds.csv`, `tree_rows.csv` |
| Networks with equal inputs, both leg orders and tuning | `tall5.py ... --dev`, `select5.py`, `tall5.py`, `e2.py`, `rgroup.py` | `e2_*.csv`, `review_groups_strengthened.csv` |
| Decisions that differ between two training seeds | `seedref.py` | `seed_disagreement.csv` |
| Separate encoders with the invariance kept | `tall5.py`, `e3.py` | `e3_separate_invariant.csv` |
| GAITEX without the forefoot unit | `gxexc.py`, `tall5.py`, `e4.py` | `e4_no_forefoot.csv` |
| Sensor placement and missing units | `e5.py`, `e5s.py`, `fig5new.py` | `e5_*.csv` |
| Published support vector machine for PHYTMO | `svm5.py` | `svm_phytmo.csv` |
| One patient left out at a time | `tall5.py kp p1` to `p31`, `e7.py` | `e7_*.csv` |
| Passing on uncertain repetitions | `e8.py`, `rtrees_wt.py` | `e8_referral.csv`, `review_trees_weight_transfer.csv` |
| Training across datasets (replaced, see below) | `../common_build.py`, `tall6.py`, `ana6.py cm` | `transfer.csv`, `merge_boot.csv` |

`check5.py` and `check6.py` compute the main values again with separate code, and `inv5.py` tests the invariance of the trained networks.

### Last analyses

Scripts in `scripts/v6/`, results in `results_v6/`, notes in `scripts/v6/NOTES.md`.

| Question | Scripts | Output |
|---|---|---|
| Training across datasets, reported values | `../common_build.py`, `tall8.py`, `ana8.py cm` | `transfer.csv`, `merge_boot.csv` |
| First path alone against the strengthened networks | `e9.py` | `e9_temporal_path.csv` |
| Strengthened networks under placement error | `e10.py SPLIT`, `e10s.py` | `e10_placement.csv` |

### Common sensor frame

KneE-PAD stores the right leg first; PHYTMO and GAITEX store the left leg first. GAITEX supplies gravity, the other two an accelerometer signal, which has the opposite sign at rest. Within one dataset neither makes a difference. For training across datasets, `common_build.py` places the left leg first and changes the sign (`data/cm3.npz`). Two earlier runs, without the first or without the second correction, are kept for the record in `out4/` and `results_v5/` and are not reported.

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence covers the code only, not the datasets.
