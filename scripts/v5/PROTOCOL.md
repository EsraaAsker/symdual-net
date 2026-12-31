# Additional experiments : rationale and protocol

Written on 30 December 2026, before any of these runs was scored on test participants. The network, the partitions, the seeds (1, 2, 3), the schedule and the main metric (pooled balanced accuracy, BA, for correct versus incorrect) are those of the first analysis. No result below can change the design of SymDual-Net. Every arm that is run is reported, whatever its result. All of these analyses are secondary, because the test participants had been scored before.

## Experiments to run, in order of priority

### E1. Randomised trees on all three datasets, with repeated fits
- Weakness: the trees are the strongest alternative in patients (81.7% against 83.0% accuracy), but were fitted once and on KneE-PAD only. A reader cannot see whether a simple method is as good everywhere.
- Value: decides whether the network is needed at all, which is the first question for a clinical tool.
- Data and code: available. Same statistics, same settings, both leg orders in training and averaged in prediction, random states 1, 2, 3; for GAITEX the statistics of the unpaired units are added (reflected for the exchanged order). No setting is tuned on the new datasets.
- Strengthens: BA of SymDual-Net above the trees with an interval above zero. Weakens: trees equal or better in volunteers, or an interval that includes zero in patients. In that case the text says that the network has no established advantage over trees there.
- Statistics: participant bootstrap (10,000 resamples), Wilcoxon signed-rank test on participant accuracies, and the number of patients needed to detect the observed difference with 80% power.

### E2. Strengthened comparison networks (equal information, equal symmetry, own tuning)
- Weakness: the five networks did not receive the duration, were not tuned, and were not invariant. Each is a rival explanation of the advantage in patients.
- Value: tests whether the advantage belongs to the architecture or to unequal treatment.
- Data and code: available. Each network receives the log duration at its heads, is trained on both leg orders, and its outputs are averaged over both leg orders at prediction (exactly invariant). Peak learning rate 0.0005, 0.002 or 0.005, with and without augmentation: six settings per network, one seed, chosen by the mean BA of the inner-validation patients of the five folds. These are the same patients that served to design SymDual-Net. Test patients are not scored in this step. The chosen setting is then trained with seeds 1, 2, 3 and scored once. SymDual-Net is not tuned again.
- Strengthens: SymDual-Net remains better than all five (Holm-adjusted). Weakens: any strengthened network reaches it; the claim is then reduced to that extent.

### E3. Separate encoders with the invariance kept
- Weakness: the present ablation removes weight sharing and invariance together.
- Value: isolates weight sharing, the element with the largest measured effect.
- Data and code: available. Left and right encoders have their own weights in both paths; both orders of the legs are encoded and averaged. All three datasets.
- Strengthens: BA falls although the invariance is kept. Weakens: no fall; the earlier effect then came from the loss of invariance or from both together, and the text must say so.

### E4. GAITEX without the one-sided forefoot unit
- Weakness: the exchange on GAITEX moves a unit that exists on the right foot only, so the test describes a recording that nobody has made.
- Value: with this unit removed, the sensor set is symmetrical (pelvis and sternum lie on the midline) and the exchange corresponds to a recording that could be made. The test then concerns the legs only.
- Data and code: available. SymDual-Net and the five networks trained without the unit, three seeds.
- Strengthens: the comparison networks still fall after the exchange. Weakens: the fall disappears; the earlier effect was then due to the unit.

### E5. Imperfect sensor placement and missing units
- Weakness: the guarantee is exact only if both legs carry their units as mirror images. Real placement differs.
- Value: measures the invariance that remains in practice, and robustness to common faults.
- Data and code: available, trained networks only. (a) Every unit is rotated about a random axis by 10, 20 or 30 degrees, constant for a participant, five draws. Reported: BA, and the share of decisions that differ between a repetition and its exchanged copy when both have their own placement error. (b) Each unit in turn is replaced by its training mean.
- Strengthens: small losses and fewer inconsistent decisions than networks trained on both orders. Weakens: inconsistency similar to theirs; the exact guarantee then has little practical weight.

### E6. The published method for PHYTMO, repeated on our data
- Weakness: a support vector machine is reported with 94 to 97% (squat) and 99 to 100% (knee) in unseen volunteers, above our 89.2 and 94.4%, and the first analysis could not say why.
- Value: separates the influence of the unit of evaluation from that of the method.
- Data and code: available. Windows of 3 s with 50% overlap, mean, standard deviation, maximum and minimum of 24 signals, one classifier per exercise and side, one volunteer left out. The published software settings are not given in full, so standardised features and default penalties are used (C = 1; linear, quadratic and Gaussian kernels). The same classifiers are then scored on our repetitions, and on our five folds.
- Strengthens: the gap is explained by the unit of evaluation. Weakens: the support vector machine is better on identical repetitions and folds; this is then stated.

### E7. One patient left out at a time on KneE-PAD
- Weakness: all patient results rest on one partition into five folds; the closest published value (87.1%) used this protocol.
- Value: shows whether the result depends on the partition or on the number of training patients, and makes the published value easier to place. It cannot remove the influence of the 16 patients used in development.
- Data and code: available. SymDual-Net with three seeds and the trees with three random states, 31 folds.
- Strengthens: similar or higher accuracy. Weakens: lower accuracy, or trees equal to the network.

### E8. Referral of uncertain repetitions
- Weakness: calibration is reported, but not whether the confidence is useful.
- Value: a supervised home programme could send uncertain repetitions to a therapist.
- Data and code: stored predictions. Accuracy and the detection of weight transfer for the most confident 100, 90, ... 50% of repetitions, with participant bootstrap.
- Strengthens: accuracy rises steadily when uncertain repetitions are referred. Weakens: missed weight transfers remain among the confident decisions.

## Considered and rejected

| Experiment | Reason |
|---|---|
| Networks with one path trained alone | The two paths share no weights, their losses are added and their gradients are clipped separately, so each path is already trained as if alone apart from random numbers. This is stated in the article instead. |
| Injured side as input, or legs ordered as injured and healthy | Tried during development on validation patients: no gain (86.0% with and 86.3% without the injured side; trees 79.9% with ordered legs and 83.8% with both orders). |
| New features, deeper networks or attention for a higher accuracy | Would be chosen after the test patients had been scored. |
| More datasets for training, or synthetic repetitions | Merging was tested and lowered the BA in patients; synthetic data cannot replace new participants. |
| Repeating the whole development without the 16 patients | The design decisions cannot be made again without knowledge of the results. Only new patients can give this evidence. The separate results for both groups stay in the article. |
| Real left-foot recordings for GAITEX | Do not exist. E4 is the closest test that the data allow. |
| More transfer tests between datasets | The present ones already show that transfer fails. |
| More seeds | The variation between patients is much larger than that between seeds. |
| Personal calibration with labelled repetitions | A different setting (known patients), already covered by the trial splits. |
