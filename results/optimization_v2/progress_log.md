# Accuracy optimization phase

The earlier 40-image test is now diagnostic history. This phase uses the existing 30-image validation set to select changes and retains the remaining label-disjoint reserve for a future independent check. The first experiment retrains the candidate scoring component using the 80 extra training images, which were not used to fit the saved original detector. It compares learned candidate scoring methods on identical cached validation proposals. The original pipeline and expanded study remain preserved in the main branch.
- [2026-11-29T16:11:59-08:00] Start candidate ranker experiment. Preserve all earlier results and leave the reserve unpredicted.
- [2026-11-29T16:11:59-08:00] Validation original candidate oracle: 20/30 achievable if exact candidates were always selected. The 15 label-disjoint reserve images remain untouched by inference.
- [2026-11-29T16:11:59-08:00] Generating candidate-level ranker training examples from 80 images not used to fit the saved 40-image detector.
- [2026-11-29T16:12:16-08:00] Training rankers on 635 candidate boxes; 108 correct localizations and 44 exact-match candidates.
- [2026-11-29T16:12:16-08:00] original_manual: validation localization 21/30, exact 14/30, character similarity 0.762.
- [2026-11-29T16:12:16-08:00] exact_logistic: validation localization 25/30, exact 19/30, character similarity 0.829.
- [2026-11-29T16:12:16-08:00] two_stage_logistic: validation localization 23/30, exact 18/30, character similarity 0.782.
- [2026-11-29T16:12:16-08:00] pairwise_logistic: validation localization 22/30, exact 15/30, character similarity 0.730.
- [2026-11-29T16:12:16-08:00] shallow_boosted_ranker: validation localization 25/30, exact 19/30, character similarity 0.801.
- [2026-11-29T16:12:16-08:00] Validation winner: exact_logistic; 19/30 exact. No new test/reserve predictions performed.
- Validation-selected logistic ranking improves exact recognition from 14/30 to 19/30, with five gains and zero regressions. Candidate oracle is 20/30.
- Locked-ranker retrospective diagnostic of the prior test gives 20/40 exact (baseline 16/40); these are previously examined images, not a fresh test. No settings were modified based on this diagnostic.
- The first command-line verification attempt could not read a script from a pipe through the offline wrapper. Re-ran the verification using a local script file; fresh inference matched a saved validation improvement. The 15 fresh reserve images remain untouched.
