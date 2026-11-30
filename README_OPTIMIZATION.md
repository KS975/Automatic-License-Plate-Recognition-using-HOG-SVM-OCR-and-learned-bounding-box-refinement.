# Accuracy optimization phase 2

## Result

The original 40-image HOG/SVM detector and original RapidOCR crop preprocessing are retained. A learned candidate ranker replaces the hand-written scoring rule. The ranker uses only information available at inference (detector margin, OCR confidence, text length, candidate geometry, and agreement with competing candidates). It is trained on 80 additional training images not used to fit the original detector: 635 candidate boxes, including 108 correctly localized candidates and 44 complete exact matches. No validation labels were used for fitting the rankers.

Four candidate ranking approaches were compared on the same 30 validation images. Logistic regression targeting exact recognition was selected by validation exact count, then localization and normalized character similarity.

| Ranking | Localization | Full exact match | Character similarity |
| --- | ---: | ---: | ---: |
| Original manual score | 21/30 | 14/30 (46.7%) | 76.19% |
| Exact logistic regression | 25/30 | 19/30 (63.3%) | 82.94% |
| Two-stage logistic regression | 23/30 | 18/30 (60.0%) | 78.17% |
| Pairwise logistic ranking | 22/30 | 15/30 (50.0%) | 73.02% |
| Shallow boosted ranker | 25/30 | 19/30 (63.3%) | 80.08% |

The selected ranker gained five validation exact matches, with no previously correct validation image lost. The current candidate-list oracle can recognize 20/30 validation images; this is a label-assisted diagnostic, not achievable accuracy without a learned selection rule. The selected ranker approaches that ceiling (19/30).

The previously examined 40-image test is diagnostic history. Applying the locked ranker retrospectively gives 20/40 exact (50.0%) versus the original 16/40 (40.0%); 16 are correct under both, 4 improve, and none lose an already correct result. Localization is 33/40 versus 35/40. These data are no longer a fresh test and should not be presented as independent final accuracy. The 15 remaining label-disjoint reserve images have not undergone inference.

## View and reproduce

- `results/optimization_v2/validation_summary.csv`: all five validation comparisons.
- `results/optimization_v2/candidate_ceiling.json`: candidate-level oracle counts and proposed-detector union diagnostics.
- `results/optimization_v2/ranker_training.json`: measured training sample counts and feature names.
- `results/optimization_v2/validation_diagnostic/diagnostics.json`: paired improvements and remaining bottlenecks.
- `results/optimization_v2/previous_test_diagnostic/diagnostics.json`: retrospective results, explicitly not independent.
- `models/optimization_v2/rankers.joblib`: locally fitted ranking models, intended to be used with the pinned scikit-learn version.

Run the new pipeline from the extracted project directory after installing `requirements_experiments.txt` and preparing the benchmark:

```bash
python prepare_data.py --include-reserve
python predict_ranked.py data/openalpr_us/<benchmark-image>.jpg --output results/ranked_prediction.jpg
```

Replace the placeholder with the filename of a benchmark image. On Linux the offline wrapper can enforce local-only inference:

```bash
python offline_guard.py predict_ranked.py data/openalpr_us/<benchmark-image>.jpg --output results/ranked_prediction.jpg
```

To reproduce training with the existing validation candidate cache while keeping the saved measurements:

```bash
python optimize_ranking.py --output-dir results/optimization_reproduced --model-output models/optimization_reproduced/rankers.joblib
```

The supplied ranker and diagnostics were fitted/evaluated using only the pinned benchmark data. The fresh inference check confirmed that the deployed ranker reproduces a measured validation improvement.

## Next experiment

There are 10 validation images with no exactly correct candidate under the existing detector/OCR. Five of these become correct when OCR uses the annotated plate crop; five remain incorrect even with the annotated crop. Focus on crop refinement and recognition rather than repeatedly retuning candidate ranking. Compare methods on the validation set and preserve a genuinely new evaluation split for a final measurement. A bounding-box refinement model, small crop alternatives, and a plate-oriented recognizer are reasonable next experiments.
