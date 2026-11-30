# Accuracy optimization V3: learned box refinement

This phase improves the earlier candidate ranking system. The original 40-image HOG/SVM detector continues to propose up to eight boxes. The new box regressor learns the center translation and scale correction from 80 additional training images: 187 genuine near-plate proposals (IoU >= 0.25) and 2,880 synthetic jitters around annotated training boxes. Validation labels are never used to fit the box or ranking models.

## Actual results

All rates in the following table use the same 30 development validation images. A full exact match requires both IoU >= 0.5 and a completely correct normalized plate string. The 15 label-disjoint fresh reserve images remain unpredicted, and this phase does not re-evaluate the previous 40-image test.

| Configuration | Localized | Full exact match | Mean selected IoU | Character similarity |
| --- | ---: | ---: | ---: | ---: |
| Previous learned ranker (V2) | 25/30 (83.3%) | 19/30 (63.3%) | 0.616 | 82.94% |
| Learned box refinement and boosted ranking (V3) | 29/30 (96.7%) | 24/30 (80.0%) | 0.742 | 91.90% |

Five new validation images became completely correct; none of the 19 earlier exact matches regressed. The initial manual-ranking baseline was 14/30 (46.7%) exact on these same images. All three stages can be compared in the included figure. These are development results, not a claim of 80% independent test accuracy.

## Experiments and method

1. Extract local appearance, directional edge profiles, and HOG context around each proposed box. Train a supervised model of the box's normalized center shift and log width/height change.
2. Compare median correction, Ridge regression on compact appearance, Ridge on appearance plus HOG, and Extra Trees regression in five-fold image-group cross-validation. Extra Trees with the full learned correction wins: mean best proposal IoU rises from 0.633 to 0.787 on held-out training folds, and the number of training-fold images with an IoU >= 0.7 proposal rises from 30/80 to 67/80. Median correction was worse than the original.
3. Recognize the original candidate and candidates adjusted by 60% and 100% of the learned change. The validation candidate pool contains an exact localized/text-matched alternative on 25/30 images, up from 20/30. This is an annotation-assisted diagnostic ceiling for the recorded alternatives, not inference accuracy.
4. Fit union rankers on out-of-fold refined candidates generated from the 80 training images. The selected shallow HistGradientBoostingClassifier learns on 1,905 candidate alternatives (227 exact localized/text matches). It uses only candidate geometry, OCR confidence, text length, agreement, and original-versus-refined crop features. The selected configuration uses all three crop versions. No ground-truth text or box is an inference feature.

See `results/box_refinement/validation_summary.csv` for the seven measured configurations, including failures. Partial correction with the old ranker did not increase exact matches; combining all crops with a standard logistic ranker also underperformed the selected boosted ranker. Selection used validation exact count, then localization count, then mean character similarity.

## Verified inference and cost

After locking the configuration, the full inference pipeline was rerun from the original 30 validation images, alternating the order of V2 and V3. All 30 V3 texts and boxes matched the saved validation experiment. Mean inference time increased from 0.256 to 0.555 seconds per image on the measured CPU environment, excluding initialization and image loading. The accuracy gain requires more OCR crops; this is still an offline image benchmark rather than a video throughput result.

## Reproduce or use the model

After installing `requirements_experiments.txt` and obtaining the benchmark using `prepare_data.py`, use:

```bash
python predict_refined.py data/openalpr_us/<benchmark-image>.jpg --output results/refined_prediction.jpg
```

The filename placeholder must be replaced with a downloaded image name. On Linux the optional local-only inference wrapper is:

```bash
python offline_guard.py predict_refined.py data/openalpr_us/<benchmark-image>.jpg --output results/refined_prediction.jpg
```

The trained `models/box_refinement/pipeline.joblib` includes the chosen refiner and ranking models. Use the pinned library versions and this trusted locally fitted model file. Reproduce fitting without overwriting existing measurements:

```bash
python optimize_boxes.py --output-dir results/box_refinement_reproduced --model-output models/box_refinement_reproduced/pipeline.joblib
```

The script reuses the earlier recorded candidate lists and the corresponding original benchmark images; it regenerates the learned crop corrections and OCR. The older `predict_ranked.py` remains available. To view the new comparison figures, open `results/box_refinement/figures/` or regenerate them with `python make_box_figures.py`.

## Evidence files

- `regression_training.json`, `oof_geometry.csv`: training sample counts and grouped cross-validation outcomes.
- `training_oof_crop_options.json`, `validation_crop_options.json`: all candidate variants and OCR outputs.
- `validation_crop_oracles.csv`, `union_ranker_training.json`: alternative coverage and ranker counts.
- `validation_summary.csv`, `selection.json`, `runs/*/predictions.csv`: every validation configuration and the locked selection.
- `validation_replay.json` and `validation_replay_predictions.csv`: full-pipeline reproduction and measured inference time.
- `remaining_errors.json`, `progress_log.md`, `console.log`: failures, observations, and actual runtime trace.

## Next optimization

Six validation images remain incorrect: one has an exact alternative that the final ranker did not select, and five have no exact alternative in the current crop pool. Among the latter five, only one was correctly read by OCR on the annotated ground-truth crop; four were still incorrect even with the known box. The next priority is a stronger or plate-adapted OCR recognizer. The fresh reserve should be evaluated only after the recognition configuration has been selected.
