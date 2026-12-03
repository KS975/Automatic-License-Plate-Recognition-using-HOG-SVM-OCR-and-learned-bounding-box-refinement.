# Model exploration and final evaluation

ECEGR 4750, Seattle University | Model comparison: November 30, 2026 · Final paper and results companion: December 3, 2026

This supplement extends the V3 repository without replacing its detector, box refiner, OCR model, historical measurements or prior progress logs. It answers the instructor's request for three model explorations, hyperparameter comparisons, a block diagram and measured performance metrics. The selected configuration was frozen before the new 15-image evaluation.

## Dataset and code

- **Dataset:** [OpenALPR benchmarks, US subset, pinned revision 9790ed2](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/us), containing photographs, box coordinates and plate strings. [Upstream repository and license](https://github.com/openalpr/benchmarks). The full catalog has 222 pairs; `manifest_expanded.json` records their exact partitions.
- **Team code:** [GitHub repository](https://github.com/KS975/Automatic-License-Plate-Recognition-using-HOG-SVM-OCR-and-learned-bounding-box-refinement.). The paper and notebook link to this project.
- **Results companion:** [open in Colab](https://colab.research.google.com/github/KS975/Automatic-License-Plate-Recognition-using-HOG-SVM-OCR-and-learned-bounding-box-refinement./blob/master/ALPR_Results_Viewer.ipynb) or [get the executed notebook](ALPR_Results_Viewer.ipynb). The paper is available as [PDF](report/ALPR_Research_Summary_Revised.pdf) and [Word](report/ALPR_Research_Summary_Revised.docx).

| Mutually exclusive photo group | Count | Purpose |
|---|---:|---|
| Original train | 40 | Original detector. |
| Additional train | 80 | Box correction and ranker fitting. Together with the first row: 120 training photos. |
| Development validation | 30 | Selected models; includes the original 10 validation images. |
| Earlier test | 40 | Evaluated the expanded detector; later used only for retrospective analysis. |
| Original test | 10 | Separate pilot test. |
| Eligible reserve | 15 | Independent evaluation after model selection. |
| Excluded reserve | 7 | Normalized plate text also occurred in active partitions. |
| **Total distinct photos** | **222** | The reserve totals 22; the pilot 60 are already represented. |

A plate crop is not a new photograph. Ranker training used 1,905 alternatives from 80 photos; validation used 714 from 30. The 40/80/120 detector runs used nested subsets of the training pool.

## How each Figure 1 block works

![Block diagram](results/model_exploration/figures/01_pipeline_block.png)

1. **Input image:** one color photograph is supplied, without reference text or box coordinates.
2. **HOG + linear SVM:** local edge directions describe windows. A classifier scores them; suppress overlapping windows and keep up to eight plate candidates.
3. **Extra Trees refiner:** randomized regression trees predict shifts and size corrections. Keep the original and 60%/100% corrections.
4. **RapidOCR:** a pretrained optical character recognizer reads the possible crops with a 4% margin; it returns text and confidence.
5. **Candidate ranker:** score each crop using 33 features including scores, text agreement and box geometry.
6. **Final prediction:** the highest-ranked crop provides one box and one normalized plate string. Only the dashed evaluation step sees the reference answer.

**Measured validation example:** on `wts-lg-000165.jpg`, the original region clipped the last characters (`CGT20`). The learned correction expanded the region, and recognition returned `CGT2069`; IoU rose from 0.375 to 0.769. It is a development example, not a claim about independent-test accuracy. Image source and licensing are recorded in `results/model_exploration/figures/PHOTO_SOURCES.txt`.

![Actual pipeline stages](results/model_exploration/figures/02_pipeline_example.png)

## Three-model exploration

All three model families were trained on precisely the same **1,905 candidate alternatives from 80 training images**, including 227 positive targets. The V3 refiner produced the training crop alternatives out of fold by image. Each training image contributes equal total sample weight, and all classifiers use balanced class weighting. In the 30-image validation pool there are 714 alternatives, including 101 positives. A positive target requires IoU >= 0.5 and an exact normalized plate string. All three classifiers rank the same original and corrected candidates using the same features.

| Model | Best searched parameters | Full exact (30) | Localized (30) | Char. similarity | Candidate AP | Candidate F1 at 0.5 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | C = 0.1 | 23/30 (76.7%) | 28/30 (93.3%) | 90.56% | 0.774 | 0.818 |
| Random Forest | 100 trees, max depth 4 | 24/30 (80.0%) | 29/30 (96.7%) | 91.90% | 0.942 | 0.855 |
| Histogram Gradient Boosting | 7 leaves, learning rate 0.1 | 24/30 (80.0%) | 29/30 (96.7%) | 91.90% | 0.876 | 0.911 |

![Measured comparison](results/model_exploration/figures/03_ranker_comparison.png)

Random Forest had higher candidate AP; boosting and the best forest tied on all three predefined pipeline-level selection metrics. The rule maximizes full exact matches, then localization, then character similarity, retaining the earlier V3 configuration on a complete tie. The seven-leaf boosted model was therefore retained. A full image-based replay reproduced all 30 saved validation boxes and texts. Candidate AP is not object-detection mAP.

### Hyperparameter choices

| Model | Values explored | Full exact match / 30 |
|---|---|---|
| Logistic Regression | C = 0.1, 0.5, 1.0 | 23, 21, 21 |
| Random Forest | 50, 100, 200 trees × depth 4, 8, 12 | 24 for all depth-4 fits; 23 for all depth-8 and depth-12 fits |
| Histogram Gradient Boosting | max leaf nodes = 5, 7, 15 (learning rate 0.1) | 24, 24, 23 |

![Hyperparameter grid](results/model_exploration/figures/04_hyperparameter_grid.png)

All 15 measured configurations, fixed settings, candidate precision/recall/F1/AP/ROC AUC, and per-image predictions are retained in the experiment directory. The earlier study additionally tested SVM C = 0.01, 0.1 and 1, 40/80/120 training images, crop padding, CLAHE, Otsu, detector threshold and scoring. The V3 geometry study separately compared median correction, two Ridge feature sets, and Extra Trees. These negative and positive observations remain part of the research record.

## Locked independent test

| Pipeline | Localized (15) | Full exact (15) | Mean IoU | Character similarity | Mean CPU seconds/image |
|---|---:|---:|---:|---:|---:|
| V1 manual | 13/15 (86.7%) | 3/15 (20.0%) | 0.582 | 76.60% | 0.240 |
| V2 logistic | 8/15 (53.3%) | 1/15 (6.7%) | 0.423 | 60.10% | 0.234 |
| V3 boosted | 13/15 (86.7%) | 6/15 (40.0%) | 0.690 | 82.86% | 0.522 |
| Selected ranker | 13/15 (86.7%) | 6/15 (40.0%) | 0.690 | 82.86% | 0.494 |

![Fresh reserve results](results/model_exploration/figures/05_fresh_test.png)

The selected ranker and the saved V3 model yield identical texts and boxes on all 15 images; the timing difference is measurement variation, not a separate accuracy improvement. Compared with V1, three previously incorrect images became exact matches and no previously correct images were lost. The final 40.0% exact accuracy is 20 percentage points higher than V1 but substantially below the 80.0% validation result. The final failure counts are seven correct localizations with wrong text and two incorrect localizations. The approximate 95% Wilson interval for the final exact rate is 19.8–64.3%; this small set does not justify broad performance claims. No model was selected or retuned using the reserve. The original examined 40-image test remains in the prior experiment folder.

## Performance metrics

| Metric | Meaning |
|---|---|
| IoU | Area of intersection divided by area of union of predicted and annotated boxes; missing prediction has IoU 0. |
| Localization accuracy | Number of images with selected-box IoU >= 0.5 divided by number of images. |
| Full exact match | Images satisfying IoU >= 0.5 and identical uppercase alphanumeric strings divided by all images. |
| Character similarity | Mean of `1 - edit_distance(predicted, actual) / max(len(predicted), len(actual), 1)`. |
| Candidate precision, recall, F1 | Classification of correct candidate alternatives using a probability threshold of 0.5. |
| Candidate AP and ROC AUC | Threshold-independent classifier discrimination on the same candidate-level validation examples. AP summarizes the precision-recall curve. |
| CPU inference time | Actual full detector, refinement, recognition and ranking time; excludes reading files and model initialization. |

## Run the selected pipeline

Open the existing V3 project folder, with this supplement applied. Use Python 3.12 and the pinned versions:

```bash
python -m pip install -r requirements_experiments.txt
python prepare_data.py --include-reserve
python predict_final.py data/openalpr_us/wts-lg-000165.jpg --output results/final_preview.jpg
```

The small `models/model_exploration/final_ranker.joblib` contains the selected fitted classifier and a checksum binding it to the saved V3 refiner and HOG/SVM weights. Existing V3 models and `predict_refined.py` remain usable. Only trust the locally fitted model artifacts included with this project.

To reproduce the experiments without overwriting the submitted results:

```bash
python compare_rankers.py --output-dir results/model_exploration_reproduced --model-output models/model_exploration_reproduced/final_ranker.joblib
python evaluate_model_exploration.py --stage validation --results-dir results/model_exploration_reproduced --ranker models/model_exploration_reproduced/final_ranker.joblib
python evaluate_model_exploration.py --stage fresh-test --results-dir results/model_exploration_reproduced --ranker models/model_exploration_reproduced/final_ranker.joblib
python make_feedback_figures.py --results-dir results/model_exploration_reproduced --ranker models/model_exploration_reproduced/final_ranker.joblib
```

On Linux, the original `offline_guard.py` can wrap these scripts once the requirements and benchmark data are installed. This was used for the reference runs. Repeating the last test reproduces the same now-examined set; it is not another independent test.

## Evidence and progress tracking

- `results/model_exploration/search_plan.json`: predetermined grid and selection rule.
- `training_profile.json`: image counts, target counts, feature names and checksums of V3 study inputs.
- `validation_grid.csv`, `family_best.csv`, `runs/*`: all settings, measurements and predictions (including unfavorable runs).
- `selection.json`: frozen winning configuration and model digest; `validation_replay.json` verifies deployed inference.
- `fresh_test_started.json`, `fresh_test_comparison.json`, `fresh_test_predictions.csv`: the final reserve list, pre-test lock, paired measurements and all outputs.
- `progress_log.md` and console captures: chronological record of actual runs.

The comparison addresses the selected ranking task, with the same detection/refinement/OCR stages for all three families. This is a small CPU still-image study and does not implement the reference NVIDIA system or measure real-time video throughput.
