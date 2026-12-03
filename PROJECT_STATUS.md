# Project status — ALPR still-image benchmark

## Completed and verified

- Implemented and evaluated the CPU-only HOG + linear SVM detector, pretrained RapidOCR recognizer, learned candidate ranking and Extra Trees box correction.
- Expanded to 222 US OpenALPR image/annotation pairs, with frozen active splits and a 15-image label-disjoint reserve for a final test. Dataset source and exact revision are recorded in `manifest_expanded.json`; the public data are obtained with `prepare_data.py`.
- Retained the unsuccessful expanded-detector study, OCR preprocessing attempts and ranking/refinement experiments. On the same 30 development images, full exact matches rose from 14 (manual score) to 19 (V2 logistic) to 24 (V3). V3 localized 29/30.
- Compared Logistic Regression, Random Forest and Histogram Gradient Boosting on the same 1,905 out-of-fold training candidates and 714 validation candidates. Evaluated 15 hyperparameter combinations. The existing seven-leaf boosted ranker was retained using the predefined validation selection rule.
- Replayed all 30 selected validation predictions from original images. Every text and bounding box matched the cached experiment.
- After locking the selection, evaluated V1, V2, V3 and the selected ranker on the same 15 never-before-predicted reserve images. Exact matches were 3, 1, 6 and 6, respectively. The selected pipeline localized 13/15. Validation accuracy (80%) must not be confused with fresh-test exact accuracy (40%).
- Added a block diagram, actual step-by-step example, model comparison, hyperparameter and fresh-test plots; updated the executed results notebook and four-page report plus the team’s separate contribution page.

## Final submission materials

- Four-page study and the team’s contribution page: [PDF](report/ALPR_Research_Summary_Revised.pdf) and [Word](report/ALPR_Research_Summary_Revised.docx).
- Results companion: [Colab](https://colab.research.google.com/github/KS975/Automatic-License-Plate-Recognition-using-HOG-SVM-OCR-and-learned-bounding-box-refinement./blob/master/ALPR_Results_Viewer.ipynb) or the [executed notebook](ALPR_Results_Viewer.ipynb). The notebook runs in a fresh directory and also supports repository mode.
- [Final revision record](results/final_submission_progress.md): evidence for the data split, block-by-block report, error analysis, and the independent validation-example replay.
- For handoff, upload the update to the branch linked above and test both the GitHub and Colab links with the instructor’s access level.

## Remaining research limitations

- The benchmark is a small still-image, one-plate-per-image study. The selected model did not make all validation improvements generalize; its nine fresh failures include seven localized plates with incorrect text and two localization failures.
- A plate-specific recognition model or more independent images could be investigated in a subsequent study. The fresh test is now examined and must not be used for retuning or counted again as a new independent test.
- No TAO/DeepStream, GPU or real-time video experiment has been performed. The NVIDIA article is a reference, not our measured performance.
