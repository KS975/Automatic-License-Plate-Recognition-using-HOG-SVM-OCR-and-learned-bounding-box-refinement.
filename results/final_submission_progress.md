# Final submission revision | December 3, 2026

This entry documents reporting and reproducibility work on V3. No new training or model selection was performed, and the 15-image reserve was not reused as a new independent experiment.

| Work performed | Evidence and observation |
|---|---|
| Audit the sample counts | Compared the two manifests and the model-selection reserve list. The seven exclusive counts sum to 222; the pilot 60 were already included. Notebook Section 1 checks identity and overlap. |
| Trace the pipeline on a real photo | Reran the stored pipeline on development photo wts-lg-000165.jpg. The original proposal read CGT20; the selected fully adjusted box [842, 291, 126, 62] read CGT2069, matching the saved example. OCR confidence was 0.98493 on the original and 0.98092 on the corrected crop; confidence alone would prefer the incomplete string. |
| Reconcile the final evaluation | Recomputed the per-image exact matches and localization from saved predictions, compared the same images across V1, V2 and V3, and checked which errors remained. Selected V3 gained three exact reads over V1 and lost none. Seven plates were localized but misread; two were not localized. |
| Preserve unfavorable comparisons | Recorded that the expanded detector fell from 16 to 13 exact reads on the earlier 40 images; several crop preprocessing variants also reduced reader-only accuracy. Retained all original records. |
| Verify the public notebook link | GitHub lists master as the default branch. The notebook file at the root of that branch was retrieved successfully. Updated the Colab links and the notebook’s paper link to use this branch. |
| Deliver reproducible materials | Revised the provided team paper (Word and PDF), clarified every Figure 1 block and key metrics, separated learning outcomes, references/AI use and contributions. Executed the notebook once from an empty directory using its embedded measurements, and verified repository mode and its optional single-image inference. |

Source files: `manifest.json`, `manifest_expanded.json`, `results/model_exploration/selection.json`, `pipeline_example.json`, `fresh_test_predictions.csv` (the last two inside the same model-exploration directory) and `results/experiments/summary.csv`. The model-development chronology, including failed attempts, remains in the original result folders.
