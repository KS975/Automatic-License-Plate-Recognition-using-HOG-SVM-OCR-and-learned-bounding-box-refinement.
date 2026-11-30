# Observations from expanded experiments

## Pretraining corrections and reproducibility

- All 222 image/annotation pairs downloaded from the pinned OpenALPR source revision were valid. The first image-level partition had repeated normalized plate labels across active splits. Before training, the manifest was rebuilt to prevent label reuse between training, validation, the new test, and the historical test. No byte-identical image hashes or matching normalized plate strings are shared across active splits after correction. This is a conservative leakage control; it does not guarantee independent capture conditions or vehicle identity.
- The original saved detector reproduced the prior 10-image test (8 localized and 3 completely correct). The 40-image refit produced practically identical weights (maximum absolute coefficient difference approximately 7.4e-9) and the same 30-image validation predictions. All five new SVM fits completed without convergence warnings.
- An initial validation attempt was interrupted by a network/telemetry review. Its partial results remain in `results/interrupted_initial_run/`. The complete study restarted under a local-only inference process with runtime telemetry disabled.

## Validation (30 images)

- At C = 0.1, the 40-, 80-, and 120-image models achieved 14, 12, and 14 exact matches respectively. The top-8 proposal coverage improved from 27/30 to 28/30, but additional data alone did not improve complete recognition.
- Among 120-image models, C = 0.01, 0.1, and 1 each had 14 exact matches. C = 1 localized 23 images compared with 20 for the other two C values and was selected by the recorded validation tie-break.
- OCR on annotated crops favored the original 4% padded color crop (22/30 exact). Increased padding (17/30), CLAHE (16/30), and Otsu thresholding (11/30) were worse. With the chosen detector and original ranking, the same alternatives gave 5, 10, and 5 full exact matches, versus 14 for the original crop. Added context can include unwanted plate/frame text; aggressive preprocessing can remove features the pretrained recognizer uses.
- Using detector score only reduced localization from 23/30 to 16/30 and exact matches from 14/30 to 12/30. Doubling the OCR confidence weight reduced exact matches to 13/30. Relaxing the detector threshold from 0.30 to 0.00 did not change localization, the exact matches, or top-8 coverage, and increased mean inference time. The original preprocessing/ranking/threshold were retained.

## New held-out test (40 images)

| Metric | Saved baseline | Validation-selected model |
|---|---:|---:|
| Localized | 35/40 (87.5%) | 26/40 (65.0%) |
| Full exact match | 16/40 (40.0%) | 13/40 (32.5%) |
| Top-8 proposal coverage | 39/40 (97.5%) | 37/40 (92.5%) |
| Mean normalized character similarity | 85.27% | 79.91% |
| Mean CPU inference time | 0.222 s | 0.221 s |

- The new model gained four exact matches and lost seven existing successes (nine both correct, twenty both incorrect). Its better validation localization did not generalize to the new test; the baseline remains the stronger demonstrated configuration on this test set. No configuration was changed after testing.
- The selected model had 13 localized-but-wrong-text errors, 11 cases where a matched top-8 proposal existed but a different candidate was selected, and 3 cases with no matched proposal. The baseline had 19, 4, and 1 respectively. The regression is mainly in candidate selection: of the nine fewer localized images, seven can be attributed descriptively to the increased gap between proposal coverage and selected-box localization, and two to lower proposal coverage.
- Annotated-crop OCR succeeded on 29/40 images (72.5%); it read 17 of the 27 selected-pipeline failures exactly. Thus useful plate information often exists in the image, but the current candidate/crop pipeline fails to deliver it to OCR. The remaining 11 annotated-crop OCR failures show that correct localization alone cannot solve the task.
- The sample is small (one test image equals 2.5 percentage points). Indicative Wilson 95% intervals for complete accuracy are 26.3-55.4% for the baseline and 20.1-48.0% for the selected configuration. These are descriptive intervals and may not fully reflect correlated capture conditions.

## Next direction

Test better negative patch sampling, more robust candidate ranking, and a recognition model adapted to plate characters on additional independent data. Keep a fresh test split for any subsequent model selection. Vehicle-level grouping, larger benchmark sets, and video evaluation are future work. The current results do not establish NVIDIA TAO/DeepStream or real-time video performance.
