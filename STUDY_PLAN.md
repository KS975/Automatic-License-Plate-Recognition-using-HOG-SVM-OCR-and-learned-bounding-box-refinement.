# Expanded experimental plan (29 November 2026)

This revision begins while the team is waiting for the instructor's feedback.
The initial Python still-image pipeline and its original results are preserved.
The expanded study uses a pinned snapshot of the OpenALPR US benchmark. It
keeps the original training images, grows the training set to 120 and validation
set to 30, excludes all 10 original test images from model development, and
reserves 40 previously unused images for a new held-out test. Split integrity
and annotations are audited before fitting any new models.

- E00: Recheck the saved 40-image detector against the historical 10-image test.
- E01: Compare the saved detector, a refit using the same 40 images, and nested
  subsets of 80 and 120 training images. Use C=0.1; also test C=0.01 and C=1 on
  all 120 training images. Keep OCR and ranking fixed.
- E02: Run OCR with the annotated plate coordinates, comparing the original
  padded crop, additional padding, CLAHE contrast enhancement, and Otsu
  thresholding. This diagnostic deliberately bypasses detection.
- E03: For the best E01 detector, compare all four OCR crop choices with three
  candidate scoring rules (original, detector only, and increased OCR weight).
  Log every combination, regardless of outcome.
- E04: Try a lower detector threshold on the best E03 configuration.
- E05: Lock the configuration selected strictly by the validation results;
  evaluate the original baseline and locked configuration on exactly the same
  40 new test images. Keep the test results even if changes are unfavorable.
- E06: Use annotated crops on the new test to diagnose the recognition gap
  after the configuration has been locked. Do not retune from test outcomes.

Model selection: maximize end-to-end exact matches on validation, then selected
box localization count, then mean normalized character similarity. Remaining
ties keep the earlier run. The classifier and OCR remain CPU based; the project
does not claim an NVIDIA TAO/DeepStream implementation or video throughput.

Record exact counts, candidate coverage (any of the top eight candidates reaches
IoU >= 0.5), conditional OCR accuracy, normalized character similarity, elapsed
inference time, predictions, warnings, and failed attempts. Retain the original
baseline and report the new paired comparison separately from historical results.

## Pretraining split audit correction

The provisional image-ID split had several cross-partition repeated normalized
plate strings. Before any new fitting or experiment predictions, the split was
refined with `refine_split.py`: active train, validation, new test, and historical
test partitions have disjoint normalized labels; the new validation additions
and test use distinct normalized labels. All original lists are preserved.
The reserve images are unused and may share labels with an active partition.
Both the initial and corrected audits are retained for the progress record.
