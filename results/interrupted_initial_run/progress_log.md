# Experiment progress log

- [2026-11-29 Pacific time] Preserved the previous 60-image prototype, trained detector, and measured results in Git.
- [2026-11-29 Pacific time] Pinned the benchmark and downloaded all 222 image/annotation pairs; all decoded and had valid annotations.
- [2026-11-29 Pacific time] The first image-only split had no byte-identical image groups crossing partitions, but its label audit found three train/test, two train/validation, and one validation/historical-test groups with matching normalized text. This could overstate generalization. Before any new training or inference, refined the split using normalized labels to keep active partitions disjoint. The first and corrected audits are both retained. The 22 unused reserve images may share labels with active partitions and are never used in experiments.
- [2026-11-29 Pacific time] Built the expanded CPU environment; the packaged pretrained RapidOCR recognizer successfully read a synthetic test crop.
- [2026-11-29T15:30:18-08:00] Start validation. The new held-out test images will not be used to choose settings.
- [2026-11-29T15:30:18-08:00] Extracting positive and negative HOG patches from 120 training images; subsets are nested.
- [2026-11-29T15:30:19-08:00] Trained train40_C0.1: 120 positive / 480 negative, 0.02 s, 0 warnings.
- [2026-11-29T15:30:19-08:00] Trained train80_C0.1: 240 positive / 960 negative, 0.03 s, 0 warnings.
- [2026-11-29T15:30:19-08:00] Trained train120_C0.1: 360 positive / 1440 negative, 0.06 s, 0 warnings.
- [2026-11-29T15:30:19-08:00] Trained train120_C0.01: 360 positive / 1440 negative, 0.05 s, 0 warnings.
- [2026-11-29T15:30:19-08:00] Trained train120_C1: 360 positive / 1440 negative, 0.06 s, 0 warnings.
- [2026-11-29T15:30:19-08:00] Evaluating historical_test__saved40_C0.1__raw_p04__h0.3 (10 images).
- [2026-11-29T15:30:21-08:00] E00_historical_test_recheck: localization 8/10; exact 3/10; top-8 coverage 8/10; mean similarity 0.631; 0.221s/image.
- [2026-11-29T15:30:21-08:00] Evaluating validation__saved40_C0.1__raw_p04__h0.3 (30 images).
- [2026-11-29T15:30:28-08:00] E01_1_saved40_C0.1: localization 21/30; exact 14/30; top-8 coverage 27/30; mean similarity 0.762; 0.215s/image.
- [2026-11-29T15:30:28-08:00] Evaluating validation__train40_C0.1__raw_p04__h0.3 (30 images).
