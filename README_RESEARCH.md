# Expanded automatic license plate recognition experiment

ECEGR 4750, Seattle University. The original proposal prototype is preserved in `alpr.py`, `manifest.json`, `models/plate_hog_svm.npz`, and the original files in `results/`. The expanded study uses the public OpenALPR US benchmark and a CPU-based HOG + linear SVM detector followed by the bundled pretrained RapidOCR PP-OCRv6 small recognizer. It is a still-image study. It does not implement NVIDIA TAO, DeepStream, or video deployment.

## Review the measured results first

The actual expanded results are already included. Open `ALPR_Results_Viewer.ipynb` (local Jupyter, PyCharm, or Colab) (pandas and IPython are required for interactive viewing), or look under `results/experiments/`:

| File | Purpose |
| --- | --- |
| `summary.csv` | All additional experimental runs, including unfavorable results |
| `selected_config.json` | Validation-selected configuration, locked before the new test |
| `final_test_comparison.json` | Paired baseline vs. selected-model test metrics and error categories |
| `progress_log.md` | Timestamped experiment log, split corrections, interruptions, and observations |
| `dataset_audit_initial.json` and `dataset_audit.json` | Initial split and corrected split audits |
| `runs/*/predictions.csv` | Actual labels, predictions, IoU, and metrics for every run |
| `figures/` | Figures generated directly from the measured results |
| `diagnostics.json`, `OBSERVATIONS.md` | Descriptive error analysis and the experiment outcomes |
| `training.csv`, `environment.json` | Actual training sample counts, package versions, and model hash |

`results/interrupted_initial_run/` retains the partially completed original validation attempt. The primary comparison uses the later local-only run throughout. Historical results are a separate 10-image evaluation and should not be compared directly with the 40-image new test as if they used the same examples.

## Reproduce the expanded study

Use Python 3.12. In the extracted project directory, run:

```bash
python -m pip install -r requirements_experiments.txt
python prepare_data.py --include-reserve
python run_experiments.py --stage validation --output-dir results/reproduced --model-dir models/reproduced
python run_experiments.py --stage test --output-dir results/reproduced --model-dir models/reproduced
python analyze_results.py --results-dir results/reproduced
python make_figures.py --results-dir results/reproduced
```

The download uses the exact OpenALPR source commit recorded in `manifest_expanded.json`. It fetches 222 pairs for the full split audit; the 22 reserve images are never trained on or evaluated. The active splits have 120 train, 30 validation, 40 new test, and 10 historical-test images. `refine_split.py` reproduces the label-aware split from the full catalog; the final split is already frozen and included. Original 40-image weights are never replaced by the expanded runner.

The example commands write new results under `results/reproduced`, leaving the submitted measurements untouched. To run again, choose new output and model directories. Inference loads a local packaged ONNX recognizer and disables runtime telemetry. On Linux, to enforce offline inference at the syscall level after dependency installation and data download:

```bash
python offline_guard.py run_experiments.py --stage validation --output-dir results/reproduced --model-dir models/reproduced
python offline_guard.py run_experiments.py --stage test --output-dir results/reproduced --model-dir models/reproduced
```

The reference measurements used this Linux offline runner, CPU only, with two OpenCV and ONNX intra-op threads. Inference time varies by hardware and workload. Use `--skip-photo-examples` when regenerating charts without the underlying images:

```bash
python make_figures.py --skip-photo-examples
```

Each prediction is scored using IoU >= 0.5, exact match of the normalized label, and normalized character similarity (1 - Levenshtein distance / maximum string length). The expected one-plate-per-image protocol reports selected-box localization rate, not detection mAP. Ground-truth-crop OCR separately measures text recognition with the annotated location provided. All model selections use validation results; the new test is never used for model selection.

## Directory guide

- `STUDY_PLAN.md`: experiment protocol, including the pretraining split correction.
- `prepare_data.py`, `refine_split.py`: dataset preparation and audit.
- `run_experiments.py`: staged model training, validation, and test evaluation.
- `offline_guard.py`: optional Linux local-only execution wrapper.
- `analyze_results.py`: descriptive diagnostics from actual per-image predictions.
- `make_figures.py`: reconstruct the figures from measurements.
- `manifest_expanded.json`: pinned final dataset split and source revision.
- `models/experiments/`: fitted expanded model weights.
- `GITHUB_SETUP.md`: how to restore the included Git history and publish to the team's repository.
- `THIRD_PARTY_NOTICES.md`, `OPENALPR_LICENSE.txt`: upstream attribution and dataset license.
