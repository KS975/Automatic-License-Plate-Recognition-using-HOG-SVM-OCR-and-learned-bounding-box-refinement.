# Automatic License Plate Recognition with Learned Candidate Ranking

[Final paper (PDF)](report/ALPR_Research_Summary_Revised.pdf) · [Editable Word paper](report/ALPR_Research_Summary_Revised.docx) · [Open in Google Colab](https://colab.research.google.com/github/KS975/Automatic-License-Plate-Recognition-using-HOG-SVM-OCR-and-learned-bounding-box-refinement./blob/master/ALPR_Results_Viewer.ipynb) · [Download or preview the notebook](ALPR_Results_Viewer.ipynb) · [Pinned dataset](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/us)

**Start with the paper for the four-page study and the fifth-page team contributions.** To reproduce its tables, open the notebook and choose **Runtime → Run all**. The review works in a new Colab runtime using included saved measurements (no training or model installation). When run from the project, it reads the repository files directly. The optional final demo runs actual image-to-text inference on the Figure 2 development photo using the V3 model and the pinned dependencies. It is separate from reproducing the final test metrics.

## Combined results

| Pipeline | Development exact (30 photos) | Independent exact (15 photos) | Independent localized (15 photos) |
|---|---:|---:|---:|
| V1 manual ranking | 14/30 | 3/15 | 13/15 |
| V2 learned ranking, original crops | 19/30 | 1/15 | 8/15 |
| V3 learned ranking, refined crops | 24/30 | 6/15 | 13/15 |

The seven-leaf boosted model remained selected after testing three ranker families and 15 settings. On the final photographs, it recovered three exact reads that V1 missed without losing any V1 exact reads. Seven of its nine failures were correctly located but misread; two missed the box. The small independent result is a still-image benchmark, not a video speed or general-purpose accuracy claim.

- **Why the counts differ:** Table 1 of the paper and Section 1 of the notebook account for all 222 distinct source images, including the pilot and seven excluded reserve images.
- **What the model does:** Figures 1–2 and the section immediately after the dataset description explain the six stages and illustrate the difference between a good-looking score and a complete plate read.
- **Evidence:** [Per-image final predictions](results/model_exploration/fresh_test_predictions.csv), [complete model grid](results/model_exploration/validation_grid.csv), [unsuccessful earlier trials](results/experiments/OBSERVATIONS.md), [experiment protocol](README_FINAL_EVALUATION.md) and [final revision record](results/final_submission_progress.md).
- **AI disclosure, references and team contributions:** pages 4–5 of the paper.

## Research history and previous versions

**Professor-feedback supplement (November 30, 2026):** [Three-model exploration, hyperparameters, workflow diagram and fresh test](README_FINAL_EVALUATION.md). Fifteen ranking configurations were compared on the same development data. The existing V3 histogram-boosted ranker remained selected (24/30 validation exact matches). On 15 untouched, label-disjoint reserve images, the locked model recognized 6/15 plates and localized 13/15; the original manual-ranking baseline recognized 3/15. The full replay matched all 30 saved validation predictions. See the [updated results notebook](ALPR_Results_Viewer.ipynb), [full experiment grid](results/model_exploration/validation_grid.csv), [fresh-test results](results/model_exploration/fresh_test_comparison.json), and [revised research summary](report/ALPR_Research_Summary_Revised.pdf). Run `predict_final.py` for the selected pipeline. Earlier experiments remain available below.

**V3 box refinement:** [Measured validation results and usage](README_BOX_REFINEMENT.md). The learned box-correction and candidate-ranking pipeline achieves 24/30 exact matches versus the V2 19/30, and 29/30 correct localizations on the same development images.

**Accuracy optimization update:** [Learned candidate ranker results and usage](README_OPTIMIZATION.md). The selected ranker raises validation exact matches from 14/30 to 19/30. The original proposal and expanded study remain in this repository.

**November 29, 2026 revision:** the expanded benchmark and all measured results are now available in [README_RESEARCH.md](README_RESEARCH.md). Start with [the executed results notebook](ALPR_Results_Viewer.ipynb), [experiment summary](results/experiments/OBSERVATIONS.md), [all measured runs](results/experiments/summary.csv), and [the progress log](results/experiments/progress_log.md). The expanded run compares the original 40-image model and the validation-selected 120-image model on the same 40 new images; the expanded model performs worse on this held-out set. Both are retained.

For new experiments, follow the reproduction commands in `README_RESEARCH.md`, which use separate output/model directories. `GITHUB_SETUP.md` explains how to restore and publish the included Git history. The following section preserves the original proposal instructions and historical results. Running the legacy `alpr.py train`/`evaluate` commands directly may overwrite the original model and historical result files.

## Original proposal baseline

This is a small, CPU-only **working prototype** for the intermediate project proposal. Given a still image, it locates one likely US license plate and reads its characters. The idea comes from NVIDIA's [license plate detection and recognition article](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/), but the implementation here is different: **HOG + a linear support vector machine (SVM)** for plate detection and a **pretrained RapidOCR recognizer** for text. It does not use NVIDIA TAO, the NVIDIA pretrained plate models, DeepStream, vehicle detection, or video streaming.

## Run it

Python 3.10+ is recommended. Internet access is needed on first install and when downloading the dataset. Run the commands from this folder. For Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe alpr.py download
.\.venv\Scripts\python.exe alpr.py train
.\.venv\Scripts\python.exe alpr.py evaluate --split validation
.\.venv\Scripts\python.exe alpr.py evaluate --split test
.\.venv\Scripts\python.exe alpr.py predict data/openalpr_us/wts-lg-000139.jpg --output results/my_prediction.jpg
```

For macOS/Linux, create the environment using `python3 -m venv .venv`, install with `.venv/bin/python -m pip install -r requirements.txt`, and run each `alpr.py` command with `.venv/bin/python`.

The downloaded data goes into `data/openalpr_us/`. A trained detector created in our experiment is included at `models/plate_hog_svm.npz`, so `train` can be skipped when you only want to try `predict` after downloading images.

`predict` can also read a path to a JPG or PNG image of your own. It prints the predicted bounding box and text, then saves an annotated image. The code currently assumes that one dominant plate should be reported per image.

## Experiment

The fixed `manifest.json` identifies **60 labeled images** from the US portion of the [OpenALPR benchmark](https://github.com/openalpr/benchmarks/tree/master/endtoend/us): 40 training, 10 validation, and 10 held-out test images, with no image shared between splits. The `download` command retrieves these images and their bounding-box/text annotations from the public repository. The benchmark repository is [AGPL-3.0 licensed](https://github.com/openalpr/benchmarks/blob/master/LICENSE); the two included annotated examples are modified versions of its images. See `THIRD_PARTY_NOTICES.md` and `OPENALPR_LICENSE.txt`.

The plate detector learns from 120 positive crops (three margins around the annotated plate per training image) and 480 negative crops. The recognizer is a **pretrained RapidOCR model**; we did not train or fine-tune OCR. For each image, the detector proposes candidate boxes, OCR reads the candidates, and a simple score selects one. The score is a hand-written heuristic; the confidence values are not calibrated probabilities.

| Split | Images | Plate detection, IoU ≥ 0.5 | Exact plate text with IoU ≥ 0.5 | Mean normalized text similarity |
| --- | ---: | ---: | ---: | ---: |
| Validation | 10 | 8/10 (80%) | 5/10 (50%) | 0.7881 |
| Held-out test | 10 | 8/10 (80%) | 3/10 (30%) | 0.6309 |

IoU is intersection-over-union between our plate box and the annotated box. Exact-match accuracy counts a success only when **both** IoU ≥ 0.5 and the cleaned text (letters and digits only, uppercase) agrees with the annotation. Mean normalized text similarity is `1 - edit_distance(predicted, actual) / max(lengths)`, averaged over all images. Timing from this run was about 0.19 seconds per test image for detector + OCR inference on this machine, excluding model startup and reading the image; this is **not a real-time video benchmark**. The experiment is small and exploratory, so these numbers are not estimates of general performance.

Detailed individual predictions and aggregate metrics are in `results/*_predictions.csv` and `results/*_metrics.json`. For a concrete success, the test image `wts-lg-000139.jpg` is read as `1268205`. A failure example is `wts-lg-000136.jpg`: the model chooses a nearby “ONLY” sign instead of the plate `CYZ5139`. Two annotated images in `results/` show these boxes visually; `evaluate` generates additional examples.

## Project files

- `alpr.py`: downloader, training, image prediction, and evaluation.
- `manifest.json`: fixed dataset split.
- `models/plate_hog_svm.npz`: model weights from the current run.
- `results/`: real validation/test output from this run.
- `PROJECT_STATUS.md`: completed work and next steps for the team.
- `PROPOSAL_TEXT.md`: optional English material for the proposal, describing the actual implementation.

## Sources

- NVIDIA, [Creating a Real-Time License Plate Detection and Recognition App](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/) — project inspiration and possible future implementation direction.
- OpenALPR, [benchmark US images and annotations](https://github.com/openalpr/benchmarks/tree/master/endtoend/us) — data, licensed [AGPL-3.0](https://github.com/openalpr/benchmarks/blob/master/LICENSE).
- [RapidOCR](https://github.com/RapidAI/RapidOCR) — pretrained character recognizer used in this prototype.
