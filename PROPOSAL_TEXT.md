# Optional proposal text (edit to match your team's actual work)

## Abstract

Automatic license plate recognition converts a vehicle image into a plate location and a sequence of characters. The NVIDIA article *Creating a Real-Time License Plate Detection and Recognition App* presents a three-stage approach: vehicle detection, license plate detection, and character recognition, with TAO Toolkit models deployed through DeepStream for video analytics. Our intermediate project implements a smaller Python prototype on still images. It uses a trained HOG/SVM plate detector and a pretrained OCR recognizer to test the basic detect-and-read workflow. On a 10-image held-out subset of OpenALPR US images, this preliminary system correctly localized 8 plates and produced 3 exact, correctly localized plate transcriptions. These results establish a working baseline while showing the need for better candidate selection and a larger evaluation before the final project.

## Methodology Used

**Dataset.** We selected 60 annotated US license plate photographs from the public OpenALPR benchmark and recorded the exact image IDs in a fixed manifest. Each annotation provides the plate bounding box and its character string. Images were divided without overlap into 40 training, 10 validation, and 10 held-out test images. We normalize evaluation strings to uppercase alphanumeric characters.

**Models and pipeline.** A histogram-of-oriented-gradients (HOG) descriptor represents each plate-sized image patch. A linear support vector machine (SVM) was trained using 120 positive patches, formed by three crops around each annotated training plate, and 480 negative patches from other parts of the training images. At inference, the detector searches multiple positions and scales and proposes candidate regions. Each candidate is read by a pretrained RapidOCR recognizer. A simple heuristic combining the detector score, OCR score, and plausible text length selects one candidate to report. The OCR model was used as provided; it was not trained on our 40 images. This baseline does not implement the article's NVIDIA TAO/DeepStream models.

**Experimental design.** We measured plate localization with intersection-over-union (IoU) against the annotated box, counting a correct detection at IoU ≥ 0.5. We also measured the proportion of images with both a correctly localized box and an exact plate-string match, plus a normalized edit-distance similarity for partial OCR matches. We checked the 10-image validation split and then reported performance on the separate 10-image test split. Test measurements were 8/10 localization successes, 3/10 end-to-end exact matches, and 0.6309 mean normalized character similarity. This small evaluation is exploratory; deployment and video frame-rate measurements are future work.

## Notes for the teammate writing Results

The actual run produced the values below. Please discuss both the success and failure cases and avoid claiming NVIDIA model or video results as our own. Files with every prediction and metric are under `results/`.

| Split | Localization (IoU ≥ 0.5) | Correctly localized exact plate | Mean normalized character similarity |
| --- | ---: | ---: | ---: |
| Validation (10 images) | 8/10 | 5/10 | 0.7881 |
| Held-out test (10 images) | 8/10 | 3/10 | 0.6309 |

The `wts-lg-000139.jpg` prediction matched `1268205`. In `wts-lg-000136.jpg`, the system selected a sign reading `ONLY` and missed the annotated plate `CYZ5139`. The errors demonstrate that locating a high-text-contrast region does not necessarily locate a license plate.

## Contribution page reminder

List the actual contribution of each named teammate after they complete their portions. Do not infer or invent contributions from the current code or proposal draft.
