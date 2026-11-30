# Project status — Python ALPR prototype

## Completed and verified

- Built a CPU-only Python program that reads a still image, detects one likely plate, runs OCR on candidate regions, and saves an annotated image.
- Chose 60 labeled US plate images from the public OpenALPR benchmark and recorded a fixed, non-overlapping 40/10/10 train/validation/test split in `manifest.json`.
- Trained a small HOG + linear SVM plate detector on 40 training images; used a pretrained RapidOCR model for character recognition.
- Ran and saved evaluations on the 10 validation and 10 held-out test images. The held-out test gave 8/10 plate detections at IoU ≥ 0.5 and 3/10 complete, correctly localized plate texts. Detailed results are in `results/`.
- Verified both a correctly read plate and a failure in which a road sign was mistaken for the plate. This is a useful target for improvement.

## Planned / not yet completed

- Improve the plate detector and candidate selection, ideally with vehicle detection or a stronger pretrained plate model; measure on a larger, more diverse dataset.
- Test OCR robustness on blur, glare, camera angle, and low resolution, and consider domain-specific OCR fine-tuning.
- Add video input, frame processing, tracking, and a real timing benchmark, if required for the final project.
- Evaluate whether NVIDIA TAO/DeepStream and suitable GPU hardware can be used for the final real-time implementation. No TAO training or DeepStream deployment has been performed in this prototype.
- Integrate teammates' introduction, results discussion, and contribution page in the four-page proposal. Team contributions must reflect each person's actual work.

## Scope of current results

The detector uses 40 labeled training images, the OCR weights are pretrained, and the reported test set contains only 10 images. The results show that the full Python pipeline runs, and also make its present limitations clear. Do not present these small-sample numbers as the article's NVIDIA model results or as proven real-time performance.
