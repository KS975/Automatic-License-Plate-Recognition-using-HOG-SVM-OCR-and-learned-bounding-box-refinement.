# Third-party notices

The annotated JPG examples `results/test_example_1.jpg` and `results/test_example_2.jpg` are modified versions of photographs from the [OpenALPR benchmarks US set](https://github.com/openalpr/benchmarks/tree/master/endtoend/us), respectively `wts-lg-000139.jpg` and `wts-lg-000136.jpg`. We added green prediction boxes and labels. The original repository states that it is licensed under AGPL-3.0; its license text is reproduced in `OPENALPR_LICENSE.txt`. Source: https://github.com/openalpr/benchmarks .

The program uses a pretrained recognizer distributed by [RapidOCR](https://github.com/RapidAI/RapidOCR), installed separately through `requirements.txt`. The recognizer weights are not bundled in this archive.

The [NVIDIA article](https://developer.nvidia.com/blog/creating-a-real-time-license-plate-detection-and-recognition-app/) is a conceptual reference. NVIDIA model weights, training scripts, and DeepStream code are not included or used here.

The expanded experiment's `results/experiments/figures/05_test_examples.png` contains annotated versions of public OpenALPR benchmark photographs. The exact source filenames and pinned repository revision appear in `results/experiments/figures/PHOTO_SOURCES.txt`. The original AGPL-3.0 license applies to the source material. No raw dataset is packaged.

The feedback experiment's `results/model_exploration/figures/02_pipeline_example.png` illustrates the development image `wts-lg-000165.jpg` with crops and boxes from the measured pipeline. Source: [OpenALPR US benchmark at commit 9790ed2](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/us). This figure is also included in the research summary and results notebook; see the adjacent `PHOTO_SOURCES.txt` and the original `OPENALPR_LICENSE.txt`. Raw benchmark files are still intentionally excluded from the update.
