# When Does Denoising Help Face Verification? A Controlled Study Under Mixed Noise and Resolution Loss

Code, notebooks and run logs accompanying the article of the same title (under review; the DOI of this archive is given in the article's Data availability statement).

Authors: Lionel Landry Sop Deffo, Aline Zebaze Tsague, Ryane Joy Gamuah Padjinou, Elie Tagne Fute (University of Buea / University of Dschang, Cameroon).

## What this repository contains

| Path | Content |
|---|---|
| `notebooks/image-denoised_v19.ipynb` | The complete pipeline (cells 1-20), as run on Kaggle in "Save & Run All" mode. |
| `code/kaggle_cells/` | The cells added after the v16 pipeline, as plain `.py` (cost, external benchmarks, native-224 denoisers, noise decomposition, validation-tuned classical grid, ArcFace, seed study). |
| `logs/` | Full console logs of the runs reported in the article (v17 cost and external benchmarks; v18 native 224 px, grid, noise decomposition, external; v19 training seeds). |
| `results/summary_all_results.json` | Every number reported in the article (AUC, intervals, paired contrasts, grid, noise decomposition, external benchmarks, seed study), parsed from the logs. |
| `code/analysis/` | `parse_logs.py` (logs to JSON) and `make_figs.py` (JSON to figures). Run both from this folder to regenerate `results/` and `figures/`. |
| `figures/` | Figures 1-6 of the article (PNG). |

Model weights (`*.pth`) and per-pair similarity files (`*.npz`) are not stored in Git. They are archived in a separate Zenodo record (denoiser checkpoints), linked from the Zenodo record of this repository.

## Study design in brief

- Frozen, independently trained recognizers: FaceNet InceptionResnetV1 (VGGFace2 and CASIA-WebFace weights, `facenet-pytorch`) and ArcFace IResNet-100 (`glintr100.onnx`, InsightFace).
- Denoisers trained on CelebA only (64 px versions: DnCNN, NAFNet, Restormer, a multi-branch residual network, a conditional GAN, pix2pix; native 224 px versions: DnCNN and NAFNet, 3 training seeds each).
- Noise: mixed Gaussian + salt-and-pepper + stripe; held-out noises (speckle, Poisson, JPEG, strong Gaussian).
- Evaluation: LFW (6000 pairs) and CFP-FP, AgeDB-30, CPLFW and TALFW (the four external sets reported in the article; the notebook also computes CALFW, CFP-FF and SLLFW, which are not reported). AUC with DeLong intervals, paired DeLong tests, identity-cluster bootstrap on LFW, Holm correction.
- Classical baseline (median filter and grid) tuned on a VGGFace2 validation split with identities disjoint from LFW.

## Reproducing the results (Kaggle)

1. Create a Kaggle notebook (GPU T4, Internet on) from `notebooks/image-denoised_v19.ipynb`.
2. Attach these datasets: CelebA (`jessicali9530/celeba-dataset`), LFW (`jessicali9530/lfw-dataset`), VGGFace2 (a Kaggle copy with `train/` and `val/` folders), an InsightFace models dataset that contains `glintr100.onnx`, a dataset with the `*.bin` benchmark files (`agedb_30`, `cfp_fp`, `cplfw`, `talfw`, plus `lfw`; InsightFace data pack), and the checkpoints dataset archived on Zenodo.
3. Run "Save & Run All". Every block is isolated: a failure in one block does not stop the next. Training and evaluation resume from checkpoints found in attached datasets.
4. Approximate costs on a T4: native-224 training about 40 min (DnCNN) and 75-90 min (NAFNet) per seed; main evaluation about 20 min; noise decomposition about 2.5 h; external benchmarks about 2 h; seed study about 2 h of evaluation.

Notes: cell 18 (v18 execution) is guarded by `RUN_V18 = False` in the v19 notebook, and cell 16 by `RUN_V17_EXTRAS = False`, because their results are already in `results/` and `logs/`.

## Data and licences

The benchmark datasets (LFW, CelebA, VGGFace2, CASIA-WebFace, CFP, AgeDB, CPLFW, TALFW) are **not redistributed** here; obtain them from their original sources and respect their licences (research use). The code is released under the MIT licence (see `LICENSE`).

## Ethics

Only publicly available face datasets were used, for non-commercial research on recognizer robustness. No new face images were collected. The method is not intended for surveillance or identification of individuals without consent.

## Generative AI disclosure

Generative AI (Claude, Anthropic) assisted with writing and debugging code and with drafting and editing the article. The authors ran all experiments and take full responsibility for the code, results and text.

## Citation

See `CITATION.cff`.
