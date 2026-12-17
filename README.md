# FLYING SPAGHETTI: Galaxy Morphology Classification with ConvNeXt Ensembles

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-ConvNeXt-FFD21E)
![Kaggle](https://img.shields.io/badge/Kaggle-public%20LB%200.8716-20BEFF?logo=kaggle&logoColor=white)

Solution developed by a team of four students for the image classification challenge of the
*Artificial Neural Networks and Deep Learning* course (Politecnico di Milano, A.Y. 2026/27),
run as a private Kaggle competition.

The task is to classify 256 × 256 RGB telescope images of galaxies into 10 morphology classes,
scored with the weighted F1. The final submission is a weighted ensemble of six ConvNeXt-Large
networks, fine-tuned from ImageNet weights and organized into two components, and reaches a
weighted F1 of **0.8716** on the public leaderboard.

<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_selection_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_selection_light.png">
    <img src="assets/model_selection_light.png" alt="Backbone selection" width="95%">
  </picture>
</p>

<p align="center">
  <em>Backbone selection: validation F1 of three families (left), of the four ConvNeXt sizes<br>
  with their training time (centre), and F1 gained per 10 extra minutes of training (right).</em>
</p>

<br>

## My contribution

I developed and evaluated the final ConvNeXt-Large ensemble (E05), from the choice of the
backbone size to the training recipe and the weights of the blend, tested the test-time
augmentation strategies and carried out the error analysis.

## Results

| Experiment | Idea | Offline F1 | Public LB |
|---|---|---|---|
| E01 | ConvNeXt-Base baseline | 0.853 ± 0.012 | 0.8617 |
| E02 | EfficientNetV2-S, grayscale with per-image normalization | 0.802 ± 0.010 | 0.8242 |
| E03 | ConvNeXt-Base + EfficientNetV2-S ensemble | 0.8454 | 0.8584 |
| E04 | Self-distillation on the test set | 0.866 ± 0.013 | 0.8692 |
| **E05** | **Ensemble of two ConvNeXt-Large (60/40)** | — | **0.8716** |

The full description of the experiments, with figures, is in the [report](Galaxy_Morphology_Classification_Report.pdf).

## Final model (E05)

- **Backbone:** `convnext_large.fb_in22k_ft_in1k` from `timm` (196M parameters), fully fine-tuned, new 10-class head.
- **Data:** the 3,996 images of the training set left after removing 332 corrupted outliers; 5-fold stratified split.
- **Training:** AdamW (lr 2e-4, weight decay 1e-2), cosine annealing to 1e-6, batch 32 in micro-batches of 4, mixed precision.
- **Regularization:** Mixup and CutMix (35% each), label smoothing 0.08, dropout and stochastic depth 0.25, EMA of the weights (0.995), strong geometric and photometric augmentation with brightness skewed towards darker images.
- **Model selection:** each model keeps the epoch with the best validation weighted F1.
- **Ensemble:** A, the mean of five fold models trained for 50 epochs (60%), and B, a single model trained for 30 epochs on fold 1 (40%); test predictions averaged over ten rotations.

## Repository

```
Galaxy_Morphology_Classification_Report.pdf   report (4 pages)
assets/                                       figures used in this README
notebooks/
  E05_ConvNeXt-Large_Ensemble.ipynb          final model: training, ensemble, figures
report_source/                                LaTeX source and figures of the report
```

## Running the notebook

The notebook is written for Kaggle and needs a GPU and Internet access (to download the ImageNet
weights). It expects the competition data with the cleaned training set (`train_clean.csv` and
`train_clean/`) next to `test/` and `sample_submission.csv`. A full run trains six ConvNeXt-Large
models, about 10 hours on a single GPU.

The competition data is not included: it belongs to a private course competition.
