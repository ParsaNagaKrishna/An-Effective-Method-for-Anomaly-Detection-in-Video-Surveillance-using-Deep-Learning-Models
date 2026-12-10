# An Effective Method for Anomaly Detection in Video Surveillance Using Hybrid Deep Learning Models

This repository contains a two-stage video-anomaly-detection research pipeline built around frame-level ResNet-50 features and a temporal BiLSTM-attention classifier. It uses the UCF-Crime dataset and currently provides the pipeline as two Kaggle-oriented Jupyter notebooks: feature extraction followed by model training, evaluation, and export.

> **Scope:** This repository contains notebooks, not a packaged application. It does not currently include a live-camera or end-to-end raw-video inference service. The classifier expects precomputed clip features from the first notebook.

## Project at a glance

The aim is to classify a short video clip as **Normal** or **Anomaly** while retaining temporal information that would be lost by treating frames independently.

1. Read the extracted UCF-Crime frames and assemble temporally ordered, contiguous clips.
2. Encode each frame with a frozen ImageNet-pretrained ResNet-50 and save a 3,072-dimensional feature vector per frame.
3. Train a temporal model on those feature sequences, selecting the decision threshold using validation data.
4. Evaluate across five random seeds and save metrics, plots, and a model checkpoint.

The feature-extraction notebook excludes the `Arrest` and `Shoplifting` categories. `NormalVideos` is the normal class; the other included categories are combined as anomalies.

## Repository contents

| File | Purpose |
| --- | --- |
| [`feature-extraction-resnet50 .ipynb`](./feature-extraction-resnet50%20.ipynb) | Stage 1: sample clips, extract ResNet-50 features, and save arrays and metadata. The filename includes a space before `.ipynb`. |
| [`train-evaluation.ipynb`](./train-evaluation.ipynb) | Stage 2 (v4): perform a video-group-aware split, train the proposed model, evaluate it, and export reports and checkpoints. |

Run the notebooks in order. The feature notebook's output directory must be available to the training notebook as its feature input.

## Method

### Stage 1: clip preparation and feature extraction

The feature notebook expects the Kaggle dataset `odins0n/ucf-crime-dataset`, with extracted image frames arranged by split, class, and video. Filenames contain a video identifier and frame number; the notebook sorts frames numerically within each video before sampling.

The current configuration uses:

- **32 consecutive frames per clip**, with a sliding-window stride of 16 frames (50% overlap).
- A limit of **six clips per video** so long videos do not dominate the sample count.
- Balanced normal/anomaly clip counts.
- ResNet-50 with `IMAGENET1K_V2` weights, frozen in evaluation mode.
- The global-average-pooled outputs from ResNet-50 `layer3` (1,024 values) and `layer4` (2,048 values), concatenated into a **3,072-value vector per frame**.

Each clip therefore has shape `(32, 3072)`. The Stage 1 notebook saves files under `/kaggle/working/features`:

- `X_train.npy`, `y_train.npy`, `X_test.npy`, `y_test.npy`
- `groups_train.npy`, `groups_test.npy` (video IDs, used to prevent video leakage)
- `classes_train.npy`, `classes_test.npy`, and `meta.json`

In the recorded run, this produced 7,780 training clips and 1,220 test clips, with a balanced test set. Feature arrays are large: the example run's training features were about 3.0 GB and test features about 480 MB. Allow sufficient disk space and memory.

### Stage 2: temporal classifier

The training notebook reads the saved feature arrays and keeps clips from the same video together. It splits the training videos separately within the normal and anomaly classes, so the validation set has no video overlap with training and its class ratio is close to the test set. Feature normalization statistics are computed from the training split only.

The proposed architecture is:

```text
Per-frame features: (batch, 32, 3072)
  concatenate features with temporal differences
  linear projection -> LayerNorm -> GELU -> dropout
  2-layer bidirectional LSTM
  4-head self-attention with residual connection and normalization
  additive temporal-attention pooling
  classification head -> Normal / Anomaly logits
```

Training uses train-only sequence augmentation (temporal crops, frame dropout, Gaussian feature noise, and mixup), label smoothing, AdamW-style weight decay, learning-rate warmup and cosine scheduling, and early stopping/checkpoint selection based on validation PR-AUC. It trains five seeds: `42`, `1337`, `2024`, `7`, and `2718`. Test-time augmentation averages predictions for the original and time-reversed clip. The classification threshold is selected on validation data, not tuned on the test set.

## Running the notebooks

The notebooks were authored for Kaggle and use Kaggle paths and datasets. A GPU is recommended, especially for Stage 1; runtime and memory requirements depend on the dataset and hardware.

1. Open the repository notebooks in Kaggle (or download them and run them in a compatible Jupyter environment).
2. Attach the `odins0n/ucf-crime-dataset` dataset to the Stage 1 notebook. Confirm its mounted path matches `CFG["ROOT"]` near the top of that notebook.
3. Run **all cells** in `feature-extraction-resnet50 .ipynb`. Confirm the `features` directory contains the arrays listed above.
4. Make the Stage 1 output available to `train-evaluation.ipynb` (for example, publish/attach it as a Kaggle notebook output). Update `CFG["FEAT_DIR"]` near the top of Stage 2 if the mounted path differs. The notebook also checks `/kaggle/working/features` and `./features` as fallbacks.
5. Run all cells in `train-evaluation.ipynb`. The exact runtime depends on hardware; it trains five models and evaluates each on the held-out test set.

Required Python packages are imported by the notebooks and include PyTorch, torchvision, NumPy, Pillow, tqdm, scikit-learn, SciPy, pandas, Matplotlib, and seaborn. The notebooks do not currently pin package versions or provide a standalone dependency/environment file; use a compatible Kaggle image or install compatible versions in your own environment.

## Results

The checked-in Stage 2 notebook contains outputs from a recorded run. Across five seeds, the reported mean ± standard deviation was:

| Metric | Mean ± standard deviation |
| --- | ---: |
| Accuracy | 0.8223 ± 0.0129 |
| Precision | 0.8025 ± 0.0351 |
| Recall | 0.8590 ± 0.0317 |
| F1 | 0.8287 ± 0.0065 |
| ROC-AUC | 0.9074 ± 0.0058 |
| PR-AUC | 0.9121 ± 0.0063 |
| Equal error rate (EER) | 0.1639 ± 0.0066 |

The notebook also reports a detailed test classification report for the **best-validation seed**: accuracy 0.8328, ROC-AUC 0.9118, PR-AUC 0.9114, and EER 0.1590 at a validation-selected threshold of 0.394. These are two different summaries, not contradictory estimates. Results can vary with data, package versions, hardware, and reruns.

The comparison table in the notebook includes baseline values stored in `BASELINE_REF`; these are reference numbers embedded in the notebook, not models retrained by the current v4 workflow. Consult the cited sources and reproduce baselines independently before making comparative claims.

## Generated outputs

Stage 2 writes results to `/kaggle/working` (or `CFG["OUT_DIR"]`):

- `results_per_seed_v4.csv`, `results_summary_v4.csv`, `comparison_v4.csv`
- LaTeX summary/comparison tables and metric/training/attention figures
- `resnet_bilstm_attention_v4.pt` — checkpoint with model configuration, weights, feature-normalization statistics, sequence length, and validation-selected threshold
- `resnet_bilstm_attention_v4_scripted.pt` — TorchScript export

The notebook defines a `VADPredictor` helper that loads the `.pt` checkpoint and scores input **features of shape `(32, 3072)`**, returning an anomaly probability, label, threshold, and temporal attention weights. This is feature-level inference; frame decoding, clip sampling, and ResNet feature extraction still need to be provided by the caller. The helper is defined in the notebook and is not currently shipped as an importable Python package.

## Reproducibility and limitations

- Random seeds are set for the five Stage 2 runs, but exact reproducibility across environments is not guaranteed.
- The dataset is not included in this repository. Obtain it from Kaggle and follow its access and licensing terms.
- Stage 1 generates very large intermediate arrays; check available storage before running it.
- The model and threshold are trained for this dataset and preprocessing pipeline. Do not assume they generalize to other cameras, settings, or anomaly definitions without evaluation.
- Surveillance datasets and predictions can involve sensitive personal data. Use the dataset and any resulting predictions only with appropriate authorization, privacy safeguards, and human oversight.
- This project is research code, not a validated safety or security system.

## Citation

No complete bibliographic citation is currently provided in the repository. If you use this work, cite the source project and the UCF-Crime dataset according to their respective publication and usage requirements; add the relevant paper citation here when available.
