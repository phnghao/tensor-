# Data and Model Provenance

## Model

- Model ID: google/bert_uncased_L-2_H-128_A-2
- Revision: 30b0a37ccaaa32f332884b96992754e246e48c5f
- Architecture: BERT-Tiny
- Task: SST-2 binary sequence classification
- Number of labels: 2
- License: Apache-2.0
- Source: https://huggingface.co/google/bert_uncased_L-2_H-128_A-2
- Fine-tuning source: SST-2 training split
- Fine-tuning epochs: 3
- Learning rate: 5e-05
- Weight decay: 0.01
- Seed: 42

## Dataset

- Repository: nyu-mll/glue
- Configuration: sst2
- Revision: bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c
- Training split: train
- Validation split: validation
- Validation samples: 872
- Labels: 0 = Negative, 1 = Positive
- Dataset license metadata: other
- Licensing information:
  https://huggingface.co/datasets/nyu-mll/glue

## Validation Results

- Accuracy: 0.8245412707328796
- Positive F1: 0.8239355581127733
- Loss: 0.4510718570389879

## Environment

- Python: 3.12.16
- PyTorch: 2.15.0+cpu
- Transformers: 5.27.1
- Datasets: 5.2.0

## Integrity

All frozen files are recorded with SHA-256
checksums in MANIFEST.json.
