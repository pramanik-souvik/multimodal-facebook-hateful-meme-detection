# Hateful Meme Detection with Vision-Language Models and Fusion Baselines

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Binary classification of memes as hateful or non-hateful on the Facebook Hateful Memes dataset. The repository compares three families of models under the same training loop:

- **Pretrained vision-language models** (CLIP, BLIP, FLAVA, SigLIP, ViLT) with a classification head.
- **Late-fusion baselines** that join a separate image encoder (ViT or the GIT vision tower) and text encoder (BERT or XLM-RoBERTa) by concatenating their [CLS] embeddings.
- **A small vision-language transformer trained from scratch** (patch-embedding image encoder, text encoder and cross-attention).

Every model was also re-run with [CodeCarbon](https://codecarbon.io/) to log energy use and CO₂ emissions.

## Dataset

Facebook Hateful Memes: each record has a meme image, its overlaid text, and a binary label. The notebooks read `data/dataset.jsonl` and images from `data/img/`; records without a label are skipped. That leaves 9,000 labeled memes (5,700 non-hateful, 3,300 hateful), split randomly 80/20 into 7,200 training and 1,800 evaluation samples. The dataset is not redistributed here.

## Models

| Notebook | Model | Pretrained checkpoint(s) |
|---|---|---|
| `finetuning-VLMs/clip.ipynb` | CLIP | `openai/clip-vit-base-patch32` |
| `finetuning-VLMs/blip.ipynb` | BLIP | `Salesforce/blip-itm-base-coco` |
| `finetuning-VLMs/flava.ipynb` | FLAVA | `facebook/flava-full` |
| `finetuning-VLMs/siglip.ipynb` | SigLIP | `google/siglip-base-patch16-224` |
| `finetuning-VLMs/vilt.ipynb` | ViLT | `dandelin/vilt-b32-mlm` |
| `fusion/vit+bert.ipynb` | ViT + BERT | `google/vit-base-patch16-224`, `bert-base-multilingual-uncased` |
| `fusion/vit+roberta.ipynb` | ViT + XLM-R | `google/vit-base-patch16-224`, `xlm-roberta-base` |
| `fusion/git+bert.ipynb` | GIT + BERT | `microsoft/git-base`, `bert-base-uncased` |
| `fusion/git+roberta.ipynb` | GIT + XLM-R | `microsoft/git-base`, `xlm-roberta-base` |
| `customVLM.ipynb` | Custom VLM | none (trained from scratch) |

Default training: 15 epochs, batch size 8 (32 for the GIT fusion models), AdamW (lr 2e-5) with a step schedule. SigLIP and the CLIP CodeCarbon run freeze the backbone and train only the head (lr 1e-3).

## Results

Accuracy and macro-F1 on the 1,800-sample evaluation split, from the classification reports printed in the notebooks. The CodeCarbon runs are separate re-runs, so their scores differ a little from the first runs.

| Model | Acc. | Macro-F1 | Acc. (CodeCarbon run) | Macro-F1 (CodeCarbon run) | Train time (h) | CO₂ (kg)\* |
|---|---:|---:|---:|---:|---:|---:|
| SigLIP | 0.70 | 0.64 | **0.73** | **0.69** | 0.37 | 0.54 |
| BLIP | 0.68 | 0.64 | 0.69 | 0.65 | 1.29 | 2.01 |
| ViT + XLM-R | 0.69 | 0.63 | 0.65 | 0.62 | 1.02 | 1.56 |
| FLAVA | 0.63 | 0.60 | 0.65 | 0.61 | 0.97 | 1.49 |
| GIT + XLM-R | 0.65 | 0.63 | 0.61 | 0.56 | 3.57 | 5.34 |
| ViT + BERT | 0.63 | 0.60 | 0.64 | 0.60 | 7.50 | 11.12 |
| GIT + BERT | 0.64 | 0.60 | 0.62 | 0.59 | 0.99 | 1.50 |
| ViLT | 0.63 | 0.59 | 0.60 | 0.55 | 1.04 | 1.55 |
| CLIP | 0.61 | 0.50 | 0.69 | 0.61 | 0.54 | 0.78 |
| Custom VLM (from scratch) | 0.62 | 0.53 | n/a | n/a | n/a | n/a |

\* Time, energy and emissions come from the CSV files in `emissions/` (one RTX 4070 Ti SUPER, Ryzen 9 7900X, Bangladesh grid). CodeCarbon fell back to a CPU power estimate of 2,040 W, which is far above what this CPU draws, so about 90% of the logged energy is CPU estimate. Treat the absolute CO₂ values as inflated; the ranking between models mostly follows training time.

Hateful-meme detection is hard. Even the best model here (SigLIP with a frozen backbone and a trained head) reaches 0.69 macro-F1, and several models barely beat predicting the majority class (63% non-hateful). The second, larger custom VLM in `customVLM.ipynb` (95M parameters) is unfinished and has no final results.

## Repository structure

```
.
├── finetuning-VLMs/       # CLIP, BLIP, FLAVA, SigLIP, ViLT with a classification head
├── fusion/                # ViT/GIT image encoder + BERT/XLM-R text encoder, late fusion
├── code-carbon/           # The same nine models re-run with CodeCarbon tracking
├── emissions/             # CodeCarbon CSV logs, one per model
├── customVLM.ipynb        # Vision-language transformer trained from scratch (two versions)
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/pramanik-souvik/multimodal-facebook-hateful-meme-detection.git
cd multimodal-facebook-hateful-meme-detection
pip install -r requirements.txt
```

Download the Hateful Memes dataset and arrange it as:

```
data/
├── dataset.jsonl   # one JSON object per line: {"id", "img", "text", "label"}
└── img/            # meme images referenced by "img"
```

Then run any notebook. A CUDA GPU is required for reasonable training times.

## License

Code is released under the [MIT License](LICENSE). The Hateful Memes dataset has its own license terms from Meta and is not included.

## Author

**Souvik Pramanik**, Research Assistant, North South University, Dhaka, Bangladesh. GitHub: [@pramanik-souvik](https://github.com/pramanik-souvik)
