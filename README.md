# LangSwitch

Token-level language identification for Kazakh-Russian-English code-switching, and intent classification for customer-support messages.

University project for the course "Intro to NLP" (KBTU). No large generative language models are used: all models are small encoder models (XLM-RoBERTa, mBERT) fine-tuned by us.

## Links

- GitHub repository: https://github.com/AknurTolymbek/LangSwitchNLP
- Kaggle notebook (full code, training logs and results): KAGGLE_NOTEBOOK_LINK
- Kaggle dataset: https://www.kaggle.com/datasets/aknurtolymbek/nlp-project
- Hugging Face (trained models and the deployed demo): https://huggingface.co/AknURRR

The notebook with the full code and results lives on Kaggle, and the models and the demo are deployed on Hugging Face. The models are large, so they are not stored in this repository.

## What the project does

1. **Token-level language ID.** Every word of a message gets one of 7 tags:

| Tag | Meaning |
|---|---|
| kz | Kazakh |
| ru | Russian |
| mixed_ru-kz | Russian stem with a Kazakh suffix (for example "банкке") |
| en | English |
| ambig | ambiguous (word valid in several languages, names, brands) |
| other | other languages |
| univ | numbers, punctuation, symbols, URLs |

2. **Intent classification** of support-chat messages (11 intents), done by a separate sentence-level model (version 2 of the notebook).

Kazakh and Russian written in Latin letters are handled by transliteration augmentation and two small rules, so a Kazakh word typed in Latin letters is still recognised as Kazakh.

## What is new in the latest version (v3)

- The original KazRusCSW corpus has very few examples of the rare classes. We added data on top of it (annotated chat messages with real English, plus synthetic mixed_ru-kz examples) and retrained the token models.
- The model understands Kazakh written in Latin letters.
- Two separate test sets, class-wise results and an ablation of the synthetic data.

## Data

- Original code-switching corpus (KazRusCSW) with token tags.
- Support-chat messages scraped from Google Play reviews of Kazakhstani apps (Kazakh and Russian), manually annotated.
- A random held-out sample of chat messages used only for testing.
- Synthetic mixed_ru-kz words for the rare class.

The merged table is token_dataset_merged_with_synthetic.csv (about 112 thousand token rows). See docs/documentation.md for splits and cleaning.

## Models

| Model | Role |
|---|---|
| FacebookAI/xlm-roberta-base | baseline and improved baseline |
| liminovna/KazRusCSW-mbert (3 seeds) | main expert models, voting ensemble |
| KazRusCSW-mbert, 5 seeds | intent classifier, probability averaging (version 2) |

The expert ensemble also uses domain heuristics (telecom words) and two Latin-script rules.

## Results (version 3, token level)

Two test sets that were never used for training or model selection.

| Model | Corpus test accuracy | Corpus test macro F1 | Held-out chats accuracy |
|---|---|---|---|
| XLM-R baseline | 96.05% | 81.43% | 83.76% |
| XLM-R improved | 95.66% | 80.06% | 84.18% |
| mBERT expert ensemble | 96.34% | 77.82% | 86.97% |

Macro F1 on held-out chats: about 60% for the expert (classes that occur in the test set).

Per class, held-out chats, expert ensemble: en F1 0.92, ru 0.91, univ 0.99, kz 0.56, ambig 0.16, mixed_ru-kz 0.06.

![F1 per class](figures/per_class_f1.png)

![Training curves](figures/training_curves_experts.png)

Intent classification (version 2, 11 intents, 443 test messages): ensemble of 5 models, accuracy 72.46%, macro F1 70.36%.

![Intent results](figures/intent_results.png)

Notes:

- The test sets contain only 15 (corpus) and 31 (chats) mixed_ru-kz tokens, so the numbers for this class are noisy.
- Synthetic data gave no clear gain in the ablation (one seed, differences within noise).
- univ is very easy and raises accuracy, so macro F1 is the more honest number.
- Version 2 numbers are not comparable: different tests and a different class set.

## How to run

1. Open the Kaggle notebook, attach the dataset, turn on GPU and Internet.
2. Add the secret HF_TOKEN (the mBERT checkpoint is gated).
3. Save & Run All.

Local run: install requirements.txt and run the notebook cells from top to bottom with a GPU.

Switches in the configuration cell: USE_SYNTHETIC, SYNTH_MAX, RUN_ABLATION, RUN_INTENTS.

## Repository content

- README.md - this file
- figures/ - result and training-curve plots
- docs/documentation.md - detailed description of data, method, evaluation and limits
- requirements.txt - Python packages
- app.py - Gradio demo used in the Hugging Face Space

## Team

- Tleukulova Aruzhan - language identification
- Tolymbek Aknur - intent classification and deployment

Instructor: Salimzhanov Abylay.
