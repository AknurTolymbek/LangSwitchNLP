# LangSwitch

**Token-level language identification and intent classification for multilingual and code-switched text in Kazakhstan (Kazakh, Russian, English).**

University project for the course "Introduction to NLP" (KBTU, 2025-2026). No large generative language model is used anywhere in the project, neither for annotation nor for prediction: all models are encoder-only Transformers (XLM-RoBERTa, mBERT) fine-tuned on our data.

## Links

- GitHub repository: https://github.com/AknurTolymbek/LangSwitchNLP
- Kaggle notebook (full code, training logs and results): KAGGLE_NOTEBOOK_LINK
- Kaggle dataset: https://www.kaggle.com/datasets/aknurtolymbek/nlp-project
- Hugging Face (trained models and the deployed demo): https://huggingface.co/AknURRR

The notebook with the full code and results lives on Kaggle, and the models and the Gradio demo are deployed on Hugging Face. The models are large, so they are not stored in this repository.

## Contents

1. [Problem](#problem)
2. [Tasks](#tasks)
3. [Pipeline overview](#pipeline-overview)
4. [Dataset](#dataset)
5. [Models](#models)
6. [Results](#results)
7. [Limitations](#limitations)
8. [Ethics](#ethics)
9. [How to run](#how-to-run)
10. [Repository content](#repository-content)
11. [Team](#team)

## Problem

People in Kazakhstan write in Kazakh, Russian and English, and often mix them inside one message, or even inside one word: a Russian stem can receive a Kazakh suffix ("банкке", "картаны"). A single language label per text hides this. Existing Kazakh-Russian resources are small, formal and written in Cyrillic, while real user text has informal spelling, Latin-script writing, English loanwords and brand names. LangSwitch builds a dataset and models for this setting.

## Tasks

**Task A: token-level language identification.** Every word gets one of 7 tags:

| Tag | Meaning |
|---|---|
| kz | Kazakh (including simplified orthography) |
| ru | Russian |
| mixed_ru-kz | Russian stem with a Kazakh suffix (for example "банкке") |
| en | English |
| ambig | ambiguous (word valid in several languages, names, brands) |
| other | other languages (Uzbek, Azerbaijani, Polish, etc.) |
| univ | numbers, punctuation, symbols, URLs |

**Task B: intent classification** of customer-support messages into 11 intents (tariff_services, app_bug, network_connection, refund, payment_transfer, positive_praise, feature_request, login_account, feedback_other, order_delivery, support_complaint). It is a separate sentence-level model. The two tasks are trained and evaluated independently; using language tags for intent routing is future work.

Kazakh and Russian written in Latin letters are handled by transliteration augmentation and two small rules, so a Kazakh word typed in Latin letters is still recognised as Kazakh.

## Pipeline overview

```
Scrape -> Clean -> Dedup -> Mine candidates -> Label -> Merge (+ synthetic) -> Train -> Evaluate -> Deploy
```

1. **Collection.** Public Google Play reviews of 26 Kazakhstani apps (banking, telecom, delivery, retail, eGov), public Telegram channels, and YouTube comments. About 184,900 raw texts.
2. **Cleaning.** Length 15-400 characters, at least 60% letters, masking of personal data (phones, ID numbers, e-mails, links, usernames). About 145,739 texts remain.
3. **Deduplication.** Exact duplicates and duplicates by a normalised text key (lower-case, no punctuation, collapsed spaces). About 137,612 texts remain.
4. **Candidate mining.** Rare classes are only 0.1-3% of tokens, so random sampling is not enough. Candidates are mined by Latin words inside Cyrillic text, Kazakh-specific letters, Russian stem plus Kazakh suffix, and mixed-script words (pymorphy3 is used only for mining).
5. **Annotation.** Semi-automatic: pre-tags from lexicons and rules, manual correction in Google Sheets, every 8th message double-annotated, then consolidation with the KazRusCSW-G-T corpus.
6. **Synthetic data.** 4,989 synthetic mixed_ru-kz examples (Russian-origin stems plus Kazakh suffixes with vowel harmony and assimilation), inserted into real sentences during training. Never used in any test set.
7. **Training and evaluation.** XLM-R baseline and improved variant, then the KazRusCSW-mbert expert ensemble. Splits are built by message, never by token, with leakage checks.
8. **Deployment.** Kaggle notebook, GitHub repository, Hugging Face models and Gradio demo.

## Dataset

Final file: `token_dataset_merged_with_synthetic.csv`, one row per token.

| Quantity | Value |
|---|---|
| Token rows | 112,048 |
| Unique messages | 9,353 |
| Labels | 7 |
| Synthetic token rows | 4,989 (4.45%) |
| Natural mixed_ru-kz rows | 622 |

Label distribution: ru 41,675 | kz 34,503 | univ 21,812 | mixed_ru-kz 5,611 | ambig 3,313 | en 2,992 | other 2,142.

Sources: the original KazRusCSW-G-T corpus (3,208 sentences, no English), manually annotated chat and review sheets (with real English), a reviewed subset, a random held-out sample of 400 real messages used only for testing, and the synthetic examples. See `docs/documentation.md` for splits, cleaning and data-quality notes.

**Task B data:** 2,949 labelled support messages, 11 intents, stratified 70/15/15 split (443 test messages).

## Models

| Model | Role |
|---|---|
| FacebookAI/xlm-roberta-base | Task A baseline |
| XLM-R improved | same encoder; head-only first epoch, higher class-weight exponent, longer warm-up |
| liminovna/KazRusCSW-mbert (3 seeds: 42, 7, 2024) | Task A main expert models, per-word majority vote |
| KazRusCSW-mbert (5 seeds: 42, 123, 7, 2024, 99) | Task B intent classifier, probability averaging |

The Task A final system is the three-seed expert ensemble plus two rule layers: domain heuristics (telecom vocabulary) and Latin-script rules (common English words, Latin-written Kazakh). The rules use no external models and no LLM.

Training setup: token classification head on the first subword of each word (other subwords get label -100), class-weighted cross-entropy, AdamW, linear warm-up schedule, gradient clipping 1.0, mixed precision, early stopping on validation macro F1. Expert hyperparameters: learning rate 2e-5, batch size 16, up to 6 epochs with patience 2, warm-up 0.1, weight decay 0.01, class-weight exponent 0.7, max length 128, classifier and output layers trained in the first epoch. Only the listed values were used; no grid search for Task A.

## Results

Task A, two test sets that were never used for training or early stopping.

| Model | Corpus test accuracy | Corpus test macro F1 | Held-out chats accuracy | Held-out chats macro F1 |
|---|---|---|---|---|
| XLM-R baseline | 96.05% | 81.43% | 83.76% | 45.6% |
| XLM-R improved | 95.66% | 80.06% | 84.18% | 45.4% |
| mBERT expert ensemble | 96.34% | 77.82% | 86.97% | 60.2% |

Macro F1 is computed over the classes present in each test set. Always predicting ru gives 38.2% on the corpus test and 66.7% on the held-out chats.

Per class, held-out chats, expert ensemble: en F1 0.92, ru 0.91, univ 0.99, kz 0.56, ambig 0.16, mixed_ru-kz 0.06.

![F1 per class](figures/per_class_f1.png)

![Training curves](figures/training_curves_experts.png)

Task B (11 intents, 443 test messages): ensemble of 5 models, accuracy 72.46%, macro F1 70.36%. Single models reach 67.04-70.88% accuracy.

![Intent results](figures/intent_results.png)

Key findings:

- The expert ensemble's main gain is on real text: accuracy +3.2 points over the baseline and English recognised (F1 0.92 against 0.00), because real chat data with English was added to training.
- On the corpus test the baseline has a slightly higher macro F1, mainly because of mixed_ru-kz (15 test words only).
- The synthetic-data ablation showed no measurable benefit on real text (macro F1 60.39% with and without).
- The head-only warm-up with a higher class-weight exponent did not help XLM-R.
- univ is mostly punctuation and raises accuracy, so macro F1 is the more honest number.
- The two test sets measure different things: corpus scores are in-domain, held-out chat scores estimate practical performance.

## Limitations

- Strong class imbalance; 88.9% of mixed_ru-kz rows are synthetic and not fully verified by a native speaker.
- Kazakh recall on real text is below 0.50, ambig and mixed_ru-kz remain weak (data shift between formal corpus and informal chats).
- No inter-annotator agreement score (only a double-annotation flag); pre-annotation may bias annotators.
- Small test sets for rare classes (15 and 31 mixed_ru-kz words, 8-107 messages per intent in Task B); no confidence intervals.
- Most comparisons are single runs; the final system was chosen on the held-out set, so its scores are slightly optimistic.
- Not measured: confusion matrices, validation loss, parameter counts, classical TF-IDF baseline, joint use of the two tasks.

## Ethics

Sources are public user-generated content; direct identifiers were masked, but rule-based masking can miss indirect ones. Do not try to re-identify authors or infer personal attributes from language, apply a privacy review before redistributing raw text, and do not use the system for decisions about people. Its output is a tool for analysis, not ground truth. No LLM is used, so user text is not sent to external services.

## How to run

1. Open the Kaggle notebook, attach the dataset, turn on GPU and Internet.
2. Add the secret `HF_TOKEN` (the mBERT checkpoint is gated).
3. Save & Run All (about 26 minutes on a T4-class GPU).

Local run: install `requirements.txt` and run the notebook cells from top to bottom with a GPU. Software used: Python 3.13, PyTorch 2.11.0, Transformers 5.20.2. All random seeds are fixed.

Switches in the configuration cell: `USE_SYNTHETIC`, `SYNTH_MAX`, `RUN_ABLATION`, `RUN_INTENTS`.

## Repository content

- `README.md` - this file
- `figures/` - result and training-curve plots
- `docs/documentation.md` - detailed description of data, method, evaluation and limits
- `requirements.txt` - Python packages
- `app.py` - Gradio demo used in the Hugging Face Space

## Team

- Tleukulova Aruzhan - language identification
- Tolymbek Aknur - intent classification and deployment

Instructor: Salimzhanov Abylay. 
