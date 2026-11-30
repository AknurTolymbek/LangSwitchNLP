# LangSwitch: technical documentation

Token-level language identification for Kazakh-Russian-English code-switching and intent classification for customer-support messages.

Course: Intro to NLP, KBTU. Instructor: Salimzhanov Abylay.
Team: Tleukulova Aruzhan (language identification), Tolymbek Aknur (intent classification and deployment).

## Links

| What | Where |
|---|---|
| Source code and documentation (this repository) | https://github.com/AknurTolymbek/LangSwitchNLP |
| Training notebook with outputs (Kaggle) | KAGGLE_NOTEBOOK_LINK |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/aknurtolymbek/nlp-project |
| Trained models and demo (Hugging Face) | https://huggingface.co/AknURRR |

The notebook with all code, training logs and results lives on Kaggle. The trained models and the demo application are deployed on Hugging Face. The models are large, so this repository does not contain them.

## Contents

1. [Overview](#1-overview)
2. [Task definition](#2-task-definition)
3. [Data](#3-data)
4. [Preprocessing and splits](#4-preprocessing-and-splits)
5. [Models and training](#5-models-and-training)
6. [Post-processing and ensemble](#6-post-processing-and-ensemble)
7. [Evaluation](#7-evaluation)
8. [Intent classification](#8-intent-classification)
9. [Deployment](#9-deployment)
10. [Limitations and risks](#10-limitations-and-risks)
11. [Reproducibility](#11-reproducibility)
12. [Version history](#12-version-history)
13. [Glossary](#13-glossary)

---

## 1. Overview

People in Kazakhstan often mix Kazakh, Russian and English inside one message, and sometimes write Kazakh or Russian in Latin letters. A model trained for one language handles such text badly. LangSwitch does two things:

1. Tags every word of a message with its language (7 tags).
2. Predicts the intent of a customer-support message (11 intents).

No large generative language model is used anywhere in the project. All models are encoder models of BERT type (XLM-RoBERTa and multilingual BERT) fine-tuned by the team.

```mermaid
flowchart LR
    A[Raw message] --> B[Word tokenization]
    B --> C[mBERT expert x3 seeds]
    C --> D[Domain heuristics]
    D --> E[Latin-script rules]
    E --> F[Majority vote per word]
    F --> G[Transition validator]
    G --> H[Language tag per word]
    A --> I[mBERT intent model x5 seeds]
    I --> J[Averaged probabilities]
    J --> K[Intent label]
```

## 2. Task definition

### 2.1 Token-level language identification

Input: a list of words. Output: one tag per word.

| Tag | Meaning | Example |
|---|---|---|
| kz | Kazakh word | "рахмет" |
| ru | Russian word | "пожалуйста" |
| mixed_ru-kz | Russian stem with a Kazakh suffix | "банкке", "картаға" |
| en | English word | "app", "internet" |
| ambig | valid in several languages, names, brands | "Kaspi" |
| other | a language other than the three above | Romanian or Uzbek words |
| univ | numbers, punctuation, symbols, URLs, emoji | "87001234567", "!" |

The tag is assigned by the word itself in context, not by the script. A Kazakh word written in Latin letters ("menin atym") is still kz.

### 2.2 Intent classification

Input: a whole message. Output: one of 11 intents (for example praise, complaints, payment problems). The label set is stored in the model config.

## 3. Data

### 3.1 Sources

| Source name in the table | Content | Used for |
|---|---|---|
| kazruscsw_train | original code-switching corpus, training part | training, validation |
| kazruscsw_test | original corpus, test part | test |
| sheet_1, sheet_2, annotation_cleaned | manually annotated support-chat messages | training, validation |
| heldout_random_test | random sample of chat messages | test only |
| synthetic_candidate, synthetic_candidate_v2 | synthetic mixed_ru-kz words | training only |

The merged table is `token_dataset_merged_with_synthetic.csv`, about 112 thousand token rows. One row is one word. The main columns are `message_id`, `token_index`, `token`, `tag` and `annotation_source`.

### 3.2 How the chat data was collected

Support-style messages were collected from Google Play reviews of Kazakhstani apps with the `google_play_scraper` library:

- Kazakh and Russian reviews are collected separately for each app (up to 5000 reviews per app and language).
- Pages are read with the continuation token, and duplicates are removed by `reviewId`.
- Reviews were then cleaned, clustered and labelled by hand (language tags by the annotators, intents with keyword pre-labelling and manual checking).

### 3.3 Class distribution

![Class distribution](../figures/class_distribution.png)

mixed_ru-kz and en are rare in the real data, and the test sets contain only 15 and 31 mixed_ru-kz words.

### 3.4 Synthetic data

mixed_ru-kz is rare in real text, so the team generated 4629 unique candidate words of the form "Russian stem + Kazakh suffix" (for example "банкке", "банктен", "картаның"). The generated words were not reviewed by a linguist and are used only for training, never for testing.

## 4. Preprocessing and splits

### 4.1 Cleaning steps

1. Tokens of a message are sorted by numeric `token_index` (a text sort would put 10 before 2).
2. Rows with an empty token are removed.
3. The classes skz (Kazakh suffix as a separate token) and mixed_kz-ru were dropped because they have very few examples and no effect on the result. The remaining 7 classes are listed in section 2.1.
4. 29 Kazakh words written in Latin letters that had been tagged en are relabelled to kz. The rule looks for the letter q (not followed by u) and typical Kazakh endings. The words `iqoo` and `graphql` are excluded from the rule because they are not Kazakh.

### 4.2 Splits

| Set | Content | Size |
|---|---|---|
| Corpus train | 85% of kazruscsw_train | 2181 sentences |
| Corpus validation | 15% of kazruscsw_train | 385 sentences |
| Corpus test | kazruscsw_test | 642 sentences |
| Chat train | real chat messages | 643 messages, 17461 tokens |
| Chat validation | 15% of chat messages, split by unique text | 113 messages, 3051 tokens |
| Chat test | heldout_random_test | 400 messages, 9471 tokens |

Rules that protect against data leakage:

- A message is never split between sets.
- Identical message texts always stay on the same side.
- Chat training messages whose text also appears in the test set are removed (the check found 0 such messages).
- Synthetic data and augmented copies are created only from training sentences.
- The two test sets are not used for training, for early stopping, or for choosing settings.

### 4.3 Training set of the expert models

| Part | Size |
|---|---|
| corpus train sentences | 2181 |
| real chat train messages | 643 |
| synthetic sentences (words inserted into real sentences) | 1500 |
| transliterated Latin copies | 1058 |
| total | 5382 sentences |

Real mixed_ru-kz tokens in the training data: 498. Synthetic words add 1500 more. Every synthetic word is inserted at a random position into a real sentence of 3 to 30 words, so the model sees it in context and does not learn that a lone word always means mixed.

### 4.4 Latin-script augmentation

About a quarter of the training sentences are copied with Cyrillic kz, ru, mixed and ambig words transliterated into Latin letters. Three spelling styles are used (for example `ж` becomes `j`, `zh`; `қ` becomes `k`, `q`). Some copies convert only part of the words. This teaches the model that Latin-script Kazakh and Russian words keep their tag.

## 5. Models and training

### 5.1 Models

| Model | Source | Role |
|---|---|---|
| XLM-RoBERTa base | FacebookAI/xlm-roberta-base | baseline and improved baseline |
| KazRusCSW-mbert | liminovna/KazRusCSW-mbert (gated) | main expert, 3 seeds |
| KazRusCSW-mbert | same | intent classifier, 5 seeds |

XLM-RoBERTa is a general multilingual encoder. KazRusCSW-mbert is multilingual BERT already adapted to Kazakh-Russian code-switching, so it starts closer to the task.

### 5.2 Token classification head

A linear classification layer ("head") sits on top of the encoder and gives 7 scores for every word. Words are split into subwords by the tokenizer, and only the first subword of each word carries the label. The remaining subwords get the label -100 and are ignored in the loss. Messages longer than the input limit (128 subwords) are cut into chunks at word boundaries, so no word is lost.

### 5.3 Hyperparameters

| Setting | Baseline | Improved | Expert |
|---|---|---|---|
| Model | XLM-R base | XLM-R base | KazRusCSW-mbert |
| Learning rate | 3e-5 | 3e-5 | 2e-5 |
| Epochs (max) | 4 | 5 | 6 |
| Early-stopping patience | 2 | 2 | 2 |
| Warmup ratio | 0.1 | 0.15 | 0.1 |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Class-weight power | 0.5 | 0.8 | 0.7 |
| Layer freezing in epoch 1 | no | yes | no |
| Batch size | 16 | 16 | 16 |
| Max length | 128 | 128 | 128 |
| Seeds | 42 | 42 | 42, 7, 2024 |

Common settings: AdamW, linear warmup then linear decay, gradient clipping 1.0, mixed precision (AMP) with gradient scaler, early stopping on validation macro F1. The best weights are kept in memory and restored at the end.

### 5.4 Class weights

Classes are unbalanced (univ, ru and kz are large; mixed_ru-kz, other and en are small). The loss weight of a class is

`(number of words / (number of classes * class count)) ** power`

A power of 0 means no weighting, 1 means fully balanced. Values 0.5 to 0.8 raise the cost of mistakes on rare classes without making training unstable.

### 5.5 Training curves

![XLM-R curves](../figures/training_curves_xlmr.png)

![Expert curves](../figures/training_curves_experts.png)

The loss falls steadily and validation macro F1 grows and then flattens, so the models are not under-trained. The training loss keeps falling while validation F1 stops growing after epoch 4 to 5, which is the sign of mild over-fitting, and early stopping with the best-epoch weights handles it. In the improved baseline the first epoch (head only) has a high loss and a very low F1, then the model recovers after unfreezing.

### 5.6 Layer freezing

In the improved baseline the encoder is frozen during epoch 1 and only the head trains. A freshly initialised head produces large random gradients, and these could damage the pretrained encoder. After one epoch the head is reasonable, and the whole model is unfrozen.

## 6. Post-processing and ensemble

### 6.1 Domain heuristics

A short dictionary fixes frequent telecom words that the model may confuse: "тариф", "минуты", "гигабайт" are ru, "мб", "гб", "тг" are univ, "internet" and "app" are en.

### 6.2 Latin-script rules

- A known English word (from a list of about 100 support-chat words) written in Latin letters is tagged en.
- A Latin word tagged en that looks Kazakh (contains q, or ends with typical Kazakh endings) is retagged kz.

### 6.3 Voting

Three expert models (seeds 42, 7, 2024) predict every word. The rules are applied to each model, then the tag with the most votes wins. A transition validator runs last. After the removal of skz it returns the tags unchanged and stays in the pipeline as a place for future rules.

## 7. Evaluation

### 7.1 Metrics

- **Accuracy**: share of correctly tagged words. The class univ is trivial (numbers, punctuation), so accuracy looks higher than the real quality.
- **Macro F1**: the average of the F1 of each class. It treats rare and frequent classes equally and is the main number. It is computed over the classes that occur in the test set. The class en is absent from the corpus test and the class other is absent from the chat test.
- **Per-class precision, recall and F1.**

### 7.2 Results on the corpus test (642 sentences, 15476 words)

| Model | Accuracy | Macro F1 | Macro F1 without univ |
|---|---|---|---|
| XLM-R baseline | 96.05% | 81.43% | 77.73% |
| XLM-R improved | 95.66% | 80.06% | 76.09% |
| Expert ensemble | 96.34% | 77.82% | 73.42% |

Per class, expert ensemble:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| kz | 0.982 | 0.956 | 0.969 | 5598 |
| ru | 0.981 | 0.977 | 0.979 | 5914 |
| univ | 0.998 | 0.999 | 0.998 | 3201 |
| ambig | 0.619 | 0.771 | 0.687 | 480 |
| other | 0.892 | 0.743 | 0.811 | 268 |
| mixed_ru-kz | 0.132 | 0.800 | 0.226 | 15 |

All models are close on the large classes. The lower macro F1 of the expert comes almost entirely from mixed_ru-kz, which has only 15 test examples.

### 7.3 Results on held-out chats (400 messages, 9471 words)

| Model | Accuracy | Macro F1 (classes present) |
|---|---|---|
| XLM-R baseline | 83.76% | about 46% |
| XLM-R improved | 84.18% | about 45% |
| Expert, single seed (mean of 3) | 86.96% | about 60% |
| Expert ensemble | 86.97% | about 60% |

The notebook summary prints 51.61% for the ensemble because that number also counts the class other, which has no examples in the chat test and gives an F1 of 0. The 60% figure leaves this empty class out.

Per class, expert ensemble:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| en | 0.927 | 0.910 | 0.918 | 111 |
| ru | 0.880 | 0.951 | 0.914 | 6313 |
| univ | 0.991 | 0.998 | 0.994 | 1723 |
| kz | 0.695 | 0.470 | 0.561 | 732 |
| ambig | 0.269 | 0.118 | 0.164 | 561 |
| mixed_ru-kz | 0.059 | 0.065 | 0.062 | 31 |

Main observations:

- English is solved by the new data: F1 0.92 for the expert, compared with 0 for XLM-R, which had no English training examples.
- The expert is better than XLM-R on real chats (accuracy 87% against 84%).
- kz in chats has low recall. A large part of Kazakh words is tagged ru.
- ambig is very hard: the annotators' decisions are subjective and the model rarely predicts it.

![F1 per class](../figures/per_class_f1.png)

### 7.4 Ablation: effect of synthetic data

The same expert (seed 42) was trained with and without the synthetic sentences.

| Test set | Metric | With synthetic | Without |
|---|---|---|---|
| Corpus test | accuracy | 96.19% | 96.04% |
| Corpus test | macro F1 | 77.39% | 76.18% |
| Corpus test | mixed_ru-kz F1 | 22.43% | 20.00% |
| Held-out chats | accuracy | 86.96% | 86.45% |
| Held-out chats | macro F1 | 60.39% | 60.39% |
| Held-out chats | mixed_ru-kz F1 | 6.06% | 4.35% |

![Ablation](../figures/ablation_synthetic.png)

The differences are small, there is one seed, and the test sets have 15 and 31 mixed examples. The ablation shows no clear gain from synthetic data. The honest conclusion is: no measurable effect.

### 7.5 Latin-script check

A small hand-written set of 20 phrases (61 tokens) in Kazakh, Russian and English written in Latin letters. Accuracy is 90.16% with the Latin rules off and 91.80% with them on. Typical mistakes: "pozhaluysta" is tagged mixed_ru-kz instead of ru, "rahmet" is tagged ru instead of kz. The label of "nomerim" (Russian stem, Kazakh suffix) in this set should be reviewed, since mixed_ru-kz may be the correct tag. The set is too small for strong conclusions.

### 7.6 Comparison with the earlier version

Version 2 used different test sets and a different class set (8 and 9 classes), so its numbers cannot be compared with version 3.

## 8. Intent classification

The intent model was built and evaluated in version 2 of the notebook. It is kept there and was not retrained in version 3.

### 8.1 Task and labels

A whole support message gets one of 11 intents:

| Intent | Meaning |
|---|---|
| app_bug | application errors and crashes |
| feature_request | requests for new features or changes |
| feedback_other | other feedback |
| login_account | login, registration, account access |
| network_connection | internet and connection problems |
| order_delivery | orders and delivery |
| payment_transfer | payments and transfers |
| positive_praise | praise and thanks |
| refund | refunds and returns |
| support_complaint | complaints about customer support |
| tariff_services | tariffs, services, packages |

### 8.2 Data

- File `intents_labeled.csv` with the columns `text`, `intent` and `score`.
- Messages come from the same Google Play reviews (Kazakh and Russian). Intents were found with clustering and keyword pre-labelling and then checked and labelled by hand.
- 2949 labelled messages after duplicate removal.
- Stratified split: train 2063, validation 443, test 443 messages.
- The validation set is used for choosing the learning rate and the best checkpoint. The test set is used once, for the final numbers.

### 8.3 Model and training

- KazRusCSW-mbert with a sentence classification head (11 outputs).
- Class-weighted cross-entropy with label smoothing 0.05, because some intents are much rarer than others.
- AdamW, weight decay 0.01, linear warmup (10% of steps), effective batch size 16, up to 12 epochs, early stopping with patience 3 on validation macro F1.
- Learning-rate search with seed 42:

| Learning rate | Best validation macro F1 |
|---|---|
| 1e-5 | 0.618 |
| 2e-5 | 0.656 |
| 3e-5 | 0.683 |

  The best value, 3e-5, was used for all final models. It is the largest value in the grid, so a higher value was not tried.
- Five models with seeds 42, 123, 7, 2024 and 99 are trained. At inference their class probabilities are averaged.

### 8.4 Results

![Intent results](../figures/intent_results.png)

On the held-out test set (443 messages):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Single models (5 seeds) | 67.0% to 70.9% | 64.4% to 69.3% |
| Ensemble of 5 | 72.46% | 70.36% |

Validation numbers of the ensemble (used for selection): accuracy 72.46%, macro F1 69.79%.

Per class, ensemble on the test set:

| Intent | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| app_bug | 0.760 | 0.738 | 0.749 | 107 |
| feature_request | 0.750 | 0.750 | 0.750 | 64 |
| feedback_other | 0.531 | 0.486 | 0.508 | 35 |
| login_account | 0.739 | 0.872 | 0.800 | 39 |
| network_connection | 0.811 | 0.789 | 0.800 | 38 |
| order_delivery | 0.667 | 0.686 | 0.676 | 35 |
| payment_transfer | 0.588 | 0.667 | 0.625 | 15 |
| positive_praise | 1.000 | 0.500 | 0.667 | 8 |
| refund | 0.647 | 0.688 | 0.667 | 16 |
| support_complaint | 0.750 | 0.778 | 0.764 | 27 |
| tariff_services | 0.741 | 0.729 | 0.735 | 59 |

Observations:

- Averaging five models improves on every single model (72.5% against at most 70.9% accuracy).
- The best classes are login_account, network_connection and the frequent ones (app_bug, feature_request).
- The weakest class is feedback_other. It is a mixed "other" group, so its boundary with the rest is unclear.
- positive_praise, payment_transfer and refund have only 8 to 16 test messages, so their numbers are noisy.
- The task is hard because of the small data (about 2000 training messages), overlapping intents and mixed Kazakh-Russian text.

### 8.5 Known issue

After loading the best checkpoint at the end of training, the library reports the LayerNorm weights as unexpected and missing keys (`gamma` and `beta` against `weight` and `bias`). The LayerNorm weights may then stay at the last epoch instead of the best one. A fix is to keep the best state in memory with a callback and load it after training. This fix has not been applied to the saved models, so the intent numbers above are measured on the models as they were trained.

## 9. Deployment

The demo is a Gradio application running in a Hugging Face Space (`app.py`).

1. The app loads the token models (3 folders with seeds) and the intent models (5 folders) from private Hugging Face model repositories. The access token is stored as a Space secret.
2. For a message it splits the text into words, runs all token models, applies the heuristics and Latin rules to each, votes, and shows a tag for every word.
3. It averages the probabilities of the intent models and shows the most likely intent.

The Space reads `HF_TOKEN` from its secrets and never from the code. The repositories and the Space are private unless the owner makes them public.

## 10. Limitations and risks

- **Small test classes.** mixed_ru-kz has 15 and 31 test examples, so its scores are unreliable. Report it as an observation, not as a result.
- **Synthetic data.** Not reviewed by a linguist, and no measurable benefit in the ablation.
- **Label noise.** Chat messages in other languages (for example Uzbek and Romanian) are tagged en or other. The ambig class depends on annotator judgement.
- **Domain shift.** The model is trained on app reviews. Other kinds of text (news, social media with slang, long documents) may behave differently.
- **Kazakh in chats.** Recall of kz on chats is about 47%. A model used for downstream filtering may miss Kazakh text.
- **Dialects and spelling variants** of Latin-script Kazakh are covered only by three transliteration styles.
- **Privacy.** The chat data comes from public app reviews. Review texts can contain personal data (phone numbers, names). The repository does not contain the raw data, and models should not be used to identify people.
- **Not for decisions about people.** The tags are statistical predictions with known error rates.

## 11. Reproducibility

- Fixed seeds for splits, sampling and training (42, 7 and 2024).
- Requirements are listed in `requirements.txt`.
- The full run takes about one hour on a Kaggle GPU (T4).
- Steps: attach the dataset with `token_dataset_merged_with_synthetic.csv`, turn on GPU and Internet, add the secret `HF_TOKEN` (the mBERT checkpoint is gated), then run all cells.
- Switches in the configuration cell: `USE_SYNTHETIC`, `SYNTH_MAX`, `RUN_ABLATION`, `RUN_INTENTS`.
- Outputs: `token_transformer_ultimate.zip` with the three expert models, CSV files with disagreements between the models and the annotation, and the printed summary of all metrics.

## 12. Version history

| Version | Main changes |
|---|---|
| 1 | First pipeline: baseline XLM-R on the corpus, 8 classes, annotated chat messages used both for training and for the final check, so its chat numbers were too optimistic |
| 2 | Chat messages split by message into train and held-out, Latin transliteration and two Latin rules, 3-seed expert ensemble, intent classifier (5 seeds), zip archives of the models |
| 3 | New merged token dataset with rare classes added, 7 classes, Latin-script handling, two separate test sets, ablation, intents switched off |

### Results of version 2 (for reference)

Version 2 used a different class set (8 and 9 classes) and a different held-out chat split, so these numbers are not comparable with version 3.

| Model | Corpus test accuracy | Corpus test macro F1 | Held-out chats accuracy |
|---|---|---|---|
| XLM-R baseline | 95.42% | 73.59% | 91.10% |
| XLM-R improved | 93.99% | 69.94% | 90.47% |
| Expert ensemble | not measured | not measured | 92.16% |

Intent ensemble in version 2: accuracy 72.46%, macro F1 70.36% (test).

### What changed in version 3

1. **Rare classes.** The original KazRusCSW corpus has very few examples of the rare classes. We added data on top of it: a new merged token table with the manually annotated chat messages (which also bring real English examples) and synthetic examples of mixed_ru-kz. skz and mixed_kz-ru were dropped because they were too rare to matter.
2. **Latin-script Kazakh.** The model now recognises Kazakh words written in Latin letters: the training data contains transliterated copies of Cyrillic sentences, 29 Latin Kazakh words that were wrongly tagged as English are relabelled to kz, and two rules protect Latin words.
3. **Better evaluation.** Two separate test sets that are not used for training or selection, class-wise reporting and an ablation of the synthetic data.

## 13. Glossary

| Term | Meaning |
|---|---|
| Code-switching | Using two or more languages in one message |
| Token | Here: one word or punctuation mark |
| Subword | Piece of a word produced by the model tokenizer |
| Head | The last layer on top of the encoder that outputs the class scores |
| Fine-tuning | Training a pretrained model further on our task |
| Seed | Number that fixes randomness, different seeds give slightly different models |
| Ensemble | Several models whose answers are combined |
| Macro F1 | Average of the F1 of all classes, each class has the same weight |
| Held-out set | Data never used for training or for choosing settings |
| Data leakage | The same or very similar data appears in both training and test sets |
| Ablation | Experiment that removes one component to measure its effect |
| Transliteration | Writing words of one alphabet with the letters of another |
