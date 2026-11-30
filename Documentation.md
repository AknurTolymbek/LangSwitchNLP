# LangSwitch: technical documentation

Token-level language identification for Kazakh-Russian-English code-switching and intent classification for customer-support messages.

Course: Introduction to NLP, Kazakh-British Technical University (KBTU), academic year 2025-2026. Instructor: Salimzhanov Abylay.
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
3. [Data collection](#3-data-collection)
4. [Data processing and cleaning](#4-data-processing-and-cleaning)
5. [Annotation](#5-annotation)
6. [Label taxonomy and dataset statistics](#6-label-taxonomy-and-dataset-statistics)
7. [Synthetic data](#7-synthetic-data)
8. [Splits, leakage control and augmentation](#8-splits-leakage-control-and-augmentation)
9. [Models and training](#9-models-and-training)
10. [Post-processing and ensemble](#10-post-processing-and-ensemble)
11. [Evaluation of Task A](#11-evaluation-of-task-a)
12. [Error analysis](#12-error-analysis)
13. [Intent classification (Task B)](#13-intent-classification-task-b)
14. [Deployment](#14-deployment)
15. [Limitations and risks](#15-limitations-and-risks)
16. [Ethical considerations](#16-ethical-considerations)
17. [Reproducibility](#17-reproducibility)
18. [Version history](#18-version-history)
19. [Glossary](#19-glossary)

---

## 1. Overview

People in Kazakhstan often mix Kazakh, Russian and English inside one message, and sometimes inside one word (a Russian stem with a Kazakh suffix, for example "банкке"). They also write Kazakh or Russian in Latin letters. A model that assigns one language to a whole text handles such input badly. LangSwitch does two things:

1. **Task A.** Tags every word of a message with its language (7 tags).
2. **Task B.** Predicts the intent of a customer-support message (11 intents).

No large generative language model is used anywhere in the project, neither for annotation nor for prediction. All models are encoder models of BERT type (XLM-RoBERTa and multilingual BERT) fine-tuned by the team.

Full data pipeline:

```mermaid
flowchart LR
    A[Collect] --> B[Filter and mask PII]
    B --> C[Deduplicate]
    C --> D[Mine candidates]
    D --> E[Pre-annotate]
    E --> F[Manual annotation]
    F --> G[Merge with corpus and synthetic data]
    G --> H[Train and evaluate]
    H --> I[Deploy]
```

Final inference pipelines:

```mermaid
flowchart LR
    A[Message] --> B[Split into words]
    B --> C[mBERT expert x3 seeds]
    C --> D[Domain heuristics]
    D --> E[Latin-script rules]
    E --> F[Majority vote per word]
    F --> G[Language tag per word]
    A --> H[mBERT intent model x5 seeds]
    H --> I[Mean of class probabilities]
    I --> J[Intent label]
```

## 2. Task definition

### 2.1 Task A: token-level language identification

Input: a message split into words, numbers and punctuation marks. Output: one tag per token.

| Tag | Meaning | Example |
|---|---|---|
| kz | Kazakh word, including simplified orthography | "рахмет" |
| ru | Russian word | "пожалуйста" |
| mixed_ru-kz | Russian-origin stem with a Kazakh grammatical suffix | "банкке", "картаны" |
| en | English word | "app", "internet" |
| ambig | valid in several languages, names, brands | "Kaspi" |
| other | a language outside the main set (Uzbek, Azerbaijani, Polish, etc.) | |
| univ | numbers, punctuation, symbols, URLs | "87001234567", "!" |

The tag is assigned by the word itself and its context, not by the script. A Kazakh word written in Latin letters ("menin atym") is still kz.

### 2.2 Task B: intent classification

Input: a whole message. Output: one of 11 intents. Task B is set in the customer-support domain and uses a separate message-level dataset. The token-level CSV contains no intent labels. The two tasks are connected conceptually, not through shared labels or parameters, and are trained and evaluated independently. Joint use (language tags informing intent routing) is future work.

## 3. Data collection

The dataset is built from publicly available user-generated text. Only public sources were used.

| Source | Details |
|---|---|
| Google Play reviews | 26 Kazakhstan-focused apps, collected with `google-play-scraper` (country Kazakhstan, interface languages ru and kk, newest and most relevant sort orders, separate rating-based queries, up to 5000 reviews per app and language, duplicates removed by `reviewId`). Apps cover banking and finance (Kaspi, Halyk, Freedom, Alatau City Bank, Forte, Bereke, Eurasian, BCC), telecom (Beeline, Activ, Tele2, Altel), delivery and mobility (Wolt, Glovo, Yandex, inDrive, Chocofood, Qajet, Green SM, IZI), retail (Magnum, Arbuz, Technodom, Krisha, Kolesa) and eGov. |
| Public Telegram channels | Collected with the Telethon library from public channels and chats (@halykbankkaz, @kolesakz_official, @krishakz_official, @Freedom_Finance_Kazakhstan_Bank, @forte, @kbtu_reviews, @sstoriesskk). |
| YouTube comments | Collected from ten videos through the YouTube Data API v3 (16,534 comments in the initial collection). |

This domain selection explains why the dataset contains customer-support vocabulary (tariffs, cards, payments, delivery).

Size of the collection pool (from the dataset card, not reproducible from the final CSV): about 184,900 raw texts, 145,739 after filtering, 137,612 after deduplication. These are the numbers of the pool from which candidates were selected, not the number of annotated tokens.

The final CSV has no platform field, so the share of each platform in the final file cannot be computed.

## 4. Data processing and cleaning

1. **Filtering.** A text is kept if its length is 15-400 characters and at least 60% of its characters are letters. This removes fragments without context and texts made of digits, symbols or emoji. Capitalisation and punctuation are kept; stop-word removal and lemmatisation are not applied, because function words and endings are informative for language identification.
2. **Personal data masking.** Phone numbers, identification numbers, e-mail addresses, links and usernames are masked or removed before annotation, so annotators worked with masked text. A systematic audit of residual personal information was not performed.
3. **Deduplication.** Exact duplicates are removed, and near-duplicates are found with a normalised key (lower-case, punctuation removed, spaces collapsed).
4. **Candidate mining.** Rare and code-switched forms are sparse (0.1-3% of tokens), so annotation material was not sampled uniformly. Candidates were mined by Latin words inside Cyrillic text, Kazakh-specific letters, Russian stem plus Kazakh suffix, and mixed-script words. `pymorphy3` was used only for finding candidates, not for transforming data. Source quotas keep the pool from being dominated by Google Play (about 70% otherwise).
5. **Tokenization.** Text is split into words, numbers and punctuation marks (punctuation forms tokens of its own). In the CSV each row is one token identified by `message_id` and `token_index`.
6. **Cleaning when loading.** Tokens are sorted by numeric `token_index`. Rows with an empty token are removed (7 rows). 29 Kazakh words written in Latin letters that were tagged `en` are relabelled to `kz` by a rule (letter q not followed by u, typical Kazakh endings; `iqoo` and `graphql` are excluded).

## 5. Annotation

Annotation was semi-automatic, with a human decision on every label.

1. **Pre-annotation.** Candidate tags from lexicons and heuristic rules (Kazakh letters, Latin tokens inside Cyrillic text, known word forms; brand names may be pre-tagged `ambig`).
2. **Manual correction.** Annotators reviewed and corrected pre-tags in Google Sheets. Pre-tags are proposals, not final labels.
3. **Double annotation.** Every 8th message was selected for double annotation (2,534 rows, 88 messages, flag `double_annotate`). The flag is not an agreement score; no Cohen's kappa or other inter-annotator agreement was computed.
4. **Consolidation.** Corrected sheets and subsets are merged into one table together with the KazRusCSW-G-T corpus and the synthetic data.

Auxiliary CSV fields: `pred_tag` is the pre-annotation tag (13,168 rows) and is not ground truth; `note` holds short qualifiers (for example `orig_tag=skz` on 627 rows, `user_reviewed` on 9,469 rows).

## 6. Label taxonomy and dataset statistics

Final file: `token_dataset_merged_with_synthetic.csv`, one row per token.

| Quantity | Value |
|---|---|
| Token rows | 112,048 |
| Unique messages | 9,353 |
| Labels | 7 |
| Non-synthetic rows | 107,059 (95.55%) |
| Synthetic rows | 4,989 (4.45%) |
| Mean / median tokens per non-synthetic message | 24.5 / 14 |

Label distribution:

| Label | Rows | Share |
|---|---|---|
| ru | 41,675 | 37.19% |
| kz | 34,503 | 30.79% |
| univ | 21,812 | 19.47% |
| mixed_ru-kz | 5,611 | 5.01% |
| ambig | 3,313 | 2.96% |
| en | 2,992 | 2.67% |
| other | 2,142 | 1.91% |

![Class distribution](../figures/class_distribution.png)

Notes on the taxonomy:

- `mixed_ru-kz` means within-word mixing, different from a message that merely contains separate Russian and Kazakh words.
- The earlier tags `skz` and `mixed_kz-ru` are not in the current taxonomy. Tokens that had `skz` are now `kz` (627 rows); `mixed_kz-ru` does not occur.
- `univ` is mostly punctuation (about 82.6% of its rows), so accuracy and macro F1 that include it are inflated. Macro F1 without `univ` is also reported.

Rows by annotation source:

| Source | Rows | Messages | Used for |
|---|---|---|---|
| kazruscsw_train | 61,599 | 2,566 | training, validation |
| kazruscsw_test | 15,476 | 642 | corpus test |
| heldout_random_test | 9,471 | 400 | real-text test only |
| sheet_1, sheet_2 | 15,054 | 467 | manually annotated chats |
| annotation_cleaned | 2,954 | 148 | reviewed subset |
| (source missing) | 2,504 | 141 | training pool |
| synthetic_candidate, synthetic_candidate_v2 | 4,989 | 4,989 | training only |

Composition differs strongly between sources: English tokens are absent from the original corpus and appear only in later sources; the random held-out subset is 66.7% Russian against about 37% in the corpus; natural `mixed_ru-kz` is at most 2.9% of the rows of any non-synthetic subset (622 natural rows against 4,989 synthetic).

Data-quality observations from direct inspection of the file:

| Observation | Detail |
|---|---|
| Missing token | 1 row has no token text |
| Missing source | 2,504 rows (141 messages) have no `annotation_source` |
| Missing message text | `message_text` is not repeated on every row |
| Duplicate positions | none |
| Gaps in token index | 129 non-synthetic messages have non-contiguous indices (247 missing positions) |
| Repeated texts | none among non-synthetic messages; 360 synthetic texts repeat an earlier one |
| Split integrity | no message id is shared between train and test subsets, and held-out texts do not occur in training subsets |
| Label consistency | at least one inspected Latin-script, non-target-language message is labelled inconsistently; no systematic audit |
| Class imbalance | three classes hold 87.45% of rows; largest-to-smallest ratio about 19.5 |

## 7. Synthetic data

Natural `mixed_ru-kz` tokens are rare (622 rows), so synthetic examples were generated to increase coverage of the forms a Russian stem plus Kazakh suffix can take.

- **Bases:** Russian-origin stems, partly mined with `pymorphy3` and partly added manually from domain vocabulary.
- **Suffixes:** case, plural, possessive, predicative and verb-form groups; vowel harmony and consonant assimilation are considered.
- **Limits:** at most three generated uses per base; capitalisation variants included.
- **Size:** two sets, `synthetic_candidate` (469 rows) and `synthetic_candidate_v2` (4,520 rows), 4,989 rows in total, 4,629 distinct token strings. Examples: "банкке", "банктен", "картаның".
- **Caveats:** the forms were not all verified by a native speaker, they have no sentence context, they do not represent natural frequencies, and they are never used in any evaluation set.
- **Use in training:** isolated words teach nothing about context, so each synthetic word is inserted at a random position into a real training sentence of 3 to 30 words and receives the label `mixed_ru-kz`. The number of such sentences is capped at 1,500 (19,720 words).

## 8. Splits, leakage control and augmentation

### 8.1 Evaluation sets

- **Corpus test:** `kazruscsw_test`, 642 sentences (15,476 words), same domain and style as the training corpus, no English.
- **Real-text held-out set:** `heldout_random_test`, 400 real messages (9,471 words, 111 English words), reviewed by a human. It is the more realistic test and is never used for training or early stopping. Neither set contains all seven labels (`en` is absent from the corpus test, `other` from the held-out set).

### 8.2 Splits

| Set | Content | Size |
|---|---|---|
| Corpus train | 85% of kazruscsw_train | 2,181 sentences, 53,099 words |
| Corpus validation | 15% of kazruscsw_train | 385 sentences, 8,494 words |
| Chat train | real chat messages | 643 sentences, 17,461 words |
| Chat validation | chat messages, split by unique text | 113 messages, 3,051 words |
| Corpus test | kazruscsw_test | 642 sentences, 15,476 words |
| Real-text held-out | heldout_random_test | 400 messages, 9,471 words |

### 8.3 Leakage prevention

- Splits are built by message, never by token. The pipeline asserts that no message id is shared between train, validation and test.
- Identical message texts always stay on the same side. Chat training messages whose lower-cased text equals a held-out text are removed (the check found 0).
- Synthetic and Latin-script augmentations are generated only from training sentences.
- Validation data is used only for early stopping and for learning-rate and class-weight choices.

### 8.4 Training set of the expert models

| Part | Sentences | Words |
|---|---|---|
| corpus train | 2,181 | 53,099 |
| real chat sentences | 643 | 17,461 |
| synthetic insertion | 1,500 | 19,720 |
| Latin transliteration | 1,058 | 22,544 |
| **Total** | **5,382** | **112,824** |

Class counts of the expert training set (words): ru 40,237, kz 37,703, univ 22,285, en 3,717, ambig 3,159, other 3,045, mixed_ru-kz 2,678. The ablation run (no synthetic data) uses 3,500 sentences (87,785 words).

### 8.5 Latin-script augmentation

Many users write Kazakh and Russian in Latin letters. About a quarter of the training sentences (share 0.25, with 0.3 of the words of a selected sentence) are copied with kz, ru, mixed_ru-kz and ambig words transliterated by three hand-written spelling tables (for example `ж` becomes `j` or `zh`, `қ` becomes `k` or `q`). This gives 1,058 extra sentences and teaches the model that Latin-script Kazakh and Russian words keep their tag.

## 9. Models and training

### 9.1 Models

| Model | Source | Role |
|---|---|---|
| XLM-RoBERTa base (12 layers, about 278M parameters) | FacebookAI/xlm-roberta-base | baseline and improved baseline |
| KazRusCSW-mbert (3 seeds) | liminovna/KazRusCSW-mbert (gated) | Task A main expert, voting ensemble |
| KazRusCSW-mbert (5 seeds) | same | Task B intent classifier |

XLM-RoBERTa is a general multilingual encoder. KazRusCSW-mbert is multilingual BERT already adapted to Kazakh-Russian code-switching, so it starts closer to the task. Our contribution is an applied study (dataset, leakage-controlled evaluation, honest comparison), not a new architecture.

### 9.2 Token classification head

Words are split into subwords by the tokenizer. The encoder gives a hidden vector (768 values) for every subword, and a linear layer maps it to 7 logits. Only the first subword of each word carries the label; the other subwords get label -100 and are ignored in the loss. At inference the prediction of the first subword is the word's prediction. Messages longer than the limit (128 subwords, 126 without special tokens) are cut into chunks at word boundaries, so no word is lost.

### 9.3 Variants

- **Baseline:** XLM-R fine-tuned on the corpus training sentences only. The classification layer is newly initialised.
- **Improved XLM-R:** same encoder with three changes: in the first epoch only the head is trained (encoder frozen), class-weight exponent raised from 0.5 to 0.8, warm-up ratio raised from 0.1 to 0.15, up to 5 epochs.
- **Expert:** KazRusCSW-mbert with its eight-class head replaced by a seven-class head. In the first epoch only parameters whose names contain `classifier` or `output` are trained (the head and the output sublayers of the encoder blocks); from the second epoch the whole model is trained. Trained on the extended training set with synthetic and Latin-script augmentation.

### 9.4 Hyperparameters

| Setting | Baseline | Improved | Expert |
|---|---|---|---|
| Learning rate | 3e-5 | 3e-5 | 2e-5 |
| Batch size | 16 | 16 | 16 |
| Max epochs / patience | 4 / 2 | 5 / 2 | 6 / 2 |
| Warm-up ratio | 0.10 | 0.15 | 0.10 |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Class-weight exponent | 0.5 | 0.8 | 0.7 |
| Max sequence length | 128 (126) | 128 (126) | 128 (126) |
| Epoch-1 freezing | none | head only | classifier + output layers |
| Seeds | 42 | 42 | 42, 7, 2024 |
| Epochs actually run | 4 | 5 | 6 |

Common settings: AdamW with no weight decay on biases and LayerNorm weights, linear warm-up then linear decay, gradient clipping 1.0, mixed precision (fp16 with gradient scaler), early stopping on validation macro F1, best weights restored at the end. Only the listed values were used; no grid search was run for Task A. Epoch time was about 30 s for XLM-R and about 57 s for the experts (31 s in the frozen first epoch).

### 9.5 Class weights

The loss weight of class c is `(N / (K * n_c)) ** p`, where N is the number of training words, K = 7 the number of classes, n_c the number of words of the class and p the exponent. p = 0 means no weighting and p = 1 fully balanced. Values 0.5-0.8 raise the cost of mistakes on rare classes without making training unstable.

### 9.5.1 Why freeze in epoch 1

A freshly initialised head produces large random gradients that could damage the pretrained encoder. Training only the head first gives a reasonable head, then the whole model is unfrozen. In the improved XLM-R this gave a very low first epoch (loss 2.05, macro F1 0.07) and a recovery after unfreezing, but no final gain.

### 9.6 Training curves

![XLM-R curves](../figures/training_curves_xlmr.png)

![Expert curves](../figures/training_curves_experts.png)

The experts start from a code-switching checkpoint and are already at macro F1 0.76 after the first epoch. Best validation macro F1: 0.8139 (seed 42), 0.8104 (seed 7), 0.8054 (seed 2024). The training loss keeps falling after the validation score levels off, which is a mild sign of over-fitting that early stopping controls. Validation loss was not logged.

### 9.7 Final model selection

The final Task A system is the three-seed expert ensemble with rules. It has the highest real-text accuracy (86.97% against 83.76% and 84.18%) and the highest macro F1 over present classes (about 60.2% against about 45.6% and 45.4%), and it is the only system that recognises English. The baseline is slightly better on the corpus test (macro F1 81.43% against 77.82%). The held-out set was used to decide between systems, not for training or early stopping, so its numbers are slightly optimistic. A third untouched test set was not available.

## 10. Post-processing and ensemble

1. **Domain heuristics.** A short dictionary of telecom words the model may confuse ("тариф", "минуты", "гигабайт" are ru; "мб", "гб", "тг" are univ; "internet", "app" are en).
2. **Latin-script rules.** A known English word (from a list of about 100 common support-chat words) written in Latin letters is tagged en; a Latin word tagged en that looks Kazakh (contains q, or has typical Kazakh endings) is retagged kz.
3. **Voting.** Three experts (seeds 42, 7, 2024) predict every word independently, the rules are applied to each expert, and the tag with the most votes wins. An earlier transition validator was removed because it became an identity function after `skz` was merged into `kz`.

The rules use no external models and no LLM.

## 11. Evaluation of Task A

### 11.1 Metrics

For class c: precision P = TP / (TP + FP), recall R = TP / (TP + FN), F1 = 2PR / (P + R). Macro F1 averages F1 over classes and treats rare and frequent classes equally; weighted F1 weights classes by support. A class with no support has F1 of zero, which would lower the macro average for a reason unrelated to quality, so macro F1 is reported over the classes present in each test set (six per test set). Accuracy is inflated by `univ`, so macro F1 without `univ` is also given where useful. Majority-class reference (always `ru`): 38.2% accuracy on the corpus test and 66.7% on the real-text set.

### 11.2 Corpus test (642 sentences, 15,476 words)

| System | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Macro F1 without univ |
|---|---|---|---|---|---|---|
| XLM-R baseline | 96.05 | 77.47 | 89.24 | 81.43 | 96.44 | 77.73 |
| XLM-R improved | 95.66 | 75.70 | 88.87 | 80.06 | 96.10 | 76.09 |
| Expert ensemble | 96.34 | 76.72 | 87.42 | 77.82 | 96.65 | 73.42 |

Per class, expert ensemble (P / R / F1): kz .982 / .956 / .969, ru .981 / .977 / .979, univ .998 / .999 / .998, ambig .619 / .771 / .687, other .892 / .743 / .811, mixed_ru-kz .132 / .800 / .226 (support 15). All systems are close on the large classes. The lower macro F1 of the ensemble comes from `mixed_ru-kz`: it finds 12 of 15 words but predicts the class too often. With 15 support words this difference is not reliable.

### 11.3 Real-text held-out set (400 messages, 9,471 words)

| System | Accuracy | Macro P | Macro R | Macro F1 (six present classes) | Weighted F1 |
|---|---|---|---|---|---|
| Majority class (ru) | 66.7 | - | - | - | - |
| XLM-R baseline | 83.76 | 54.78 | 44.00 | 45.64 | 83.64 |
| XLM-R improved | 84.18 | 50.73 | 43.62 | 45.42 | 83.84 |
| Expert (seed 42, single) | 86.96 | - | - | 60.39 | - |
| **Expert ensemble + rules** | **86.97** | 63.67 | 58.51 | 60.21 | 85.42 |

Single experts reach 86.96%, 86.84% and 87.08% accuracy, so seed variation is below 0.3 points and the ensemble adds little over a single seed. The notebook prints seven-class macro F1 values (39.12% baseline, 38.93% improved, 51.61% ensemble) that include the empty class `other` with F1 0; the figures above leave it out. Against cleaned tags the ensemble reaches 87.01%.

Per class, held-out set (P / R / F1):

| Class | Support | XLM-R baseline | XLM-R improved | Expert ensemble |
|---|---|---|---|---|
| ru | 6,313 | .885 / .908 / .897 | .885 / .918 / .901 | .880 / .951 / .914 |
| univ | 1,723 | .999 / .997 / .998 | .999 / .995 / .997 | .991 / .998 / .994 |
| kz | 732 | .712 / .497 / .586 | .711 / .488 / .579 | .695 / .470 / .561 |
| ambig | 561 | .190 / .205 / .197 | .199 / .184 / .191 | .269 / .118 / .164 |
| en | 111 | .000 / .000 / .000 | .000 / .000 / .000 | .927 / .910 / .918 |
| mixed_ru-kz | 31 | .500 / .032 / .061 | .250 / .032 / .057 | .059 / .065 / .062 |

![F1 per class](../figures/per_class_f1.png)

### 11.4 Corpus test versus real text

The two evaluations measure different things and must not be compared as if they were the same. On the corpus test the best system gets 96% accuracy and the majority class 38%; on real text the best system gets 87% and the majority class 67%. The real-text set has a different composition (67% Russian and 7.7% Kazakh against 36% Kazakh in the corpus), a different annotation process, and much harder `kz` and `ambig` labels. Corpus scores are in-domain scores; real-text scores estimate practical performance. The main gains of the expert are English recognition (F1 0.92 against 0.00, because real chat data with English was added to training) and +3.2 accuracy points on real text.

### 11.5 Ablation: synthetic data

The seed-42 expert was trained a second time without synthetic sentences (3,500 training sentences, early stop at epoch 4).

| Test set | Metric | With synthetic | Without |
|---|---|---|---|
| Corpus test | accuracy | 96.19% | 96.04% |
| Corpus test | macro F1 | 77.39% | 76.18% |
| Corpus test | mixed_ru-kz F1 | 22.43% | 20.00% |
| Held-out chats | accuracy | 86.96% | 86.45% |
| Held-out chats | macro F1 | 60.39% | 60.39% |
| Held-out chats | mixed_ru-kz F1 | 6.06% | 4.35% |

![Ablation](../figures/ablation_synthetic.png)

With one seed, no confidence interval and 15 and 31 mixed examples in the test sets, these differences are within what a change of seed can produce. The honest conclusion is that no measurable benefit was demonstrated.

### 11.6 Effect of the improved XLM-R recipe

Head-only warm-up with a higher class-weight exponent did not help: corpus macro F1 fell from 81.43% to 80.06% and accuracy from 96.05% to 95.66%, while real-text accuracy rose by 0.42 points (83.76% to 84.18%) with macro F1 within 0.2 points. The two XLM-R variants are not distinguishable from one run each.

### 11.7 Latin-script check

A small hand-written set of 20 phrases (61 Latin-script tokens). Accuracy is 90.16% without the Latin rules and 91.80% with them. Five words remain wrong: "nomerim" (gold kz, predicted mixed_ru-kz; its gold label should be reviewed), "pozhaluysta" twice (gold ru, predicted mixed_ru-kz), "nomer" (gold ru, predicted ambig) and "rahmet" (gold kz, predicted ru). Transliterated Russian words with a Kazakh-looking ending are confused with `mixed_ru-kz`. The set is too small to be a benchmark.

## 12. Error analysis

Of the 9,471 real words, the baseline disagrees with the annotation on 1,538 and the improved XLM-R on 1,498 (saved to CSV files for inspection). For the expert ensemble the number of errors derived from accuracy is about 1,234. The largest sources, estimated from per-class recalls, are Kazakh words tagged as other classes (about 388 words, mostly labelled ru or ambig), `ambig` words (about 495 missed) and `mixed_ru-kz` (29 of 31 missed). These counts are derived from recall; exact confusion pairs were not measured.

- **Why Kazakh recall is low on real text.** The real-text set is only 7.7% Kazakh, its Kazakh often has simplified spelling or is Latin-written, and the training corpus is formal. This is a data-shift problem, not a capacity problem: the improved recipe and the ensemble changed Kazakh F1 by no more than 0.03.
- **ambig.** The label depends on annotator judgement (brands, shared forms). Its F1 is 0.65-0.69 on the corpus but 0.16-0.20 on real text, where the annotation of ambiguity differs from the training corpus. The model cannot know such conventions from the word alone.
- **mixed_ru-kz.** On the corpus test the ensemble finds 12 of 15 mixed words but produces about 79 false positives; on real text it finds 2 of 31. Mixed forms are rare in natural data (622 natural rows against 4,989 synthetic) and the synthetic examples did not transfer.
- **Annotation noise.** Part of the disagreement may be label noise; the ensemble accuracy against cleaned tags is 87.01% against 86.97%, so the cleaning corrects few tags.

## 13. Intent classification (Task B)

The intent model was built and evaluated in version 2 of the notebook and was not retrained in version 3.

### 13.1 Labels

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

### 13.2 Data

- File `intents_labeled.csv` with the columns `text`, `intent` and `score`: 2,949 labelled messages after duplicate removal (no duplicates found).
- Messages come from the same Google Play reviews (Kazakh and Russian). Intents were found with clustering and keyword pre-labelling and then checked and labelled by hand.
- A rule relabels `feedback_other` messages with score 5 and a word of thanks (for example "спасибо", "рахмет") as `positive_praise`.
- Stratified split 70% / 15% / 15%: train 2,063, validation 443, test 443 messages. Validation is used for choosing the learning rate and the best checkpoint; the test set is used once, for final numbers.

### 13.3 Model and training

- KazRusCSW-mbert with a new 11-class sentence classification head (`BertForSequenceClassification`), Hugging Face `Trainer`.
- Class-weighted cross-entropy (weights from the training labels) with label smoothing 0.05; AdamW, weight decay 0.01, linear warm-up (10% of steps), effective batch size 16, up to 12 epochs, early stopping with patience 3 on validation macro F1.
- Learning-rate search with seed 42:

| Learning rate | Best validation macro F1 |
|---|---|
| 1e-5 | 0.618 |
| 2e-5 | 0.656 |
| 3e-5 | 0.683 |

- The best value (3e-5, the largest in the grid, so higher values were not tried) was used for four more seeds (123, 7, 2024, 99). The final prediction is the argmax of the mean of the five probability vectors.

### 13.4 Results

![Intent results](../figures/intent_results.png)

Test set, 443 messages:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Single models (5 seeds) | 67.04% to 70.88% | 64.44% to 69.31% |
| Ensemble of 5 | 72.46% | 70.36% |

Ensemble macro precision 72.58%, macro recall 69.83%, weighted F1 72.35%. Validation of the ensemble (used for selection): accuracy 72.46%, macro F1 69.79%. The most frequent single class, app_bug, is 24.2% of the test messages (the majority-class accuracy).

Per class, ensemble (F1, support): login_account .800 (39), network_connection .800 (38), support_complaint .764 (27), feature_request .750 (64), app_bug .749 (107), tariff_services .735 (59), order_delivery .676 (35), refund .667 (16), positive_praise .667 (8), payment_transfer .625 (15), feedback_other .508 (35).

Observations:

- Averaging five models improves on every single model (by 1.6-5.4 points of accuracy).
- The weakest class is `feedback_other`, a deliberately vague category. `payment_transfer`, `refund` and `positive_praise` have only 8-16 test messages, so their numbers are noisy.
- Confusion between `feedback_other`, `support_complaint` and specific intents is plausible but was not measured, because Task B predictions were not saved.
- The relabelling rule was designed by looking at the training data, and the test set is small (no confidence intervals). Task B was run in the earlier notebook version, and no text-level leakage was measured beyond duplicate removal.

### 13.5 Known issue

After loading the best checkpoint at the end of training, the library reports LayerNorm weights as unexpected and missing keys (`gamma` and `beta` against `weight` and `bias`), so these weights may stay at the last epoch instead of the best one. A fix is to keep the best state in memory with a callback and load it after training. It has not been applied to the saved models, so the numbers above are measured on the models as they were trained.

## 14. Deployment

- **Notebook.** The full pipeline (data loading, leakage checks, augmentation, baseline, improved model, experts, ablation, ensemble, evaluation, intent classifier) is one Kaggle notebook (`langswitch-version-3`). The dataset is attached as a Kaggle dataset. Tokens and secrets are read from Kaggle Secrets and never stored in cells.
- **Models and demo.** Weights are stored in private Hugging Face repositories (account `AknURRR`). A Gradio Space (`app.py`) runs the ensemble: it splits the input by whitespace, runs three token experts, applies the same rules as in the notebook and shows the tag, the confidence (mean probability of the voted tag over the experts) and the subword pieces of each word. It also averages the probabilities of the five intent models and shows the most likely intent.
- **Secrets.** The Space reads `HF_TOKEN` from its secrets and never from the code. Repositories and the Space are private unless the owner makes them public.
- **Repository.** README, this documentation, `requirements.txt`, the Space application and the figures.

## 15. Limitations and risks

1. **Class imbalance.** Russian, Kazakh and universal tokens dominate; English, `ambig`, `other` and natural `mixed_ru-kz` are rare.
2. **Synthetic data.** 88.9% of `mixed_ru-kz` rows are synthetic, without sentence context and not fully verified; the ablation shows no demonstrated gain.
3. **Heterogeneous subsets.** Sources differ markedly in composition; English occurs only in later subsets.
4. **Missing metadata.** 141 messages have no source value, one token is missing, and the platform of each message is not recorded.
5. **Annotation reliability.** A double-annotation flag exists but no agreement statistic; pre-annotation may bias annotators.
6. **Ambiguity of `univ`.** It is mostly punctuation, so accuracy and macro F1 including it are inflated.
7. **Token-index gaps and label consistency** (see Section 6).
8. **Representativeness.** Public reviews, Telegram posts and YouTube comments do not represent all language use in Kazakhstan. The model is trained on app reviews; other text (news, slang-heavy social media, long documents) may behave differently.
9. **Small evaluation sets for rare classes.** `mixed_ru-kz` has 15 and 31 test words; Task B classes have 8-107 messages. No confidence intervals were computed; report such scores as observations, not results.
10. **Single run and single GPU.** Most comparisons are from one run with seed 42; the XLM-R variants and the ablation could change with other seeds.
11. **Model selection on the held-out set.** Its scores are slightly optimistic.
12. **Kazakh in chats.** Kazakh recall on real text is below 0.50, so a downstream filter may miss Kazakh text. Dialects and spelling variants of Latin-script Kazakh are covered by only three transliteration styles.
13. **No classical baseline.** A TF-IDF or character n-gram baseline was not run.
14. **Not measured.** Confusion matrices, validation loss, parameter counts, bootstrap intervals, per-seed corpus metrics other than seed 42, the exact GPU model, the scikit-learn version, the Task B confusion matrix and inference latency.

Before the dataset is used as a benchmark, a final quality-control pass should validate the missing token, review the synthetic forms with a native speaker, resolve the repeated-text discrepancy between the dataset card and the audit, confirm the source metadata and verify the integrity of the splits. Suggested next steps: save predictions and compute confusion matrices, add confidence intervals and several seeds, measure inter-annotator agreement, annotate more natural `mixed_ru-kz` and Kazakh examples from real text, add a classical baseline, and test the two tasks together.

## 16. Ethical considerations

- The source material is public user-generated content. Public availability does not remove privacy or consent considerations. Direct identifiers were masked, but rule-based masking can miss indirect ones such as names or distinctive personal details.
- Do not try to re-identify authors, and do not infer personal attributes such as identity, ethnicity or nationality from language use.
- Respect the terms of the original platforms and applicable laws. Apply an additional privacy review before redistributing raw message text. The repository does not contain raw data.
- Do not treat the dataset as representative of all speakers in Kazakhstan, and do not use token labels as intent labels.
- The data may contain informal, offensive or sensitive language. Language-identification systems can treat underrepresented varieties unequally (Latin-script Kazakh, mixed forms); the results show this directly. The system must not be used for decisions about people, and its output is a tool for analysis, not ground truth.
- The project uses no large language model, which also avoids sending user text to external services.

## 17. Reproducibility

- Seeds: 42 for data splits and baseline models; experts use 42, 7 and 2024; Task B uses 42, 123, 7, 2024 and 99.
- Software: Python 3.13, PyTorch 2.11.0 (CUDA 13), Transformers 5.20.2. Requirements are in `requirements.txt`. Hardware: a single T4-class NVIDIA GPU.
- The whole notebook runs in about 26 minutes (1,580 s). GPU non-determinism and library versions can change the last digits.
- Steps: attach the dataset with `token_dataset_merged_with_synthetic.csv`, turn on GPU and Internet, add the secret `HF_TOKEN` (the mBERT checkpoint is gated), then run all cells.
- Switches in the configuration cell: `USE_SYNTHETIC`, `SYNTH_MAX`, `RUN_ABLATION`, `RUN_INTENTS`.
- Outputs: a zip archive with the three expert models, CSV files with disagreements between the models and the annotation, and the printed summary of all metrics.

## 18. Version history

| Version | Main changes |
|---|---|
| 1 | First pipeline: XLM-R baseline on the corpus, 8 classes; annotated chat messages were used both for training and for the final check, so its chat numbers were too optimistic |
| 2 | Chat messages split by message into train and held-out, Latin transliteration and two Latin rules, 3-seed expert ensemble, intent classifier (5 seeds), zip archives of the models |
| 3 | New merged token dataset with rare classes added, 7 classes, Latin-script handling, two separate test sets, class-wise results, synthetic-data ablation, intents switched off |

What changed in version 3:

1. **Rare classes.** The original KazRusCSW corpus has very few examples of the rare classes. We added annotated chat messages (with real English) and synthetic `mixed_ru-kz` examples; `skz` was merged into `kz` and `mixed_kz-ru` does not occur.
2. **Latin-script Kazakh.** Transliterated training copies, relabelling of 29 Latin Kazakh words wrongly tagged English, and two Latin-script rules.
3. **Better evaluation.** Two separate test sets not used for training or selection, class-wise reporting and an ablation.

Results of version 2 (for reference only; different class set of 8 and 9 classes and a different held-out chat split, so they are not comparable with version 3):

| Model | Corpus test accuracy | Corpus test macro F1 | Held-out chats accuracy |
|---|---|---|---|
| XLM-R baseline | 95.42% | 73.59% | 91.10% |
| XLM-R improved | 93.99% | 69.94% | 90.47% |
| Expert ensemble | not measured | not measured | 92.16% |

## 19. Glossary

| Term | Meaning |
|---|---|
| Code-switching | Using two or more languages in one message |
| Token | Here: one word, number or punctuation mark |
| Subword | Piece of a word produced by the model tokenizer |
| Head | The last layer on top of the encoder that outputs class scores |
| Fine-tuning | Training a pretrained model further on our task |
| Seed | Number that fixes randomness; different seeds give slightly different models |
| Ensemble | Several models whose answers are combined |
| Macro F1 | Average of the F1 of all classes; every class has the same weight |
| Held-out set | Data never used for training or for choosing settings |
| Data leakage | The same or very similar data appears in both training and test sets |
| Ablation | Experiment that removes one component to measure its effect |
| Transliteration | Writing words of one alphabet with the letters of another |
| PII | Personally identifiable information (phones, e-mails, IDs) |
| Deduplication (dedup) | Removing repeated texts |
