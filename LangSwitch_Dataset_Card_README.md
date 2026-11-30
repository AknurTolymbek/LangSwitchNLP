# LangSwitch Dataset Card

## 1. Dataset Overview

**LangSwitch** is a token-level language identification dataset designed for multilingual and code-switched user-generated text in the Kazakhstan digital environment. It focuses on messages containing Kazakh, Russian, English, and combinations of these languages, including Russian-origin words with Kazakh grammatical suffixes.

The dataset supports research and development of language identification systems for informal, noisy, and multilingual text. It is intended to help models recognize language variation at the token level rather than assigning only one language label to an entire message.

This card describes the token-level dataset stored in `token_dataset_merged_with_synthetic.csv`. It does **not** describe the separate message-level intent-classification task.

### Main characteristics

- **Task:** token-level language identification
- **Domain:** user-generated digital text and customer-support-related language
- **Languages:** Kazakh, Russian, and English, with additional labels for mixed, ambiguous, universal, and other tokens
- **Annotation unit:** token
- **Format:** CSV
- **Total records:** 112,048 token rows
- **Unique messages:** 9,353

## 2. Intended Use

### Suitable uses

- Token-level language identification in Kazakh–Russian–English multilingual text
- Research on code-switching and mixed-language user-generated content
- Analysis of informal spelling, transliteration, and language contact
- Training and evaluation of token-classification models, subject to the split and quality limitations described below
- Linguistic analysis of Russian-origin stems combined with Kazakh suffixes

### Out-of-scope uses

- Treating this dataset as a general-purpose corpus representative of all speakers or all communication in Kazakhstan
- Inferring a person's identity, ethnicity, nationality, or other personal attributes from language use
- Using token labels as message-level intent labels
- Assuming that the synthetic examples represent naturally occurring language frequencies

## 3. Data Sources

The wider collection process gathered publicly available user-generated text from three source types:

1. **Google Play reviews** from 26 Kazakhstan-focused applications. Reviews were collected using `google-play-scraper`, with Kazakhstan selected as the country and Russian (`ru`) and Kazakh (`kk`) as interface-language settings. Collection used newest and most relevant sorting and separate rating-based queries.
2. **Public Telegram channels and chats**, collected using Telethon.
3. **YouTube comments**, collected using YouTube Data API v3 from 10 videos.

### Google Play applications

The application list included Kaspi, Halyk, Beeline, Activ, Freedom, Alatau City Bank, Forte, Bereke, Eurasian, BCC, Tele2, Altel, IZI, Wolt, Glovo, Yandex, inDrive, Chocofood, Qajet, Green SM, Magnum, Arbuz, Technodom, Krisha, Kolesa, and eGov.

### Public Telegram sources

The collected public channels included:

- `@halykbankkaz`
- `@kolesakz_official`
- `@krishakz_official`
- `@Freedom_Finance_Kazakhstan_Bank`
- `@forte`
- `@kbtu_reviews`
- `@sstoriesskk`

### YouTube

Comments were collected from 10 videos using YouTube Data API v3. The initial YouTube collection contained 16,534 comments.

The broader collection pipeline recorded approximately 184,900 raw texts, 145,739 texts after filtering, and 137,612 after deduplication. These are **collection-pool counts**, not the number of annotated token rows in the final CSV.

## 4. Data Processing

The broader collection and preparation pipeline consisted of the following stages:

1. **Collection:** gather public reviews, messages, and comments from the sources described above.
2. **Filtering and cleaning:** retain texts within the selected length and alphabetic-content criteria.
3. **Personal-information handling:** mask or remove phone numbers, identification numbers, email addresses, links, and usernames.
4. **Deduplication:** remove exact duplicates and duplicates identified using a normalized text key.
5. **Candidate mining:** identify potentially informative examples, especially rare and code-switched forms.
6. **Pre-annotation:** generate candidate labels using lexicons and heuristic rules.
7. **Manual annotation and review:** correct pre-tags and assign final token labels.
8. **Merging:** combine the prepared data sources and synthetic candidates into the CSV described in this card.

### Cleaning details

The documented filtering criteria included:

- Text length between 15 and 400 characters
- At least 60% letters
- Exact duplicate removal
- A normalized comparison key created by lowercasing, removing non-alphanumeric characters, and collapsing whitespace

Original capitalization and punctuation were retained in the text used for annotation. Stopword removal and lemmatization were not applied.

### Tokenization

Text was tokenized into words, numbers, and punctuation. For model-oriented tokenization, the first subword received the token label. Long messages were chunked to a maximum of 126 subwords.

`pymorphy3` was used for candidate mining; it was not used to transform the final model input.

## 5. Label Taxonomy

The current CSV contains seven labels.

| Label | Meaning |
|---|---|
| `kz` | Kazakh token |
| `ru` | Russian token |
| `en` | English token |
| `mixed_ru-kz` | Russian-origin stem combined with a Kazakh suffix |
| `ambig` | Token whose language cannot be assigned reliably from the available context or whose form is ambiguous |
| `univ` | Universal or language-neutral token, such as forms commonly shared across languages |
| `other` | Token belonging to a language outside the main target set, for example Uzbek, Azerbaijani, or Polish |

### Important taxonomy notes

- Simplified Kazakh orthography is included under `kz`; it is not a separate final label.
- The current taxonomy uses `mixed_ru-kz`. The earlier `mixed_kz-ru` label is not part of the current final taxonomy.
- `skz`, which appeared in an earlier stage, is not part of the current final taxonomy.
- `other` is retained for non-target foreign-language tokens.
- Brand names and other forms that cannot be confidently assigned may be marked `ambig`, depending on context.

### Mixed Russian–Kazakh forms

`mixed_ru-kz` is used for a Russian-origin stem with a Kazakh grammatical suffix. Examples of the intended pattern include forms such as `банкте` and `картаны`.

This label captures within-token morphological mixing and is distinct from a message that simply contains separate Russian and Kazakh words.

## 6. Dataset Statistics

The CSV contains **112,048 token rows** and **9,353 unique message IDs**.

### Label distribution

| Label | Token rows | Share |
|---|---:|---:|
| `ru` | 41,675 | 37.19% |
| `kz` | 34,503 | 30.79% |
| `univ` | 21,812 | 19.47% |
| `mixed_ru-kz` | 5,611 | 5.01% |
| `ambig` | 3,313 | 2.96% |
| `en` | 2,992 | 2.67% |
| `other` | 2,142 | 1.91% |
| **Total** | **112,048** | **100%** |

The distribution is imbalanced: Russian, Kazakh, and universal tokens account for most rows, while English, ambiguous, other, and mixed tokens are less frequent.

### Annotation-source distribution

| `annotation_source` | Token rows | Unique messages |
|---|---:|---:|
| `kazruscsw_train` | 61,599 | 2,566 |
| `kazruscsw_test` | 15,476 | 642 |
| `heldout_random_test` | 9,471 | 400 |
| `sheet_1` | 7,665 | 234 |
| `sheet_2` | 7,389 | 233 |
| `synthetic_candidate_v2` | 4,520 | 4,520 |
| `annotation_cleaned` | 2,954 | 148 |
| `synthetic_candidate` | 469 | 469 |
| `sheet_2_reclassified_ambig` | 1 | 1 |
| Missing source value | 2,504 | 141 |

The `kazruscsw_train` and `kazruscsw_test` subsets correspond to the earlier KazRusCSW-G-T data: 2,566 training messages and 642 test messages in this merged file.

The CSV also contains a separate random held-out subset of 400 messages.

### Synthetic data

There are **4,989 synthetic token rows** in total:

- `synthetic_candidate_v2`: 4,520 rows
- `synthetic_candidate`: 469 rows

All rows from these two sources are labeled `mixed_ru-kz`. They represent 4.45% of all token rows. The remaining 107,059 rows (95.55%) are non-synthetic according to the source labels.

The synthetic candidates were created to increase coverage of Russian-origin stems with Kazakh suffixes. The v2 set contains one token per message, with message IDs beginning at 400000. Candidate bases were mined partly with `pymorphy3` and partly added manually from domain vocabulary.

The documented suffix groups include case, plural, possessive, predicative, and verb-form patterns. Vowel harmony and consonant assimilation were considered during generation. Each base was limited to at most three generated uses, and capitalization variants were included.

**Important:** synthetic forms have not all been verified by a native speaker. Some generated examples may be linguistically questionable. Synthetic rows should therefore be reviewed before being treated as fully validated gold-standard data.

## 7. Annotation Procedure

The annotation workflow used Google Sheets and pre-annotation to support manual labeling.

- Candidate labels were generated using lexicons and heuristic rules.
- Heuristics included Kazakh-specific letters, Latin-script tokens in Cyrillic text, and known forms.
- Brand names could be pre-tagged as ambiguous.
- Annotators reviewed and corrected the pre-tags rather than treating them as final labels.
- Every eighth message was selected for double annotation according to the documented procedure.

The CSV contains a `double_annotate` field, with 2,534 token rows marked with the value `1`. This field records the double-annotation flag; it does not by itself provide an inter-annotator agreement score.

No Cohen's kappa or other agreement statistic is reported in this card because a verified value is not available in the inspected CSV.

## 8. CSV Structure

The file `token_dataset_merged_with_synthetic.csv` contains the following columns:

| Column | Description |
|---|---|
| `message_id` | Identifier of the source message or synthetic example |
| `token_index` | Position of the token within the message |
| `token` | Token text |
| `tag` | Final token-level language label |
| `pred_tag` | Prediction or auxiliary tag field; not the ground-truth label |
| `note` | Optional annotation note |
| `double_annotate` | Indicator for records marked for double annotation |
| `message_text` | Original message text, where available |
| `annotation_source` | Source or processing subset associated with the record |

### Field cautions

- `tag` is the target label for token-level language identification.
- `pred_tag` is populated for only part of the file and must not be substituted for `tag`.
- `message_text` is not repeated consistently for every token row; its absence on a row does not necessarily mean the message text is unavailable elsewhere in the dataset.
- Some rows have no `annotation_source` value. The missing source should not be inferred.
- One row has a missing `token` value and should be checked during quality control.

## 9. Splits and Evaluation Considerations

The CSV includes several source-defined subsets:

- `kazruscsw_train`: 2,566 messages
- `kazruscsw_test`: 642 messages
- `heldout_random_test`: 400 messages

The `kazruscsw_train` and `kazruscsw_test` subsets have no shared `message_id` values in the inspected CSV.

The random held-out subset is separately identified by `annotation_source`. Before using the merged CSV for model evaluation, users should verify that all message-level splits are mutually exclusive and that no synthetic or derived examples leak into evaluation data.

Do not create a random token-level split: tokens from the same message should remain in the same split. For a reliable evaluation, split by `message_id` and document the exact split construction.

The presence of source labels such as `kazruscsw_test` and `heldout_random_test` does not, on its own, prove that every possible cross-source or near-duplicate leakage check has been completed.

## 10. Known Limitations and Quality Checks

The following limitations were identified during inspection of the current CSV:

1. **Class imbalance:** `ru`, `kz`, and `univ` dominate the dataset. Rare classes may require careful sampling and per-class evaluation.
2. **Synthetic-data quality:** all 4,989 synthetic rows are labeled `mixed_ru-kz`, and some forms may need native-speaker review.
3. **Missing source metadata:** 2,504 token rows (141 messages) have no `annotation_source` value.
4. **Incomplete message-text repetition:** `message_text` is not populated on every token row. Only six message IDs have no message text anywhere in the inspected file.
5. **Missing token value:** one row has a missing `token` field.
6. **Auxiliary predictions:** `pred_tag` is missing for most rows and should not be interpreted as the gold label.
7. **Double annotation:** the flag is present, but a verified inter-annotator agreement statistic is not available in this file.
8. **Duplicate-text review:** a normalized-text audit found repeated message texts across different message IDs. The repeated groups observed in this audit were within the same source; this is a quality-control signal, not evidence of cross-split leakage by itself.
9. **Representativeness:** public reviews, Telegram posts, and YouTube comments do not represent all language use in Kazakhstan.

A final quality-control pass should validate missing tokens, review synthetic forms, inspect repeated messages, confirm source metadata, and verify split integrity before model training or benchmark publication.

## 11. Ethical Considerations

The source material consists of publicly accessible user-generated content. Public availability does not eliminate privacy or consent considerations.

The collection process included masking or removing direct personal identifiers such as phone numbers, identification numbers, email addresses, links, and usernames. Users of the dataset should:

- Avoid attempting to re-identify authors.
- Avoid using the data to infer sensitive personal attributes.
- Follow the terms and policies of the original platforms and applicable laws.
- Apply additional privacy review before redistributing raw message text.
- Consider whether excerpts in publications or demos could expose an individual or account.

The dataset may contain informal, offensive, or otherwise sensitive user-generated language. It should be handled with appropriate safeguards.

## 12. Reproducibility

The documented workflow used the following tools and services:

- Python
- `google-play-scraper` for Google Play reviews
- Telethon for public Telegram sources
- YouTube Data API v3 for YouTube comments
- `pymorphy3` for candidate mining
- Google Sheets for manual annotation

The dataset card records the processing and annotation workflow at a high level. Exact reproducibility may require the original collection scripts, source query settings, annotation guidelines, and versioned intermediate files.

## 13. Citation

If you use this dataset, cite the LangSwitch project and the dataset version or repository release from which the file was obtained. Add a formal citation here once the project has a stable publication, DOI, or repository release.

## 14. Summary

`token_dataset_merged_with_synthetic.csv` contains 112,048 token-level records across 9,353 message IDs and seven labels. It combines source-defined subsets, manually annotated material, and 4,989 synthetic `mixed_ru-kz` candidates. The dataset is intended for token-level language identification in Kazakh–Russian–English digital text, with particular attention to code-switching and Russian-origin stems carrying Kazakh suffixes.

The dataset is useful as a research resource, but its class imbalance, synthetic examples, missing metadata, and evaluation-split requirements should be considered before training or benchmarking models.
