# MedNER: Biomedical Named Entity Recognition with Specialized Transformers

An **individual end-to-end NLP project** fine-tuning and benchmarking general and domain-specific Transformer models (**BERT**, **BioBERT**, **ClinicalBERT**, and **PubMedBERT**) for clinical entity extraction on the UMLS-annotated **MedMentions** corpus.

## Methodology
- **Dataset:** `geraldamasi/medmentions-ner` (subset of MedMentions with UMLS semantic types in BIO format).
- **Sub-token Alignment:** Handled WordPiece sub-tokenization with sliding-window chunking (`max_length=512`, `stride=128`), labeling the first sub-token of each word and masking subsequent sub-tokens with `-100` in the loss function.
- **Controlled Benchmarking:** Fixed hyperparameters across all runs (`lr=2e-5`, `batch_size=16`, `epochs=6`, `weight_decay=0.01`) to isolate architecture and label-granularity effects.
- **Tasks Evaluated:**
  1. Binary UMLS medical entity detection (`B-MED` / `I-MED` / `O`) using BERT base (**0.7004 F1**, **0.8783 Accuracy**).
  2. Multi-class semantic group classification across 4 Transformer backbones.
  3. Semantic granularity ablation (8, 11, and 15 NLM-standard semantic groups) with BioBERT.

## Experimental Results

### 1. Backbone Comparison (11 Semantic Groups)

| Model | Pre-training Domain | Precision | Recall | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| BERT base | General English (Wiki/Books) | 0.5518 | 0.6153 | 0.5818 | 0.8135 |
| ClinicalBERT | Clinical Notes (MIMIC-III) | 0.5685 | 0.5988 | 0.5833 | 0.8163 |
| PubMedBERT | Biomedical from scratch | 0.5930 | 0.6394 | 0.6153 | 0.8256 |
| **BioBERT** | **BERT + PubMed/PMC** | **0.5995** | **0.6481** | **0.6229** | **0.8285** |

### 2. Semantic Granularity Ablation (BioBERT)

| Semantic Grouping | Precision | Recall | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **8 Consolidated Groups** | **0.7306** | **0.7522** | **0.7412** | **0.8521** |
| 11 Custom Groups | 0.5995 | 0.6481 | 0.6229 | 0.8285 |
| 15 NLM Standard Groups | 0.6982 | 0.7163 | 0.7071 | 0.8381 |

**Key Findings:**
- **BioBERT** outperformed PubMedBERT by retaining general English grammatical knowledge (crucial for long multi-word entity boundaries) while adding biomedical vocabulary.
- Aligning labels with the **15 NLM standard groups** outperformed a smaller but more ambiguous 11-group mapping (+0.084 F1), showing that semantic coherence matters as much as class count.

![Training vs Validation Loss](assets/loss_curve.png)

## Technical Report
The full 5-page technical report detailing the methodology, UMLS semantic mappings, and error analysis is available in Basque: [Full Report (PDF, Basque)](docs/MedNER_report_eu.pdf).

## Tech Stack
- **NLP & Deep Learning:** Python, PyTorch, HuggingFace `transformers`, `datasets`, `evaluate`, `seqeval`

## Author
Individual project by **Aritz Fontan** (BSc in Artificial Intelligence, UPV/EHU).
