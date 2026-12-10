# Final results summary (Steps 7 to 9)

All scores are Aspect + Sentiment F1 on the 232 held-out gold test reviews (12 categories) unless stated. Files are in `results/step8_step9/`.

## 1. More verified data helps
| Model | Gold only (668) | Gold + verified (3,651) |
|---|---|---|
| TF-IDF + LR | 0.494 | 0.567 |
| XLM-R (3 seeds, mean ± SD) | 0.481 ± 0.005 | 0.608 ± 0.015 |

Detection F1 (XLM-R): 0.562 → 0.676. Macro F1: 0.434 → 0.551. Without the Overall category, XLM-R reaches 0.595 ± 0.013.
Files: `tfidf_gold_vs_extended.csv`, `xlmr_gold_vs_extended_all.csv`, `per_seed/*.json`.

## 2. Per-aspect F1 (XLM-R extended, mean of 3 seeds; test mentions in brackets)
Refund_Return 0.86 (22), Price_Charges 0.74 (39), Customer_Support 0.73 (15), Delivery 0.70 (53), Overall 0.64 (89), Offers_Discounts 0.63 (24), Product_Quality 0.49 (34), App_Experience 0.45 (58), Payment_Wallet 0.44 (13), Availability 0.39 (13), Packaging 0.38 (7), Wrong_Missing_Item 0.16 (11).
Aspects with few examples are unstable.

## 3. Aspect-aware retriever
| | General encoder | Aspect-aware encoder |
|---|---|---|
| Nearest review shares aspect | 0.487 | 0.677 |
| Nearest shares aspect + sentiment | 0.405 | 0.603 |
| P@3 aspect + sentiment | 0.371 | 0.575 |

Silhouette (3,053 labelled reviews, includes training reviews): -0.018 → 0.066. Files: `retrieval_before_after.csv`, `silhouette.json`, `figures/embedding_map_2d.png`, `embedding_map_3d.html`.

## 4. RAG fusion (negative result)
Best λ on validation was 1.0 for both encoders, so fusion did not beat the classifier alone (test F1 0.589 for the best-validation checkpoint). File: `rag_fusion.json`.

## 5. Token saving by clustering
Two apps (Meesho, Shopsy), 118 reviews each. GPT tokenizer, mean of the two apps:
| k | Tokens (full → clustered) | Saved | Fidelity (cluster / random) |
|---|---|---|---|
| 5 | 5,120 → 246 | 95% | 0.79 / 0.45 |
| 10 | 5,120 → 517 | 90% | 0.85 / 0.67 |
| 20 | 5,120 → 942 | 82% | 0.92 / 0.84 |
| 40 | 5,120 → 1,901 | 63% | 0.92 / 0.93 |

Clusters help most at small k; by k = 40 random reviews match them. File: `token_saving_results.csv`.

## 6. Pseudo-labels
741 unlabelled Hinglish reviews scored; 567 kept at confidence ≥ 0.85 (642 at 0.7, 594 at 0.8, 534 at 0.9, 475 at 0.95). Machine-labelled only; not used for testing. File: `pseudo_labelled_reviews.csv`.

## How to reproduce
1. Run `notebooks/step7_to_9_colab/08_...` (Colab GPU) or `notebooks/kaggle/08_...` (Kaggle GPU) with the data in `data/`.
2. Run the matching `09_...` notebook in the same session (it needs the saved models from step 8).
Trained checkpoints (about 1.5 GB) are not in the repo; the notebooks recreate them.
