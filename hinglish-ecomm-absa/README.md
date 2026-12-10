# Hinglish E-commerce ABSA

**Aspect-Based Sentiment Analysis of Code-Mixed Hinglish E-commerce Reviews: A Dataset, Benchmark Models, and an Explainable, Retrieval-Aware Pipeline**

B.Tech Project
Team: Arpita, Harsh, Punit

---

## What this is

Indian shoppers write app reviews mixing Hindi and English in one sentence ("Hinglish"), for example:

> *"delivery fast thi but product ki quality bekar hai"*

Most sentiment tools give this ONE label for the whole review. We instead find **every topic** a review discusses and give **each one its own sentiment** — Delivery: Positive, Product Quality: Negative — because that's what a business can actually act on.

This repo contains:
- **A labelled dataset** of 4,001 real Hinglish e-commerce reviews across 15 apps, with 12 aspect categories (1,018 core gold reviews plus 2,983 verified extension reviews)
- **An annotation study**: guidelines, a pilot agreement round, a revision, and a final agreement round
- **Benchmark models**: TF-IDF baseline, fine-tuned XLM-R (3 seeds, gold vs extended data), fine-tuned MuRIL
- **Explainability** (SHAP), an **aspect-aware retriever**, a **RAG fusion** test, **embedding maps** and **token saving by clustering**, evaluated honestly
- **An interactive dashboard** turning results into business-readable insights

## Repository structure

| Folder | Contents |
|---|---|
| `data/` | The final labelled dataset + a data card describing it |
| `annotation/` | Guidelines (v1 → v2), agreement scores, raw label files |
| `notebooks/` | Steps 1-6 (Colab), `step7_to_9_colab/` (scrape more data, retriever + RAG, vectors + tokens) and `kaggle/` (same Steps 8-9 for Kaggle) |
| `results/` | Model metrics, learning curve, figures; `step8_step9/` holds the final gold-vs-extended, retrieval, RAG, silhouette and token-saving results |
| `dashboard/` | ReviewSaar: the interactive dashboard (single HTML file, works offline; runs a TF-IDF model in the browser) |
| `report/` | Mid-term progress report |
| `slides/` | B.Tech presentation draft (in progress) |
| `docs/` | Extended project notes and Q&A reference |

## Key results (232-review held-out test set)

Aspect + Sentiment F1, 12 categories. XLM-R is the mean ± SD over 3 seeds.

| Model | Gold data only (668 train) | Gold + verified data (3,651 train) |
|---|---|---|
| TF-IDF + Logistic Regression | 0.494 | 0.567 |
| XLM-R base | 0.481 ± 0.005 | **0.608 ± 0.015** |
| MuRIL (earlier run) | 0.323 ± 0.092 | not re-run |

- **Aspect-aware retriever** (contrastive fine-tuning of multilingual MiniLM): the nearest labelled review shares both aspect and sentiment for 60.3% of test reviews, up from 40.5% with the general encoder. P@3 rises from 0.371 to 0.575.
- **RAG fusion** (blending neighbour votes with the classifier): no gain. The best weight on the classifier was 1.0 for both encoders, so test F1 stays at 0.589 (best-validation checkpoint). The retriever is used for explanations and for clustering instead.
- **Token saving** (cluster, send one representative per cluster): about 90% fewer tokens at k = 10 and 82% at k = 20, with fidelity 0.85 and 0.92 against 0.67 and 0.84 for random reviews of the same count. Tested on two apps with 118 reviews each, so indicative.
- **Weak aspects:** Wrong_Missing_Item (F1 0.16), Packaging, Availability and Payment_Wallet have few examples. Per-aspect numbers are in `results/step8_step9/per_seed/`.

Annotation agreement improved from κ 0.55 to 0.68 after the guideline revision. Full details: `docs/RESULTS_SUMMARY.md`.

## Dataset summary

- **4,001** verified reviews: 1,018 core gold reviews (668 train / 118 validation / 232 test) plus 2,983 extension reviews used for training only. Validation and test are held out and never used for training.
- Extension labels: LLM-assisted pre-annotation, then every row checked and corrected by team annotators against the written guideline (about 12% of rows were corrected). The 567 reviews in `results/step8_step9/pseudo_labelled_reviews.csv` are machine-labelled only and are kept separate.
- **15** apps: 12 shopping/quick-commerce platforms + 3 D2C brands
- **12** aspect categories: Delivery, Price_Charges, Offers_Discounts, Product_Quality, Availability, Wrong_Missing_Item, Refund_Return, Payment_Wallet, Customer_Support, App_Experience, Packaging, Overall
- Collected via [google-play-scraper](https://github.com/JoMingyu/google-play-scraper); only review text, star rating, and timestamp were kept (no usernames/photos)
- See `data/DATA_CARD.md` for full column definitions and our data-release policy

## Quick start

```bash
# View the dataset
import pandas as pd
df = pd.read_csv("data/final_dataset.csv")

# Reproduce experiments
# Open notebooks/06_final_experiments.ipynb in Google Colab (T4 GPU recommended)

# View the dashboard
# Open dashboard/index.html in any browser — no server needed
```

## Live inference dashboard

The dashboard looks up saved predictions offline; new reviews need the trained checkpoint and API. In `notebooks/06_final_experiments.ipynb`, **“Load best model for explanation”** exports the validation-selected model and tokenizer to `SAVE_DIR/best_model` and prints the exact path. The later **“Export final results”** cell downloads the results JSON and CSV files; it does not export model weights. Follow [`backend/README.md`](backend/README.md) to run locally, or [`deploy/zerogpu/README.md`](deploy/zerogpu/README.md) to connect the Vercel dashboard to a free Hugging Face ZeroGPU API. The public Space loads weights from a private model repository, so the dataset and annotation files stay out of the deployment. Without the live API, the site labels new-review outputs as keyword estimates. Model weights are intentionally excluded from Git.

## Status

This is ongoing work. The ZeroGPU/Vercel deployment bundle is prepared, but it still needs to be uploaded from an eligible authenticated Hugging Face account and connected to Vercel environment variables. Research work includes checking the annotation/error cases, reconciling the plan with completed experiments, and deciding whether to pursue the aspect-aware retriever or a CMF_HIT re-implementation. Students write the research paper; use the project guide for the agreed AI-assistance limits.

## Citation

If you use this dataset or code, please cite this repository (a formal citation will be added once the accompanying paper is available).

## License

Code: MIT License (see `LICENSE`). Dataset: see `data/DATA_CARD.md` for terms.
