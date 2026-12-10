# ReviewSaar dashboard

`index.html` is the whole dashboard (HTML, CSS, JavaScript and data in one file). Open it in a browser or deploy it on Vercel (`vercel.json` serves it at `/`).

- **Analyze:** reviews already in the dataset use saved XLM-R predictions. New reviews run through a TF-IDF + Logistic Regression model inside the browser (no server needed). `USE_API` in the script can switch the hosted API back on (`api/analyze.js`, needs `HF_TOKEN` and `HF_SPACE_ID`).
- **Sections:** per-aspect results, vectors (animated explainer, 3D embedding map with before/after), token savings, pseudo-labels, retrieval and RAG results, business insights, models and a review explorer.
- Numbers come from `results/step8_step9/`.
