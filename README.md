# IMDb Movie Review Sentiment Analysis Using Deep Learning (Bidirectional GRU)

An upgrade of my earlier **TF-IDF + Linear SVM** IMDb sentiment classifier to a **custom Bidirectional GRU** built with TensorFlow/Keras, served in a Streamlit app that keeps the original app's IMDb-style design.

**Result on the official 25,000-review IMDb test set:** **90.97 % accuracy / 90.94 % F1-score**, compared with 88.89 % / 88.84 % for the original TF-IDF + Linear SVM (**+2.08 accuracy points**).

---

## Project Overview

* **Task:** binary sentiment classification (Positive / Negative) of raw IMDb movie reviews.
* **Model:** an ensemble of 3 identical custom BiGRU networks. Their word embeddings are learned **only from IMDb data**: first with our own Word2Vec trained on IMDb's 50,000 unlabelled reviews, then fine-tuned during BiGRU training.
* **No** BERT/Transformers, pretrained language models, external pretrained Word2Vec/GloVe/FastText vectors, or transfer learning.
* **End-to-end model:** text cleaning, the vocabulary and sequence preparation are saved *inside* `models/sentiment_bigru.keras`, so the app passes raw review text directly to the model.

## Problem Statement

Given the raw text of a movie review, predict whether its overall sentiment is **Positive** or **Negative**, and show the model's sigmoid output score in `[0, 1]`.

## Dataset

[IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011):

| Split | Reviews | Labels | Used for |
|---|---|---|---|
| Train | 25,000 | 12,500 pos / 12,500 neg | training (19,760) + validation (5,240) |
| Test | 25,000 | 12,500 pos / 12,500 neg | **final evaluation only (used once)** |
| Unlabelled (`unsup`) | 50,000 | none | learning word embeddings (Word2Vec) |

IMDb's train and test sets contain **different movies**. The validation split therefore also keeps movies separate (`StratifiedGroupKFold` by movie id, taken from the dataset's `urls_*.txt` files), so validation scores predict test scores honestly.

The dataset is **not** stored in this repository. The notebook downloads the official archive automatically.

## Original Traditional ML Approach (Baseline)

From the original project ([vicky1332/IMDB_Movie_Review_Sentiment](https://github.com/vicky1332/IMDB_Movie_Review_Sentiment), app: [imdbtriv.streamlit.app](https://imdbtriv.streamlit.app/)):

```text
Raw review → TF-IDF (unigrams + bigrams, stop-word removal, sublinear TF) → LinearSVC (C = 1.0) → Positive / Negative
```

| Accuracy | Precision | Recall | F1-score | Confusion matrix |
|---|---|---|---|---|
| 88.89 % | 89.20 % | 88.49 % | 88.84 % | `[[11161, 1339], [1439, 11061]]` |

These numbers are kept unchanged for comparison. The original project was not modified.

## BiGRU Architecture

```text
Raw review text
 → custom_standardization   lowercase · remove HTML · "n't" → " not" · keep ! and ? · drop other punctuation
 → TextVectorization        20,000-word vocabulary (fitted on the training subset only)
 → HeadTailCrop             first 150 + last 350 tokens of long reviews, post-padded to 500
 → Embedding (20,000 × 100) initialised from IMDb-trained Word2Vec, trainable, mask_zero=True
 → SpatialDropout1D (0.4)
 → Bidirectional GRU (64 units per direction, all time steps)
 → masked Global Max Pooling ⊕ Global Average Pooling
 → Dropout (0.5) → Dense (64, ReLU) → Dropout (0.5) → Dense (1, sigmoid)
 × 3 networks (different random seeds) → average of the 3 scores → threshold 0.49 (chosen on validation)
```

Design choices:

* **Stop words are kept.** Words such as *not, never, no, but* change the meaning of a review, so they stay. Negations like *didn't* are rewritten to *did not*.
* **Head + tail cropping.** About 8 % of reviews are longer than 500 tokens. Instead of cutting off the ending, where reviewers usually give their verdict, we keep the beginning *and* the end.
* **Mask-aware pooling.** Padding positions are ignored by both pooling layers. Keras' built-in `GlobalMaxPooling1D` ignores the mask, so the project uses a small custom layer instead.

## Embedding Implementation

1. **Word2Vec, trained by us** (gensim, skip-gram, 100 dimensions, window 5, 5 epochs) on **69,760 IMDb reviews**: the 50,000 unlabelled reviews plus the *text* of the training-subset reviews (no labels). Validation and test reviews are excluded. The vectors learn meaning from context, e.g. *excellent → outstanding, exceptional, fantastic, superb*; *boring → dull, tedious, uninteresting*.
2. The **Embedding layer starts from these vectors** (100 % of the 20,000-word vocabulary was covered) and is **trainable**, so back-propagation keeps adjusting the vectors for the sentiment task during BiGRU training.

Why this matters: when embeddings were learned **from random values** using only the ~20,000 labelled reviews, the BiGRU memorised the training set and reached only ~88 % test accuracy. Unlabelled in-domain text lets the model learn word meanings without needing more labels.

## Training Workflow

1. **Split:** official training set → 19,760 train / 5,240 validation, grouped by movie (0 shared movies), stratified by label.
2. **Vocabulary:** `TextVectorization.adapt` on the training subset only.
3. **Embeddings:** Word2Vec on unlabelled reviews + training-subset text, then copied into the Embedding layer.
4. **Training:** 3 BiGRUs (seeds 42–44), Adam (lr 1e-3), binary cross-entropy, batch size 64, with
   * `EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)`
   * `ModelCheckpoint(monitor="val_loss", save_best_only=True)`
   * `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1)`
5. **Model selection (validation only):** the 3-model average (90.44 % validation accuracy) beat the best single model (90.10 %), so the ensemble was kept. The decision threshold, 0.49, was also chosen on validation.
6. **Final test evaluation:** done once, on the untouched official test set.

### Over-fitting check

EarlyStopping restored each network at the epoch with the lowest validation loss (epochs 3, 5 and 3). Measured with dropout off:

| Network | Train acc. | Validation acc. | Gap |
|---|---|---|---|
| BiGRU 1 | 94.50 % | 89.81 % | 4.69 pp |
| BiGRU 2 | 97.44 % | 90.10 % | 7.34 pp |
| BiGRU 3 | 94.50 % | 89.92 % | 4.58 pp |

The first random-embedding BiGRU reached 98.7 % training accuracy while its validation loss kept rising, a gap of about 11 points. Validation (90.50 % at the chosen threshold) and test (90.97 %) now agree closely, so the model generalises to unseen movies.

![Training history](reports/figures/training_history.png)

## Evaluation Results (official IMDb test set, 25,000 reviews)

| Metric | Score |
|---|---|
| **Accuracy** | **90.97 %** |
| **Precision** | **91.27 %** |
| **Recall** | **90.62 %** |
| **F1-score** | **90.94 %** |
| **ROC-AUC** | **0.9696** |

Confusion matrix (rows = actual, columns = predicted; order Negative, Positive):

```text
[[11416  1084]
 [ 1173 11327]]
```

![Confusion matrix and ROC curve](reports/figures/confusion_matrix_roc.png)

## Traditional ML vs BiGRU Comparison

| Metric | TF-IDF + Linear SVM | BiGRU ensemble (this project) | Difference |
|---|---|---|---|
| Accuracy | 88.89 % | **90.97 %** | **+2.08 pp** |
| Precision | 89.20 % | **91.27 %** | **+2.07 pp** |
| Recall | 88.49 % | **90.62 %** | **+2.13 pp** |
| F1-score | 88.84 % | **90.94 %** | **+2.10 pp** |
| Misclassified test reviews | 2,778 | **2,257** | **−521** |

![Baseline vs BiGRU](reports/figures/baseline_vs_bigru.png)

*(The chart's y-axis starts at 84 %.)*

### How we got there: every BiGRU attempt

| Version | Main change | Test accuracy | Test F1 |
|---|---|---|---|
| TF-IDF + Linear SVM (baseline) | — | 88.89 % | 88.84 % |
| BiGRU v1 | random 25k × 128 embedding, first 500 tokens only | 88.04 % | 87.94 % |
| BiGRU v2 | smaller embedding, stronger dropout, head + tail crop, masked pooling, 3-model ensemble | 88.05 % | 87.78 % |
| **BiGRU v3 (final)** | **embeddings initialised from IMDb-trained Word2Vec + movie-grouped validation** | **90.97 %** | **90.94 %** |

Lessons:

* **TF-IDF + linear SVM is a strong IMDb baseline.** A recurrent network that learns word meanings from only ~20k labelled reviews could not beat it; it memorised the training data.
* **v2's regularisation reduced over-fitting, but word meaning was still the bottleneck.** Learning embeddings from IMDb's own unlabelled reviews fixed that and was responsible for the +2.9-point jump from v2 to v3.
* **A random validation split on IMDb is optimistic.** v2 scored 89.0 % on a random validation split but only 88.05 % on the test set. Grouping the split by movie made validation trustworthy.

## Streamlit Application

`app.py` keeps the look of the original app (IMDb-inspired dark theme, gold accents, header, movie selector, review box, **Analyze Sentiment** button, result card, model/metrics section) and swaps in the BiGRU:

1. Select a movie (UI context only; it is **not** a model input) and write a review.
2. Click **Analyze Sentiment**. The raw text is sent to the saved end-to-end model.
3. The app shows **POSITIVE** or **NEGATIVE** with the **model score** (sigmoid output, not a calibrated probability) and the decision threshold.
4. Empty input shows a warning, and prediction errors are caught and shown.
5. The model is loaded once with `st.cache_resource`. The metrics panel reads the actual results from `models/metrics.json`.

**Live app:** *not deployed yet. Add the URL here after deployment.*

## Technologies Used

* **Deep learning:** TensorFlow 2.21 / Keras 3.15 (`TextVectorization`, `Embedding`, `Bidirectional`, `GRU`, custom layers)
* **Word embeddings:** gensim 4.4 Word2Vec (trained on IMDb data only)
* **Data and evaluation:** NumPy, pandas, scikit-learn, Matplotlib, Seaborn
* **App:** Streamlit 1.58
* **Environment:** Python 3.13, Jupyter

## Project Structure

```text
IMDB_Review_Sentiment_Analysis_GRU/
├── app.py                         # Streamlit app
├── notebooks/
│   └── IMDb_Movie_Review_Sentiment_BiGRU.ipynb   # 18-section notebook, executed with outputs
├── models/
│   ├── sentiment_bigru.keras      # end-to-end model: raw text → score (3-BiGRU ensemble, ~25 MB)
│   ├── metrics.json               # actual test metrics, hyperparameters, training history
│   ├── vectorizer_config.json     # preprocessing settings (human-readable)
│   └── vocabulary.txt             # 20,000-word vocabulary
├── src/
│   ├── config.py                  # paths, defaults, original baseline metrics
│   ├── preprocessing.py           # data loading, custom_standardization, HeadTailCrop
│   ├── model.py                   # BiGRU builder, MaskedGlobalMaxPooling1D
│   └── prediction.py              # model loading and raw-text prediction
├── scripts/
│   ├── experiments.py             # validation-only improvement experiments
│   └── tune_hyperparameters.py    # earlier validation tuning round
├── reports/
│   ├── figures/                   # EDA, training curves, confusion matrix/ROC, comparison
│   ├── experiments.csv            # experiment results (validation only)
│   └── tuning_results.csv         # earlier tuning results (validation only)
├── .streamlit/config.toml         # dark theme
├── requirements.txt               # app / deployment dependencies
├── requirements-dev.txt           # + notebook / training dependencies
└── .gitignore                     # excludes data/, checkpoints, logs
```

## Local Installation and Execution

```bash
git clone <your-repository-url>
cd IMDB_Review_Sentiment_Analysis_GRU

# Run the app (uses the trained model in models/; no dataset needed)
pip install -r requirements.txt
streamlit run app.py

# Re-train (optional): installs notebook dependencies, then run all cells
pip install -r requirements-dev.txt
jupyter notebook notebooks/IMDb_Movie_Review_Sentiment_BiGRU.ipynb
```

Re-training time on a laptop CPU: about 1.5–2 hours (Word2Vec ≈ 3 min, then 17 BiGRU epochs at ≈ 4–5 min each). The recorded run took longer because Windows throttled it while the screen was off. A Google Colab GPU should be much faster (estimated 20–30 min; not measured). The notebook runs on Colab as-is: it downloads the dataset and installs gensim if needed, then downloads a zip of the trained model files at the end. Set `QUICK_RUN = True` for a quick smoke test on a small subset.

## Deployment (Streamlit Community Cloud)

1. Push the project to a GitHub repository. `models/sentiment_bigru.keras` (~25 MB) and `models/metrics.json` must be included; `data/` and checkpoints are ignored.
2. Go to [share.streamlit.io](https://share.streamlit.io/) → **Create app** → pick the repository and branch, and set **Main file path** to `app.py`.
3. Under **Advanced settings**, choose **Python 3.12** (or 3.13). `requirements.txt` pins `tensorflow-cpu==2.21.0` and `keras==3.15.1`, the same versions used to save the model.
4. Deploy. The first build installs TensorFlow and takes a few minutes. Then add the app URL to this README.

The app only needs `app.py`, `src/`, `models/` and `requirements.txt`. It does not use the dataset or the original ML project.

## Limitations and Future Improvements

* **Hard cases remain.** Sarcasm and mixed opinions are still difficult: *"Not bad at all… genuinely funny and moving"* scored 0.49, just under the 0.49 threshold (Negative). *"Stunning visuals, but the story never comes together"* is correctly Negative (0.27), but with low confidence.
* **Binary only.** The model has no Neutral class, and the score is not a calibrated probability.
* **Some over-fitting remains** (train–validation gap of 4.6–7.3 points), although validation and test now agree.
* **Long reviews are cropped** to 500 tokens (first 150 + last 350).
* **Slow CPU training.** Each epoch takes about 4–5 minutes on a laptop CPU; a GPU makes re-training much faster.
* **Ideas (still without external pretrained models):** FastText-style sub-word vectors trained on the same IMDb text, a convolutional n-gram layer before the GRU, attention pooling, or probability calibration on the validation set.

## Author

**Trivikram K**
