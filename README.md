# 🎬 IMDb Movie Review Sentiment Analysis Using Deep Learning (BiGRU)

A Deep Learning-based Natural Language Processing project that classifies IMDb movie reviews as Positive or Negative using a custom **Bidirectional GRU (BiGRU) ensemble** developed with TensorFlow/Keras.

This project is an upgrade to my previous traditional Machine Learning implementation using TF-IDF and Linear SVM, achieving improved performance through trainable Word2Vec embeddings and sequential learning.

📊 **Final Test Accuracy: 90.97% | F1-Score: 90.94%**

## 🚀 Project Overview

The objective is to develop a sentiment classification system capable of understanding the textual content of movie reviews and predicting their overall sentiment.

Unlike traditional TF-IDF-based approaches, this implementation uses word embeddings and Bidirectional GRUs to learn contextual and sequential information from text.

**Key Features:**

- Binary sentiment classification (Positive / Negative).
- Custom Bidirectional GRU architecture.
- Word2Vec embeddings trained using IMDb review data.
- Ensemble of three independently trained BiGRU networks.
- End-to-end text preprocessing and prediction.
- Interactive Streamlit application.
- Performance comparison against the original traditional ML model.

## 📂 Dataset

**IMDb Large Movie Review Dataset**

The project uses the official IMDb dataset introduced by Maas et al. (2011).

| Dataset Split | Reviews | Purpose |
|---|---:|---|
| Training | 25,000 | Model training and validation |
| Testing | 25,000 | Final model evaluation |
| Unlabelled | 50,000 | Word2Vec embedding training |
| **Total** | **100,000** | Labeled and unlabelled reviews |

The labeled dataset contains balanced Positive and Negative sentiment classes.

The original training set was divided into:

- Training: 19,760 reviews.
- Validation: 5,240 reviews.
- Testing: 25,000 reviews.

A movie-grouped stratified validation split was used to prevent reviews from the same movie from appearing in both training and validation sets.

The official test dataset was kept untouched during training and hyperparameter tuning.

**Dataset Source:** [IMDb Large Movie Review Dataset – Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)

## 🧠 Deep Learning Workflow

Raw Movie Review  
↓  
Text Preprocessing and Standardization  
↓  
TextVectorization and Tokenization  
↓  
Integer Sequence Conversion  
↓  
Head-Tail Sequence Cropping and Padding  
↓  
Word2Vec-Initialized Embedding Layer  
↓  
Bidirectional GRU  
↓  
Masked Global Max Pooling + Global Average Pooling  
↓  
Dense Layers + Dropout  
↓  
Sigmoid Output  
↓  
Positive / Negative Sentiment

## ⚙️ Model Architecture

The project uses a custom Bidirectional GRU architecture implemented using TensorFlow and Keras.

### 1. Text Preprocessing

Implemented custom text standardization:

- Lowercase conversion.
- HTML tag removal.
- Negation handling (e.g., converting "didn't" into "did not").
- Retaining sentiment-important words such as "not", "never", and "but".
- Preserving useful punctuation such as exclamation and question marks.

### 2. Word Embedding using Word2Vec

Instead of relying on externally pretrained embeddings, Word2Vec embeddings were trained from scratch using IMDb review data.

**Configuration:**

- Algorithm: Skip-gram.
- Embedding dimensions: 100.
- Window size: 5.
- Training epochs: 5.
- Embedding vocabulary: 20,000 words.

The embeddings were initialized using the learned Word2Vec vectors and subsequently fine-tuned during BiGRU training through backpropagation.

### 3. Bidirectional GRU

The custom classification architecture includes:

- Embedding Layer (20,000 × 100).
- SpatialDropout1D (0.4).
- Bidirectional GRU (64 units per direction).
- Mask-aware Global Max Pooling.
- Mask-aware Global Average Pooling.
- Dropout (0.5).
- Dense Layer (64 neurons, ReLU).
- Dropout (0.5).
- Output Layer (1 neuron, Sigmoid).

### 4. Ensemble Learning

Three independently trained BiGRU networks with different random seeds were combined.

Their prediction scores were averaged to generate the final sentiment score.

The decision threshold (0.49) was selected using validation data.

This ensemble approach improved validation performance compared with the best individual network.

## 📊 Model Performance

The final BiGRU ensemble was evaluated on the official 25,000-review IMDb test dataset.

### Final BiGRU Evaluation Results

| Evaluation Metric | Test Performance |
|---|---:|
| Accuracy | **90.97%** |
| Precision | **91.27%** |
| Recall | **90.62%** |
| F1-Score | **90.94%** |
| ROC-AUC | **0.9696** |

### Traditional ML vs Deep Learning

One of the primary objectives of this project was to improve upon the traditional Machine Learning approach developed previously.

Both implementations were evaluated on the same official IMDb test dataset.

| Evaluation Metric | TF-IDF + Linear SVM | BiGRU Ensemble |
|---|---:|---:|
| Accuracy | 88.89% | **90.97%** |
| Precision | 89.20% | **91.27%** |
| Recall | 88.49% | **90.62%** |
| F1-Score | 88.84% | **90.94%** |

### 📈 Performance Improvement

- **Accuracy:** Improved by 2.08 percentage points.
- **Precision:** Improved by 2.07 percentage points.
- **Recall:** Improved by 2.13 percentage points.
- **F1-Score:** Improved by 2.10 percentage points.
- **Misclassified Reviews:** Reduced from 2,778 to 2,257.

The final model correctly classified 521 more test reviews than the original traditional ML implementation.

The biggest single gain came from learning word embeddings from IMDb's 50,000 unlabelled reviews. Earlier BiGRU versions whose embeddings started from random values reached only about 88.0% test accuracy and did not beat the TF-IDF baseline.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| NLP | TextVectorization, Word2Vec, BiGRU |
| Word Embeddings | Gensim |
| Data Processing | NumPy, Pandas |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook (Google Colab-compatible) |

## 🌐 Streamlit Application

An interactive Streamlit application was developed using the same IMDb-inspired dark theme and gold-accented design as the original ML application.

**Application Features:**

1. Select a movie from the available movie list.
2. Enter a movie review.
3. Submit the review for sentiment analysis.
4. Receive a Positive or Negative prediction.
5. View the model's sigmoid output score and decision threshold.
6. See a **low-confidence** warning when the score is within ±0.15 of the threshold, i.e. the model is unsure (common for subtle, sarcastic or slang-heavy reviews).

The application loads the complete trained BiGRU ensemble, including text preprocessing and vocabulary handling.

The selected movie title is used only for interface context and is not passed to the model.

**Note:** The public Streamlit deployment URL will be added here once deployment is completed.

## 📁 Project Structure

```text
IMDB_Review_Sentiment_Analysis_BiGRU/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── sentiment_bigru.keras
│   ├── metrics.json
│   ├── vectorizer_config.json
│   └── vocabulary.txt
│
├── notebooks/
│   └── IMDb_Movie_Review_Sentiment_BiGRU.ipynb
│
├── reports/
│   ├── figures/
│   ├── experiments.csv
│   └── tuning_results.csv
│
├── scripts/
│   ├── experiments.py
│   └── tune_hyperparameters.py
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── model.py
│   └── prediction.py
│
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── .gitignore
```

## 💻 Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/vicky1332/IMDB_Review_Sentiment_Analysis_BiGRU.git

cd IMDB_Review_Sentiment_Analysis_BiGRU
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local application using:

```text
http://localhost:8501
```

### 5. Retrain the Model (Optional)

Install the additional development dependencies:

```bash
pip install -r requirements-dev.txt
```

Open the notebook:

```bash
jupyter notebook notebooks/IMDb_Movie_Review_Sentiment_BiGRU.ipynb
```

Execute the notebook from beginning to end to reproduce the training and evaluation workflow.

The notebook automatically downloads the official IMDb dataset and prepares the model.

It also supports a `QUICK_RUN` option for a smaller smoke test.

The trained model and evaluation artifacts are saved for application use.

## ⚠️ Limitations

- The model performs binary sentiment classification only.
- Sarcasm and mixed-opinion reviews can still be challenging.
- Slang and newer word meanings are not understood. The model learned only from IMDb reviews written before 2011, where words such as "insane" are mostly used literally ("an insane killer"), so a review praising the acting as "insane" can be misclassified.
- Long reviews are limited to 500 tokens using head-tail cropping.
- Some overfitting remains despite regularization and ensemble learning.
- The sigmoid output score is a model score and should not be interpreted as a calibrated probability.
- Retraining the complete ensemble can be computationally expensive on CPU-only systems.

## 🔮 Future Improvements

- Explore attention mechanisms for better contextual representations.
- Experiment with alternative recurrent architectures such as LSTM.
- Investigate subword-based word embeddings.
- Explore probability calibration.
- Extend the classifier to include Neutral sentiment.
- Experiment with hybrid CNN-GRU architectures.

## 👨‍💻 Author

**Trivikram Kambhampati**

© 2026 Trivikram K. All Rights Reserved.
