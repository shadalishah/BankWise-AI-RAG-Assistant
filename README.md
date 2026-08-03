# 📰 NewsSense-BERT — News Classification EDA & BERT Feasibility Study

> A deep exploratory data analysis and transformer feasibility study on the AG News dataset (120K articles), producing a production-ready architecture blueprint for a 4-class news classifier.

## 📌 Overview

Before training an expensive transformer model, it pays to understand your data. NewsSense-BERT is a rigorous feasibility study on the **AG News** dataset — profiling text characteristics, category balance, vocabulary, and named entities — to determine whether and how a BERT-based classifier should be built, and to specify the exact configuration (sequence length, feature strategy, model choice) needed to do it well.

## 🎯 Key Features

- **Full Dataset Profiling**: 120,000 training articles across 4 balanced categories (World, Sports, Business, Sci/Tech) — nulls, duplicates, and text-length statistics.
- **Linguistic Analysis**: Word clouds, bigram/trigram frequency analysis, and category-specific vocabulary comparison to surface distinguishing language patterns.
- **Named Entity Recognition**: NLTK-based NER to extract and rank the most frequent people, organizations, and locations in the corpus.
- **BERT Feasibility Assessment**: Data-driven recommendation on feature strategy (Title + [SEP] + Description), optimal `max_length` (128 tokens, covering 99%+ of samples), and base architecture (`bert-base-uncased`).
- **Architecture Comparison**: Structured evaluation of Traditional ML vs. Deep Learning vs. Transformer approaches for this classification task.
- **Deployment-Ready Design**: Defined evaluation strategy against the official 7,600-sample test set and an end-to-end architecture from ingestion to prediction serving.
- **Career-Ready Documentation**: Includes a scored feasibility summary (NLP Readiness: 10/10, BERT Readiness: 9.5/10) and resume-ready project framing.

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Data Wrangling | Pandas, NumPy |
| NLP | NLTK (stopwords, lemmatization, NER, POS tagging) |
| Feature Extraction | Scikit-learn (`CountVectorizer`, n-grams) |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Target Architecture | Hugging Face Transformers (BERT / DistilBERT) |
| Environment | Google Colab |

## 📂 Dataset

**AG News** — a standard NLP benchmark: 120,000 training articles + 7,600 test articles, evenly split across 4 categories (`train.csv`, `test.csv`, plus `processed_train_data.csv` with cleaned text and engineered features).

## 🔄 Pipeline

1. **Data Loading & Profiling** — integrity checks and category distribution (perfectly balanced across 4 classes).
2. **Text Length Analysis** — character/word counts for titles and descriptions to inform tokenization limits.
3. **NLP Preprocessing** — cleaning, stopword removal, lemmatization; word cloud and n-gram generation.
4. **Category-Wise Linguistic Analysis** — top keywords per category to validate class separability.
5. **Named Entity Recognition** — entity extraction and frequency ranking across the corpus.
6. **Business Use-Case Mapping** — real-time news routing, personalization, and ad-targeting applications.
7. **ML/DL/Transformer Suitability Ranking** — comparative assessment of modeling approaches.
8. **BERT Readiness & Feature Engineering** — optimal input strategy and sequence-length determination.
9. **Architecture & Evaluation Design** — end-to-end training/deployment workflow and evaluation metrics on the held-out test set.
10. **Final Feasibility Report** — consolidated scoring and recommendations (see `feasibility_report.md`).

## 📁 Project Structure

```
NewsSense-BERT/
├── NewsSense-BERT.ipynb           # Full pipeline: EDA → NLP → NER → BERT feasibility → architecture
├── train.csv / test.csv           # AG News dataset (120K train / 7.6K test)
├── processed_train_data.csv       # Cleaned + feature-engineered training data
├── feasibility_report.md          # Final readiness scores and recommendations
├── category_distribution.png
├── ngram_analysis.png
├── ner_analysis.png
├── wordcloud.png
└── README.md
```

## 🚀 Getting Started

1. Open `NewsSense-BERT.ipynb` in Google Colab (or Jupyter).
2. Run all cells — the dataset is fetched automatically and NLTK resources are downloaded on first run.
3. Review `feasibility_report.md` for the condensed findings and recommended BERT configuration.

## 💡 Skills Demonstrated

`exploratory data analysis at scale` · `NLP preprocessing (NLTK)` · `Named Entity Recognition` · `feature engineering for transformers` · `tokenization strategy (sequence-length analysis)` · `ML vs. DL vs. transformer feasibility assessment` · `technical report writing`

## 🔮 Future Improvements

- Fine-tune `bert-base-uncased` on the training set and report actual accuracy/F1 against the test set
- Compare against a DistilBERT baseline for latency-sensitive deployment
- Build a lightweight inference API and a simple demo UI
- Add explainability (e.g., attention visualization or SHAP) for predicted categories

## 👤 Author

**Shad Ali Shah**
📧 shadalishah45@gmail.com
🔗 [linkedin.com/in/shadalishah](https://www.linkedin.com/in/shadalishah/)
