# NLP Text Classification Projects

Two natural language processing projects from my M.S. in Business Analytics at Loyola Marymount University (Text Mining & Social Media Analytics, Spring 2026): an **ESG disclosure classifier** that sorts corporate sustainability sentences into SASB categories, and a **sentiment analysis comparison** of three off-the-shelf models against my own hand labels.

## 1. ESG Disclosure Classifier (SASB-aligned)

**Question:** can a simple, explainable model sort corporate disclosure sentences into the SASB sustainability categories investors use to compare companies?

- **Data:** [SASB-Aligned ESG Sentences](https://www.kaggle.com/datasets/edwardjunprung/sasb-aligned-esg-sentences), **6,460 sentences**, six classes: Non-ESG, Environment, Human Capital, Social Capital, Business Model & Innovation, and Leadership & Governance.
- **Challenge:** the classes are imbalanced. Non-ESG is the largest and Business Model & Innovation the smallest, so I tracked that smallest class separately to make sure the model wasn't just learning the big ones.
- **Approach:** compared Naive Bayes and Logistic Regression on CountVectorizer and TF-IDF features, then tuned the best combination.

**Best model: tuned Logistic Regression on TF-IDF features** (test set)

| Metric (weighted) | Score |
|---|---|
| Precision | 0.793 |
| Recall | 0.791 |
| **F1** | **0.791** |

Training takes about 3 to 4 seconds, and the coefficients show which words drive each prediction.

**Honest limits:** on 20 sentences I wrote myself to test generalization, the model matched my expected label 11 times (55%). It does well on report-style language and struggles with out-of-domain wording and with closely related categories. More varied training data would help.

[Notebook](Assignment_02/notebooks/BSAN6200_Assignment_2_notebook.ipynb) · [Project details](Assignment_02) · [Technical memo (PDF)](Assignment_02/docs/technical_memo.pdf)

## 2. Sentiment Analysis: VADER vs. TextBlob vs. a Transformer

**Question:** how well do popular pretrained sentiment tools agree with a human reader?

- **Data:** [IMDB 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). I hand-labeled a random sample of 100 reviews as ground truth.
- **Approach:** cleaned and tokenized the text, ran all three models, mapped the Transformer's emotion outputs to sentiment, and compared each against my labels.

| Model | Accuracy on my 100 hand-labeled reviews |
|---|---|
| VADER | 0.56 |
| Transformer (emotion model) | 0.49 |
| TextBlob | 0.47 |

**Takeaway:** none of the off-the-shelf tools was reliable on long, nuanced reviews. VADER did best on expressive language, and the Transformer captured more emotional nuance but cost more to run and needed an extra mapping step. Labeling the sample myself showed how subjective sentiment is, and why model outputs need a human check.

[Notebook](Assignment_01/notebooks/Sentiment_Analysis.ipynb) · [Project details](Assignment_01) · [Hand-labeled sample](Assignment_01/data/sample_100_for_labeling.csv)

## Tools

Python · pandas · NumPy · scikit-learn · NLTK (including VADER) · TextBlob · Hugging Face Transformers · Matplotlib · seaborn · Jupyter

## How to run

1. Install the libraries above (`pip install pandas numpy scikit-learn nltk textblob transformers torch matplotlib seaborn jupyter`).
2. Open either notebook in Jupyter and run the cells in order. The ESG dataset is included in `Assignment_02/data/`. For the sentiment project, download `IMDB Dataset.csv` from Kaggle (link above) into the notebook folder.

AI-assisted development is documented in each project's `docs/AI_usage_log.md`.

## About me

I'm Sadaf Sarbazi, a data analyst with an M.S. in Business Analytics (LMU) and an M.Env.Sc. (University of Toronto), working on data and AI for sustainability and healthcare. More projects: [github.com/Sadifs](https://github.com/Sadifs) · [LinkedIn](https://www.linkedin.com/in/sadaf-sarbazi)
