# NLP Text Processing Pipeline

## Overview

This project implements a complete Natural Language Processing (NLP) pipeline using Python. It covers essential preprocessing techniques and feature extraction methods required to convert raw text into structured numerical representations.

The pipeline demonstrates tokenization, stopword removal, lemmatization, and the generation of n-grams (unigrams, bigrams, trigrams). It also includes feature extraction using Bag of Words and TF-IDF, both with and without n-grams.

---

## Features

* Text preprocessing (lowercasing, tokenization, punctuation removal)
* Stopword removal using NLTK
* Lemmatization for meaningful root words
* N-gram generation (unigram, bigram, trigram)
* Bag of Words representation
* TF-IDF vectorization
* TF-IDF with n-grams

---

## Project Structure

```
nlp-project/
│
├── nlp.py          # Main script containing full NLP pipeline
├── .gitignore      # Files and folders excluded from version control
└── README.md       # Project documentation
```

---

## Requirements

* Python 3.x
* nltk
* scikit-learn

Install dependencies:

```
pip install nltk scikit-learn
```

---

## Setup and Execution

### 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/nlp-project.git
cd nlp-project
```

### 2. Create a virtual environment

```
python -m venv venv
```

### 3. Activate the environment

```
venv\Scripts\activate
```

### 4. Install dependencies

```
pip install nltk scikit-learn
```

### 5. Run the script

```
python nlp.py
```

---

## Output

The script prints:

* Original and processed tokens
* Unigrams, bigrams, and trigrams
* Bag of Words feature matrix
* N-gram feature matrix
* TF-IDF matrix
* TF-IDF with n-gram features

---

## Key Concepts Covered

### Text Preprocessing

Cleaning and preparing text for analysis:

* Lowercasing
* Tokenization
* Stopword removal
* Lemmatization

### N-grams

* Unigram: Single words
* Bigram: Two-word combinations
* Trigram: Three-word combinations

### Feature Extraction

* Bag of Words: Frequency-based representation
* TF-IDF: Importance-based representation

---

## Example Use Cases

* Text classification
* Sentiment analysis
* Spam detection
* Information retrieval

---


