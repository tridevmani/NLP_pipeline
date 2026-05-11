import nltk
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# ================================
# DOWNLOAD REQUIRED DATA
# ================================
nltk.download('punkt')
nltk.download('punkt_tab')   # important fix
nltk.download('stopwords')
nltk.download('wordnet')

# ================================
# PREPROCESS FUNCTION
# ================================
def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in string.punctuation]

    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return tokens

# ================================
# N-GRAM FUNCTIONS
# ================================
def generate_ngrams(tokens, n):
    return list(ngrams(tokens, n))

def display_ngrams(tokens):
    print("\nUnigrams:\n", tokens)
    print("\nBigrams:\n", generate_ngrams(tokens, 2))
    print("\nTrigrams:\n", generate_ngrams(tokens, 3))

# ================================
# SAMPLE TEXT
# ================================
text = "Natural Language Processing is very powerful and useful for text analysis."

tokens = preprocess_text(text)

print("\nOriginal Text:\n", text)
print("\nProcessed Tokens:\n", tokens)

display_ngrams(tokens)

# ================================
# CORPUS
# ================================
corpus = [
    "I love NLP",
    "NLP is very useful",
    "I enjoy learning NLP"
]

# ================================
# BAG OF WORDS
# ================================
bow_vectorizer = CountVectorizer()
X_bow = bow_vectorizer.fit_transform(corpus)

print("\nBag of Words Features:\n", bow_vectorizer.get_feature_names_out())
print("\nBoW Matrix:\n", X_bow.toarray())

# ================================
# N-GRAM (UNIGRAM + BIGRAM + TRIGRAM)
# ================================
ngram_vectorizer = CountVectorizer(ngram_range=(1, 3))
X_ngram = ngram_vectorizer.fit_transform(corpus)

print("\nN-gram Features:\n", ngram_vectorizer.get_feature_names_out())
print("\nN-gram Matrix:\n", X_ngram.toarray())

# ================================
# TF-IDF
# ================================
tfidf_vectorizer = TfidfVectorizer(stop_words='english')
X_tfidf = tfidf_vectorizer.fit_transform(corpus)

print("\nTF-IDF Features:\n", tfidf_vectorizer.get_feature_names_out())
print("\nTF-IDF Matrix:\n", X_tfidf.toarray())

# ================================
# TF-IDF WITH N-GRAMS
# ================================
tfidf_ngram = TfidfVectorizer(ngram_range=(1, 3), stop_words='english')
X_tfidf_ngram = tfidf_ngram.fit_transform(corpus)

print("\nTF-IDF N-gram Features:\n", tfidf_ngram.get_feature_names_out())
print("\nTF-IDF N-gram Matrix:\n", X_tfidf_ngram.toarray())