import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from gensim.models import Word2Vec
import string

# Download required nltk data
nltk.download('punkt')
nltk.download('punkt_tab')

# Sample long text (replace with your actual text)
long_text = """
Travel is the movement of people between distant geographical locations. 
Travel can be done by foot, bicycle, automobile, train, boat, bus, airplane, 
or other means, with or without luggage, and can be one way or round trip. 
Tourism is travel for pleasure or business. The word tourism is often used 
interchangeably with travel. Journey and adventure go hand in hand with 
exploration and discovery. Many people enjoy vacations, holidays, and trips 
to new destinations. Tourists often visit landmarks and attractions during 
their expeditions.
"""

# Preprocess and tokenize
sentences = sent_tokenize(long_text)
tokenized_sentences = []

for sentence in sentences:
    # Convert to lowercase and remove punctuation
    sentence = sentence.lower()
    sentence = sentence.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(sentence)
    tokenized_sentences.append(tokens)

# Train Word2Vec model
model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4
)

# Find similar words
try:
    similar_words = model.wv.most_similar('travel', topn=10)
    print("Words similar to 'travel':")
    for word, score in similar_words:
        print(f"{word}: {score:.4f}")
except KeyError:
    print("Word 'travel' not found in vocabulary")
