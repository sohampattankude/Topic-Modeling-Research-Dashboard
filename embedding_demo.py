import os
from embedding_utils import *

# ---- Set GloVe path ----
GLOVE_PATH = 'glove.6B.100d.txt'  # Update if your file is elsewhere

# ---- Load Embeddings ----
print('Loading GloVe...')
glove = load_glove_embeddings(GLOVE_PATH, vocab_size=50000)
print('Loading Word2Vec...')
word2vec = load_word2vec()
print('Loading FastText...')
fasttext = load_fasttext()

models = {'glove': glove, 'word2vec': word2vec, 'fasttext': fasttext}

# ---- Example: Similarity ----
word = 'king'
print(f"\nMost similar to '{word}' (GloVe):")
print(find_most_similar(word, glove))
print(f"\nMost similar to '{word}' (Word2Vec):")
print(find_similar_gensim(word, word2vec))
print(f"\nMost similar to '{word}' (FastText):")
print(find_similar_gensim(word, fasttext))

# ---- Example: Analogy ----
print("\nAnalogy: king - man + woman (GloVe):")
print(solve_analogy('king', 'man', 'woman', glove))
print("\nAnalogy: king - man + woman (Word2Vec):")
print(word2vec.most_similar(positive=['man', 'woman'], negative=['king'], topn=5))
print("\nAnalogy: king - man + woman (FastText):")
print(fasttext.most_similar(positive=['man', 'woman'], negative=['king'], topn=5))

# ---- Example: Visualization ----
words = ['king', 'queen', 'man', 'woman', 'prince', 'princess']
visualize_embeddings_tsne(words, glove)
visualize_embeddings_pca(words, glove)
visualize_embeddings_umap(words, glove)

# ---- Example: OOV Handling ----
test_words = ['electrification', 'unhappiness', 'preprocessing', 'acebooking']
print("\nOOV Handling:")
print(test_oov_handling(test_words, models))

# ---- Example: Model Performance ----
test_analogies = [
    ('king', 'man', 'woman', 'queen'),
    ('paris', 'france', 'germany', 'berlin'),
    ('good', 'better', 'bad', 'worse'),
    ('walk', 'walking', 'swim', 'swimming'),
    ('japan', 'tokyo', 'france', 'paris'),
]
print("\nModel Analogy Performance:")
print(compare_models_performance(test_analogies, models))
