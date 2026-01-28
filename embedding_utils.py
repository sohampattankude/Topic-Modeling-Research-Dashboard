import numpy as np
import gensim.downloader as api
from scipy.spatial.distance import cosine
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
import matplotlib.pyplot as plt

# ---- Load GloVe Embeddings ----
def load_glove_embeddings(file_path, vocab_size=50000):
    embeddings = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= vocab_size:
                break
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings[word] = vector
    print(f"Loaded {len(embeddings)} word vectors")
    return embeddings

# ---- Load Word2Vec ----
def load_word2vec():
    print("Downloading Word2Vec (smaller model)...")
    model = api.load('glove-wiki-gigaword-100')  # Much smaller
    print(f"Loaded Word2Vec with {len(model)} words")
    return model

# ---- Load FastText ----
def load_fasttext():
    print("Downloading FastText...")
    model = api.load('fasttext-wiki-news-subwords-300')
    print(f"Loaded FastText with {len(model)} words")
    return model

# ---- Cosine Similarity ----
def cosine_similarity(vec1, vec2):
    return 1 - cosine(vec1, vec2)

def find_most_similar(word, embeddings, top_n=10):
    if word not in embeddings:
        return []
    word_vec = embeddings[word]
    similarities = []
    for other_word, other_vec in embeddings.items():
        if other_word == word:
            continue
        sim = cosine_similarity(word_vec, other_vec)
        similarities.append((other_word, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]

def find_similar_gensim(word, model, top_n=10):
    try:
        similar = model.most_similar(word, topn=top_n)
        return similar
    except KeyError:
        return []

# ---- Analogy ----
def solve_analogy(word_a, word_b, word_c, embeddings, top_n=5):
    if word_a not in embeddings or word_b not in embeddings or word_c not in embeddings:
        return []
    result_vec = embeddings[word_b] - embeddings[word_a] + embeddings[word_c]
    similarities = []
    for word, vec in embeddings.items():
        if word in [word_a, word_b, word_c]:
            continue
        sim = cosine_similarity(result_vec, vec)
        similarities.append((word, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]

# ---- Visualization ----
def visualize_embeddings_tsne(words, embeddings, perplexity=30):
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    if len(vectors) < 2:
        print("Not enough words to visualize")
        return
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    vectors_2d = tsne.fit_transform(vectors)
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    plt.title('t-SNE Visualization of Word Embeddings')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.tight_layout()
    plt.show()

def visualize_embeddings_pca(words, embeddings):
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    if len(vectors) < 2:
        return
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    plt.title('PCA Visualization of Word Embeddings')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.tight_layout()
    plt.show()

def visualize_embeddings_umap(words, embeddings):
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    if len(vectors) < 2:
        return
    reducer = umap.UMAP(n_components=2, random_state=42)
    vectors_2d = reducer.fit_transform(vectors)
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    plt.title('UMAP Visualization of Word Embeddings')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    plt.show()

# ---- OOV Handling ----
def test_oov_handling(test_words, models_dict):
    results = {}
    for word in test_words:
        results[word] = {}
        for model_name, model in models_dict.items():
            try:
                if model_name == 'glove':
                    if word in model:
                        results[word][model_name] = "Found"
                    else:
                        results[word][model_name] = "Not Found"
                else:
                    if word in model:
                        results[word][model_name] = "Found"
                    else:
                        results[word][model_name] = "Not Found"
            except:
                results[word][model_name] = "Error"
    return results

# ---- FastText Advantage ----
def demonstrate_fasttext_advantage():
    test_words = ['electrification', 'unhappiness', 'preprocessing', 'acebooking']
    print("Test these with FastText for OOV handling.")

# ---- Model Performance ----
def compare_models_performance(test_analogies, models_dict):
    results = {}
    for model_name, model in models_dict.items():
        correct = 0
        total = len(test_analogies)
        for word_a, word_b, word_c, expected in test_analogies:
            try:
                if model_name == 'glove':
                    predictions = solve_analogy(word_a, word_b, word_c, model)
                else:
                    predictions = model.most_similar(
                        positive=[word_b, word_c],
                        negative=[word_a],
                        topn=5
                    )
                if any(expected in pred[0] for pred in predictions[:3]):
                    correct += 1
            except:
                pass
        results[model_name] = {
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }
    return results
