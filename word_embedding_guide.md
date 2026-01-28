# Word Embedding Explorer - Complete Implementation Guide

## 📋 Project Overview
Build an interactive tool to explore word embeddings (GloVe, Word2Vec, FastText) with similarity search, analogies, and 2D visualizations.

---

## 🎯 Phase 1: Environment Setup

### Step 1.1: Install Required Packages
```bash
pip install gensim numpy scipy scikit-learn
pip install plotly dash dash-bootstrap-components
pip install matplotlib seaborn
pip install umap-learn  # Better than t-SNE for embeddings
```

### Step 1.2: Download Pretrained Embeddings

**GloVe:**
```bash
# Download from Stanford NLP
# https://nlp.stanford.edu/projects/glove/
# We'll use glove.6B.100d.txt (100-dimensional, 6B tokens)
wget http://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip
```

**Word2Vec:**
```python
# Download Google's pretrained Word2Vec (will do in code)
import gensim.downloader as api
word2vec_model = api.load('word2vec-google-news-300')
```

**FastText:**
```python
# Download from fastText (will do in code)
import gensim.downloader as api
fasttext_model = api.load('fasttext-wiki-news-subwords-300')
```

---

## 📊 Phase 2: Load and Process Embeddings

### Step 2.1: Load GloVe Embeddings
```python
import numpy as np

def load_glove_embeddings(file_path, vocab_size=50000):
    """Load GloVe embeddings from text file"""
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
```

### Step 2.2: Load Word2Vec
```python
import gensim.downloader as api

def load_word2vec():
    """Load pretrained Word2Vec model"""
    print("Downloading Word2Vec (this may take a while)...")
    model = api.load('word2vec-google-news-300')
    print(f"Loaded Word2Vec with {len(model)} words")
    return model
```

### Step 2.3: Load FastText
```python
def load_fasttext():
    """Load pretrained FastText model"""
    print("Downloading FastText...")
    model = api.load('fasttext-wiki-news-subwords-300')
    print(f"Loaded FastText with {len(model)} words")
    return model
```

---

## 🔍 Phase 3: Word Similarity Tasks

### Step 3.1: Cosine Similarity
```python
from scipy.spatial.distance import cosine

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    return 1 - cosine(vec1, vec2)

def find_most_similar(word, embeddings, top_n=10):
    """Find most similar words using cosine similarity"""
    if word not in embeddings:
        return []
    
    word_vec = embeddings[word]
    similarities = []
    
    for other_word, other_vec in embeddings.items():
        if other_word == word:
            continue
        sim = cosine_similarity(word_vec, other_vec)
        similarities.append((other_word, sim))
    
    # Sort by similarity
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]
```

### Step 3.2: Using Gensim for Word2Vec/FastText
```python
def find_similar_gensim(word, model, top_n=10):
    """Find similar words using Gensim model"""
    try:
        similar = model.most_similar(word, topn=top_n)
        return similar
    except KeyError:
        return []
```

---

## 🧮 Phase 4: Word Analogies

### Step 4.1: Analogy Function
```python
def solve_analogy(word_a, word_b, word_c, embeddings, top_n=5):
    """
    Solve analogy: word_a is to word_b as word_c is to ?
    Example: king - man + woman ≈ queen
    """
    if word_a not in embeddings or word_b not in embeddings or word_c not in embeddings:
        return []
    
    # Vector arithmetic: word_b - word_a + word_c
    result_vec = embeddings[word_b] - embeddings[word_a] + embeddings[word_c]
    
    # Find closest words
    similarities = []
    for word, vec in embeddings.items():
        if word in [word_a, word_b, word_c]:
            continue
        sim = cosine_similarity(result_vec, vec)
        similarities.append((word, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]
```

### Step 4.2: Famous Analogies to Test
```python
famous_analogies = [
    ("king", "man", "woman"),      # Should get "queen"
    ("paris", "france", "germany"), # Should get "berlin"
    ("good", "better", "bad"),      # Should get "worse"
    ("walk", "walking", "swim"),    # Should get "swimming"
    ("japan", "tokyo", "france"),   # Should get "paris"
]
```

---

## 📉 Phase 5: Dimensionality Reduction & Visualization

### Step 5.1: t-SNE Visualization
```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def visualize_embeddings_tsne(words, embeddings, perplexity=30):
    """Visualize word embeddings using t-SNE"""
    # Get vectors for words
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    
    if len(vectors) < 2:
        print("Not enough words to visualize")
        return
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    vectors_2d = tsne.fit_transform(vectors)
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    
    plt.title('t-SNE Visualization of Word Embeddings')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.tight_layout()
    return plt
```

### Step 5.2: PCA Visualization
```python
from sklearn.decomposition import PCA

def visualize_embeddings_pca(words, embeddings):
    """Visualize word embeddings using PCA"""
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    
    if len(vectors) < 2:
        return
    
    # Apply PCA
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    
    plt.title('PCA Visualization of Word Embeddings')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.tight_layout()
    return plt
```

### Step 5.3: UMAP Visualization (Better Alternative)
```python
import umap

def visualize_embeddings_umap(words, embeddings):
    """Visualize word embeddings using UMAP"""
    vectors = [embeddings[word] for word in words if word in embeddings]
    valid_words = [word for word in words if word in embeddings]
    
    if len(vectors) < 2:
        return
    
    # Apply UMAP
    reducer = umap.UMAP(n_components=2, random_state=42)
    vectors_2d = reducer.fit_transform(vectors)
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
    
    for i, word in enumerate(valid_words):
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]))
    
    plt.title('UMAP Visualization of Word Embeddings')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    return plt
```

---

## 🔄 Phase 6: Comparison - Word2Vec vs FastText vs GloVe

### Step 6.1: Out-of-Vocabulary (OOV) Handling
```python
def test_oov_handling(test_words, models_dict):
    """Test how each model handles out-of-vocabulary words"""
    results = {}
    
    for word in test_words:
        results[word] = {}
        
        for model_name, model in models_dict.items():
            try:
                if model_name == 'glove':
                    # GloVe is a dictionary
                    if word in model:
                        results[word][model_name] = "Found"
                    else:
                        results[word][model_name] = "Not Found"
                else:
                    # Gensim models
                    if word in model:
                        results[word][model_name] = "Found"
                    else:
                        results[word][model_name] = "Not Found"
            except:
                results[word][model_name] = "Error"
    
    return results
```

### Step 6.2: FastText Advantage with Subwords
```python
def demonstrate_fasttext_advantage():
    """Show how FastText handles OOV words better"""
    # These are uncommon/misspelled words
    test_words = [
        'electrification',  # Real word but uncommon
        'unhappiness',      # Compound word
        'preprocessing',    # Technical term
        'acebooking',       # Made-up verb from noun
    ]
    
    # FastText can handle these because it uses character n-grams
    # Word2Vec and GloVe will fail on words not in vocabulary
```

### Step 6.3: Performance Comparison
```python
def compare_models_performance(test_analogies, models_dict):
    """Compare models on analogy tasks"""
    results = {}
    
    for model_name, model in models_dict.items():
        correct = 0
        total = len(test_analogies)
        
        for word_a, word_b, word_c, expected in test_analogies:
            try:
                if model_name == 'glove':
                    predictions = solve_analogy(word_a, word_b, word_c, model)
                else:
                    # Gensim models have built-in analogy
                    predictions = model.most_similar(
                        positive=[word_b, word_c],
                        negative=[word_a],
                        topn=5
                    )
                
                # Check if expected word is in top predictions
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
```

---

## 🎨 Phase 7: Interactive Dashboard

### Step 7.1: Dashboard Layout
```python
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objs as go

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    html.H1("🔤 Word Embedding Explorer", className="text-center my-4"),
    
    # Model Selection
    dbc.Row([
        dbc.Col([
            html.Label("Select Embedding Model:"),
            dcc.Dropdown(
                id='model-selector',
                options=[
                    {'label': 'GloVe', 'value': 'glove'},
                    {'label': 'Word2Vec', 'value': 'word2vec'},
                    {'label': 'FastText', 'value': 'fasttext'}
                ],
                value='glove'
            )
        ], width=4)
    ], className="mb-4"),
    
    # Tabs for different features
    dcc.Tabs([
        # Tab 1: Word Similarity
        dcc.Tab(label='Word Similarity', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Enter a word:"),
                    dcc.Input(id='similarity-input', type='text', 
                             placeholder='e.g., king', className="form-control"),
                    html.Button('Find Similar', id='similarity-button', 
                               className="btn btn-primary mt-2")
                ], width=6)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    html.Div(id='similarity-output')
                ])
            ])
        ]),
        
        # Tab 2: Word Analogies
        dcc.Tab(label='Word Analogies', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Word A:"),
                    dcc.Input(id='analogy-a', placeholder='king', 
                             className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("Word B:"),
                    dcc.Input(id='analogy-b', placeholder='man', 
                             className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("Word C:"),
                    dcc.Input(id='analogy-c', placeholder='woman', 
                             className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("​"),
                    html.Button('Solve', id='analogy-button', 
                               className="btn btn-primary form-control")
                ], width=3)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    html.Div(id='analogy-output')
                ])
            ])
        ]),
        
        # Tab 3: Visualization
        dcc.Tab(label='2D Visualization', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Enter words (comma-separated):"),
                    dcc.Input(id='viz-words', 
                             placeholder='king,queen,man,woman,prince,princess',
                             className="form-control"),
                    html.Label("Visualization Method:"),
                    dcc.Dropdown(
                        id='viz-method',
                        options=[
                            {'label': 't-SNE', 'value': 'tsne'},
                            {'label': 'PCA', 'value': 'pca'},
                            {'label': 'UMAP', 'value': 'umap'}
                        ],
                        value='tsne'
                    ),
                    html.Button('Visualize', id='viz-button', 
                               className="btn btn-primary mt-2")
                ], width=6)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id='viz-plot')
                ])
            ])
        ]),
        
        # Tab 4: Model Comparison
        dcc.Tab(label='Model Comparison', children=[
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id='comparison-chart')
                ])
            ])
        ])
    ])
], fluid=True)
```

---

## 📊 Phase 8: Example Use Cases

### Example 1: Semantic Clustering
```python
# Words in similar semantic spaces
tech_words = ['computer', 'software', 'technology', 'internet', 'digital']
food_words = ['pizza', 'burger', 'restaurant', 'cooking', 'delicious']
emotion_words = ['happy', 'sad', 'angry', 'excited', 'calm']

all_words = tech_words + food_words + emotion_words
# Visualize - should form 3 clusters
```

### Example 2: Gender Bias Detection
```python
# Check for bias in embeddings
male_words = ['he', 'man', 'king', 'prince', 'father']
female_words = ['she', 'woman', 'queen', 'princess', 'mother']
professions = ['doctor', 'nurse', 'engineer', 'teacher', 'lawyer']

# Measure association of professions with gender
```

### Example 3: Language Evolution
```python
# Compare word meanings across different time periods
# (requires embeddings from different corpora/time periods)
old_meanings = ['gay', 'awful', 'nice']  # Words that changed meaning
```

---

## 🎯 Key Comparisons Summary

### GloVe
- **Pros**: Fast, global statistics, good for general use
- **Cons**: No OOV handling, fixed vocabulary
- **Best for**: General word similarity tasks

### Word2Vec
- **Pros**: Captures context well, efficient
- **Cons**: No OOV handling
- **Best for**: Analogy tasks, context-dependent meanings

### FastText
- **Pros**: Handles OOV words, works with morphology
- **Cons**: Larger model size, slower
- **Best for**: Rare words, morphologically rich languages

---

## 📝 Evaluation Metrics

1. **Similarity Accuracy**: Compare with human judgments
2. **Analogy Accuracy**: Percentage of correct analogies
3. **Coverage**: Vocabulary size and OOV handling
4. **Speed**: Inference time for similarity search
5. **Memory**: Model size and RAM usage

---

## 🚀 Bonus Features

1. **Word Math Calculator**: Interactive vector arithmetic
2. **Bias Explorer**: Detect and visualize biases
3. **Semantic Search**: Find words within semantic regions
4. **Embedding Comparison**: Side-by-side model results
5. **Custom Training**: Train embeddings on your data

---

**Next Steps**: Choose which End-to-End NLP Application to build!
