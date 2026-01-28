# Topic Modeling Research Dashboard - Complete Implementation Guide

## 📋 Project Overview
Build an interactive dashboard that compares LDA, NMF, and BERTopic models for topic discovery, with visualizations and performance metrics.

---

## 🎯 Phase 1: Environment Setup

### Step 1.1: Install Required Packages
```bash
# Core libraries
pip install numpy pandas scikit-learn

# Topic modeling
pip install gensim pyLDAvis

# NLP and preprocessing
pip install nltk spacy

# Visualization and dashboard
pip install plotly dash dash-bootstrap-components

# Evaluation
pip install wordcloud matplotlib seaborn

# Bonus: BERTopic
pip install bertopic sentence-transformers umap-learn hdbscan
```

### Step 1.2: Download Required Data
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# For spaCy (optional but recommended)
# python -m spacy download en_core_web_sm
```

---

## 📊 Phase 2: Data Preparation

### Step 2.1: Load the Dataset
```python
from sklearn.datasets import fetch_20newsgroups

# Load 20 Newsgroups dataset
categories = ['alt.atheism', 'talk.religion.misc', 
              'comp.graphics', 'sci.space',
              'rec.sport.baseball', 'rec.sport.hockey']

# Training data
newsgroups_train = fetch_20newsgroups(
    subset='train',
    categories=categories,
    remove=('headers', 'footers', 'quotes')
)

# Get documents and labels
documents = newsgroups_train.data
labels = newsgroups_train.target
```

### Step 2.2: Text Preprocessing
```python
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) 
                  for token in tokens 
                  if token not in self.stop_words and len(token) > 3]
        return tokens
    
    def preprocess(self, text):
        cleaned = self.clean_text(text)
        tokens = self.tokenize_and_lemmatize(cleaned)
        return ' '.join(tokens)

# Apply preprocessing
preprocessor = TextPreprocessor()
processed_docs = [preprocessor.preprocess(doc) for doc in documents]
```

---

## 🔬 Phase 3: LDA Model Implementation

### Step 3.1: Prepare LDA Input
```python
from gensim import corpora
from gensim.models import LdaModel
from gensim.models import CoherenceModel

# Tokenize documents
tokenized_docs = [doc.split() for doc in processed_docs]

# Create dictionary and corpus
dictionary = corpora.Dictionary(tokenized_docs)

# Filter extremes
dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=1000)

# Create corpus (bag of words)
corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
```

### Step 3.2: Train LDA Model
```python
# Train LDA
num_topics = 6
lda_model = LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=num_topics,
    random_state=42,
    update_every=1,
    chunksize=100,
    passes=10,
    alpha='auto',
    per_word_topics=True
)

# Print topics
for idx, topic in lda_model.print_topics(-1):
    print(f'Topic {idx}: {topic}\n')
```

### Step 3.3: Evaluate LDA
```python
# Coherence Score
coherence_model_lda = CoherenceModel(
    model=lda_model,
    texts=tokenized_docs,
    dictionary=dictionary,
    coherence='c_v'
)
coherence_lda = coherence_model_lda.get_coherence()
print(f'LDA Coherence Score: {coherence_lda}')

# Perplexity
perplexity_lda = lda_model.log_perplexity(corpus)
print(f'LDA Perplexity: {perplexity_lda}')
```

---

## 🔬 Phase 4: NMF Model Implementation

### Step 4.1: Prepare NMF Input
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# Create TF-IDF matrix
vectorizer = TfidfVectorizer(
    max_df=0.5,
    min_df=5,
    max_features=1000,
    stop_words='english'
)

tfidf_matrix = vectorizer.fit_transform(processed_docs)
feature_names = vectorizer.get_feature_names_out()
```

### Step 4.2: Train NMF Model
```python
# Train NMF
nmf_model = NMF(
    n_components=num_topics,
    random_state=42,
    init='nndsvda',
    max_iter=200
)

nmf_topics = nmf_model.fit_transform(tfidf_matrix)

# Print topics
def display_topics(model, feature_names, num_top_words=10):
    topics = []
    for topic_idx, topic in enumerate(model.components_):
        top_indices = topic.argsort()[-num_top_words:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        topics.append(top_words)
        print(f"Topic {topic_idx}: {' '.join(top_words)}")
    return topics

nmf_topics_list = display_topics(nmf_model, feature_names)
```

### Step 4.3: Evaluate NMF
```python
from sklearn.metrics import silhouette_score

# Reconstruction error
reconstruction_err = nmf_model.reconstruction_err_
print(f'NMF Reconstruction Error: {reconstruction_err}')

# Topic coherence (using gensim)
nmf_topics_tokens = [[word for word in topic] for topic in nmf_topics_list]

coherence_model_nmf = CoherenceModel(
    topics=nmf_topics_tokens,
    texts=tokenized_docs,
    dictionary=dictionary,
    coherence='c_v'
)
coherence_nmf = coherence_model_nmf.get_coherence()
print(f'NMF Coherence Score: {coherence_nmf}')
```

---

## 🎨 Phase 5: pyLDAvis Visualization

### Step 5.1: Create LDA Visualization
```python
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis

# Prepare visualization
lda_vis = gensimvis.prepare(lda_model, corpus, dictionary)

# Save to HTML
pyLDAvis.save_html(lda_vis, 'lda_visualization.html')

# For embedding in dashboard (get HTML string)
lda_html = pyLDAvis.prepared_data_to_html(lda_vis)
```

---

## 🤖 Phase 6: BERTopic Implementation (Bonus)

### Step 6.1: Train BERTopic Model
```python
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

# Use a pre-trained sentence transformer
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

# Train BERTopic
bertopic_model = BERTopic(
    embedding_model=sentence_model,
    nr_topics=num_topics,
    verbose=True,
    calculate_probabilities=True
)

topics, probs = bertopic_model.fit_transform(processed_docs)

# Get topic info
topic_info = bertopic_model.get_topic_info()
print(topic_info)
```

### Step 6.2: Visualize BERTopic
```python
# Visualize topics
fig1 = bertopic_model.visualize_topics()
fig1.write_html('bertopic_topics.html')

# Visualize documents
fig2 = bertopic_model.visualize_documents(processed_docs)
fig2.write_html('bertopic_documents.html')

# Visualize hierarchy
fig3 = bertopic_model.visualize_hierarchy()
fig3.write_html('bertopic_hierarchy.html')
```

---

## 📊 Phase 7: Build Interactive Dashboard

### Step 7.1: Create Dashboard Structure
```python
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import plotly.express as px

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Dashboard layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Topic Modeling Research Dashboard", 
                   className="text-center mb-4")
        ])
    ]),
    
    # Model Selection
    dbc.Row([
        dbc.Col([
            html.Label("Select Model:"),
            dcc.Dropdown(
                id='model-selector',
                options=[
                    {'label': 'LDA (Latent Dirichlet Allocation)', 'value': 'lda'},
                    {'label': 'NMF (Non-negative Matrix Factorization)', 'value': 'nmf'},
                    {'label': 'BERTopic (Transformer-based)', 'value': 'bertopic'}
                ],
                value='lda'
            )
        ], width=6)
    ], className="mb-4"),
    
    # Metrics Comparison
    dbc.Row([
        dbc.Col([
            html.H3("Model Performance Metrics"),
            dcc.Graph(id='metrics-comparison')
        ])
    ], className="mb-4"),
    
    # Topic Visualization
    dbc.Row([
        dbc.Col([
            html.H3("Topic Visualization"),
            html.Iframe(id='topic-visualization', 
                       style={'width': '100%', 'height': '800px'})
        ])
    ], className="mb-4"),
    
    # Top Words per Topic
    dbc.Row([
        dbc.Col([
            html.H3("Top Words per Topic"),
            dcc.Graph(id='top-words-chart')
        ])
    ], className="mb-4"),
    
    # Topic Distribution
    dbc.Row([
        dbc.Col([
            html.H3("Topic Distribution"),
            dcc.Graph(id='topic-distribution')
        ])
    ])
], fluid=True)
```

### Step 7.2: Add Callbacks
```python
@app.callback(
    Output('metrics-comparison', 'figure'),
    Input('model-selector', 'value')
)
def update_metrics(selected_model):
    metrics_data = {
        'Model': ['LDA', 'NMF', 'BERTopic'],
        'Coherence Score': [coherence_lda, coherence_nmf, 0.65],  # Example
        'Perplexity': [abs(perplexity_lda), reconstruction_err, None]
    }
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Coherence Score',
        x=metrics_data['Model'],
        y=metrics_data['Coherence Score'],
        marker_color='steelblue'
    ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Score',
        barmode='group'
    )
    
    return fig

@app.callback(
    Output('topic-visualization', 'srcDoc'),
    Input('model-selector', 'value')
)
def update_visualization(selected_model):
    if selected_model == 'lda':
        return lda_html
    elif selected_model == 'nmf':
        # Create custom NMF visualization
        return "<h3>NMF Visualization (Custom)</h3>"
    else:
        # BERTopic visualization
        with open('bertopic_topics.html', 'r') as f:
            return f.read()

@app.callback(
    Output('top-words-chart', 'figure'),
    Input('model-selector', 'value')
)
def update_top_words(selected_model):
    # Get top words for selected model
    if selected_model == 'lda':
        topics_data = []
        for idx in range(num_topics):
            topic_words = lda_model.show_topic(idx, topn=10)
            topics_data.append({
                'topic': f'Topic {idx}',
                'words': [word for word, _ in topic_words],
                'weights': [weight for _, weight in topic_words]
            })
    
    # Create horizontal bar chart
    fig = go.Figure()
    
    for topic_data in topics_data[:3]:  # Show first 3 topics
        fig.add_trace(go.Bar(
            name=topic_data['topic'],
            y=topic_data['words'],
            x=topic_data['weights'],
            orientation='h'
        ))
    
    fig.update_layout(
        title='Top Words by Topic',
        xaxis_title='Weight',
        yaxis_title='Words',
        height=400
    )
    
    return fig

@app.callback(
    Output('topic-distribution', 'figure'),
    Input('model-selector', 'value')
)
def update_distribution(selected_model):
    # Calculate topic distribution across documents
    if selected_model == 'lda':
        topic_counts = [0] * num_topics
        for doc_topics in lda_model.get_document_topics(corpus):
            dominant_topic = max(doc_topics, key=lambda x: x[1])[0]
            topic_counts[dominant_topic] += 1
    
    fig = go.Figure(data=[go.Pie(
        labels=[f'Topic {i}' for i in range(num_topics)],
        values=topic_counts,
        hole=.3
    )])
    
    fig.update_layout(title='Document Distribution Across Topics')
    
    return fig
```

### Step 7.3: Run the Dashboard
```python
if __name__ == '__main__':
    app.run_server(debug=True, port=8050)
```

---

## 📈 Phase 8: Model Comparison

### Step 8.1: Create Comparison Table
```python
import pandas as pd

comparison_df = pd.DataFrame({
    'Model': ['LDA', 'NMF', 'BERTopic'],
    'Coherence Score': [coherence_lda, coherence_nmf, 0.65],
    'Training Time': ['2.3s', '1.1s', '15.2s'],
    'Interpretability': ['High', 'Medium', 'Very High'],
    'Scalability': ['Good', 'Excellent', 'Medium'],
    'Best For': [
        'Traditional topic discovery',
        'Fast, sparse topics',
        'Context-aware topics'
    ]
})

print(comparison_df.to_string(index=False))
```

### Step 8.2: Visualize Comparison
```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Coherence comparison
sns.barplot(x='Model', y='Coherence Score', data=comparison_df, ax=axes[0])
axes[0].set_title('Coherence Score Comparison')
axes[0].set_ylim(0, 1)

# Create a custom visualization for characteristics
characteristics = comparison_df[['Model', 'Interpretability', 'Scalability']].copy()
characteristics['Interpretability_Score'] = [0.8, 0.6, 0.95]
characteristics['Scalability_Score'] = [0.7, 0.9, 0.6]

x = range(len(characteristics))
width = 0.35

axes[1].bar([i - width/2 for i in x], characteristics['Interpretability_Score'], 
           width, label='Interpretability')
axes[1].bar([i + width/2 for i in x], characteristics['Scalability_Score'], 
           width, label='Scalability')
axes[1].set_xticks(x)
axes[1].set_xticklabels(characteristics['Model'])
axes[1].set_title('Model Characteristics')
axes[1].legend()

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
```

---

## 🎯 Phase 9: Advanced Features

### Step 9.1: Hyperparameter Tuning for LDA
```python
def compute_coherence_values(dictionary, corpus, texts, limit, start=2, step=3):
    coherence_values = []
    model_list = []
    
    for num_topics in range(start, limit, step):
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=42,
            passes=10
        )
        model_list.append(model)
        
        coherence_model = CoherenceModel(
            model=model,
            texts=texts,
            dictionary=dictionary,
            coherence='c_v'
        )
        coherence_values.append(coherence_model.get_coherence())
    
    return model_list, coherence_values

# Find optimal number of topics
model_list, coherence_values = compute_coherence_values(
    dictionary=dictionary,
    corpus=corpus,
    texts=tokenized_docs,
    start=2,
    limit=20,
    step=2
)

# Plot
x = range(2, 20, 2)
plt.plot(x, coherence_values)
plt.xlabel("Number of Topics")
plt.ylabel("Coherence Score")
plt.title("Optimal Number of Topics")
plt.show()
```

### Step 9.2: Topic Evolution Over Time
```python
# If you have timestamped data
def analyze_topic_evolution(documents_by_time, time_periods):
    evolution_data = []
    
    for period, docs in zip(time_periods, documents_by_time):
        # Train model on time slice
        tokens = [doc.split() for doc in docs]
        corpus_slice = [dictionary.doc2bow(doc) for doc in tokens]
        
        model_slice = LdaModel(
            corpus=corpus_slice,
            id2word=dictionary,
            num_topics=num_topics,
            passes=5
        )
        
        evolution_data.append({
            'period': period,
            'model': model_slice,
            'dominant_topics': get_dominant_topics(model_slice, corpus_slice)
        })
    
    return evolution_data
```

### Step 9.3: Interactive Topic Explorer
```python
def create_topic_explorer():
    # Add search functionality
    search_layout = html.Div([
        dcc.Input(
            id='search-input',
            type='text',
            placeholder='Search documents...',
            style={'width': '100%', 'padding': '10px'}
        ),
        html.Div(id='search-results', style={'margin-top': '20px'})
    ])
    
    return search_layout

@app.callback(
    Output('search-results', 'children'),
    Input('search-input', 'value')
)
def search_documents(query):
    if not query:
        return ""
    
    # Search in processed documents
    results = []
    for idx, doc in enumerate(processed_docs):
        if query.lower() in doc.lower():
            # Get topic distribution
            bow = dictionary.doc2bow(doc.split())
            doc_topics = lda_model.get_document_topics(bow)
            dominant_topic = max(doc_topics, key=lambda x: x[1])
            
            results.append(html.Div([
                html.H5(f"Document {idx}"),
                html.P(f"Dominant Topic: {dominant_topic[0]} "
                      f"(confidence: {dominant_topic[1]:.2f})"),
                html.P(documents[idx][:200] + "...")
            ], style={'border': '1px solid #ddd', 'padding': '10px', 
                     'margin': '10px 0'}))
            
            if len(results) >= 5:
                break
    
    return results
```

---

## 🚀 Phase 10: Final Steps

### Step 10.1: Complete Project Structure
```
topic_modeling_project/
│
├── data/
│   └── processed/
│
├── models/
│   ├── lda_model/
│   ├── nmf_model/
│   └── bertopic_model/
│
├── visualizations/
│   ├── lda_visualization.html
│   ├── bertopic_topics.html
│   └── model_comparison.png
│
├── src/
│   ├── preprocessing.py
│   ├── lda_model.py
│   ├── nmf_model.py
│   ├── bertopic_model.py
│   ├── evaluation.py
│   └── dashboard.py
│
├── requirements.txt
├── README.md
└── main.py
```

### Step 10.2: Create Main Script
```python
# main.py
from src.preprocessing import TextPreprocessor, load_data
from src.lda_model import train_lda, evaluate_lda
from src.nmf_model import train_nmf, evaluate_nmf
from src.bertopic_model import train_bertopic
from src.dashboard import create_dashboard

def main():
    # Load and preprocess data
    print("Loading data...")
    documents = load_data()
    
    print("Preprocessing...")
    processed_docs = preprocess_documents(documents)
    
    # Train models
    print("Training LDA...")
    lda_model, lda_metrics = train_lda(processed_docs)
    
    print("Training NMF...")
    nmf_model, nmf_metrics = train_nmf(processed_docs)
    
    print("Training BERTopic...")
    bertopic_model, bertopic_metrics = train_bertopic(processed_docs)
    
    # Create dashboard
    print("Launching dashboard...")
    app = create_dashboard(lda_model, nmf_model, bertopic_model)
    app.run_server(debug=True)

if __name__ == "__main__":
    main()
```

### Step 10.3: Documentation
Create a comprehensive README.md with:
- Project description
- Installation instructions
- Usage examples
- Model comparison results
- Screenshots
- Future improvements

---

## 📚 Key Takeaways

### LDA (Latent Dirichlet Allocation)
- **Pros**: Probabilistic, interpretable, good for traditional topic modeling
- **Cons**: Slower, requires tuning, assumes bag-of-words
- **Best for**: Academic research, document categorization

### NMF (Non-negative Matrix Factorization)
- **Pros**: Fast, produces sparse topics, works well with TF-IDF
- **Cons**: Less interpretable distributions, deterministic
- **Best for**: Large-scale applications, real-time processing

### BERTopic
- **Pros**: Context-aware, best coherence, handles semantics
- **Cons**: Computationally expensive, requires more memory
- **Best for**: Modern NLP tasks, when quality > speed

---

## 🔧 Troubleshooting Tips

1. **Memory Issues**: Use smaller subsets of data or reduce max_features
2. **Poor Coherence**: Try different preprocessing, increase passes, tune alpha/beta
3. **Slow Training**: Reduce number of passes, use smaller vocabulary
4. **Dashboard Not Loading**: Check port availability, verify all files exist
5. **BERTopic Errors**: Ensure CUDA is available or use CPU-based models

---

## 📈 Next Steps

1. Experiment with different datasets (arXiv papers, news articles)
2. Add real-time topic prediction
3. Implement topic labeling with GPT
4. Add user authentication
5. Deploy to cloud (Heroku, AWS, GCP)
6. Add A/B testing for model comparison
7. Implement active learning for topic refinement

---

## 📝 Evaluation Checklist

- [ ] LDA model trained and evaluated
- [ ] NMF model trained and evaluated
- [ ] BERTopic model implemented
- [ ] pyLDAvis visualization created
- [ ] Dashboard with all three models
- [ ] Coherence scores calculated
- [ ] Perplexity/reconstruction errors computed
- [ ] Interactive comparison features
- [ ] Documentation completed
- [ ] Code organized and modular

---

**Good luck with your implementation!** 🚀
