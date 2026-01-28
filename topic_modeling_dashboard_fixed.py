"""
Topic Modeling Research Dashboard - DEBUGGED VERSION
Includes better error handling and progress messages
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

print("Importing libraries...")

# Data and preprocessing
from sklearn.datasets import fetch_20newsgroups
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# LDA
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel

# NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# Visualization
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
import plotly.graph_objs as go

# Dashboard
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

print("✓ All libraries imported successfully!\n")

# ==============================================================================
# SIMPLE TEXT PREPROCESSING
# ==============================================================================

def simple_preprocess(text):
    """Simple and fast preprocessing"""
    try:
        # Lowercase and remove special characters
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove common stopwords manually
        stopwords_list = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                          'of', 'as', 'by', 'is', 'was', 'are', 'been', 'be', 'have', 'has',
                          'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
                          'it', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she',
                          'we', 'they', 'what', 'which', 'who', 'when', 'where', 'why', 'how'}
        
        words = [word for word in text.split() if word not in stopwords_list and len(word) > 3]
        return ' '.join(words)
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return ""

# ==============================================================================
# LOAD DATASET
# ==============================================================================

def load_small_dataset():
    """Load a small sample for quick testing"""
    print("Loading dataset (small sample)...")
    
    try:
        newsgroups = fetch_20newsgroups(
            subset='train',
            categories=['comp.graphics', 'sci.space', 'rec.sport.baseball'],
            remove=('headers', 'footers', 'quotes')
        )
        
        # Use only first 200 documents for speed
        documents = newsgroups.data[:200]
        print(f"✓ Loaded {len(documents)} documents\n")
        
        return documents
    
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback to dummy data
        print("Using dummy data instead...")
        return [
            "machine learning artificial intelligence deep learning neural networks",
            "basketball game sports team player score win",
            "computer graphics image processing visualization rendering",
            "space nasa rocket launch orbit satellite moon",
            "baseball game player team hit run score",
            "python programming language code software development"
        ] * 30

# ==============================================================================
# SIMPLE LDA MODEL
# ==============================================================================

def train_simple_lda(documents, num_topics=3):
    """Train a simple LDA model"""
    print(f"Training LDA with {num_topics} topics...")
    
    try:
        # Preprocess
        print("  - Preprocessing documents...")
        processed = [simple_preprocess(doc) for doc in documents]
        tokenized = [doc.split() for doc in processed]
        
        # Create dictionary and corpus
        print("  - Creating dictionary and corpus...")
        dictionary = corpora.Dictionary(tokenized)
        dictionary.filter_extremes(no_below=2, no_above=0.8, keep_n=500)
        corpus = [dictionary.doc2bow(doc) for doc in tokenized]
        
        # Train LDA
        print("  - Training model...")
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=42,
            passes=5,  # Reduced for speed
            alpha='auto'
        )
        
        print("✓ LDA training complete!\n")
        
        # Print topics
        print("LDA Topics:")
        for idx in range(num_topics):
            topic_words = model.show_topic(idx, topn=5)
            words = [word for word, _ in topic_words]
            print(f"  Topic {idx}: {', '.join(words)}")
        print()
        
        return model, corpus, dictionary, tokenized
    
    except Exception as e:
        print(f"✗ Error training LDA: {e}")
        return None, None, None, None

# ==============================================================================
# SIMPLE NMF MODEL
# ==============================================================================

def train_simple_nmf(documents, num_topics=3):
    """Train a simple NMF model"""
    print(f"Training NMF with {num_topics} topics...")
    
    try:
        # Preprocess
        print("  - Preprocessing documents...")
        processed = [simple_preprocess(doc) for doc in documents]
        
        # TF-IDF
        print("  - Creating TF-IDF matrix...")
        vectorizer = TfidfVectorizer(max_features=500, max_df=0.8, min_df=2)
        tfidf = vectorizer.fit_transform(processed)
        
        # Train NMF
        print("  - Training model...")
        model = NMF(n_components=num_topics, random_state=42, max_iter=100)
        model.fit(tfidf)
        
        print("✓ NMF training complete!\n")
        
        # Print topics
        feature_names = vectorizer.get_feature_names_out()
        print("NMF Topics:")
        for idx, topic in enumerate(model.components_):
            top_indices = topic.argsort()[-5:][::-1]
            words = [feature_names[i] for i in top_indices]
            print(f"  Topic {idx}: {', '.join(words)}")
        print()
        
        return model, vectorizer, feature_names
    
    except Exception as e:
        print(f"✗ Error training NMF: {e}")
        return None, None, None

# ==============================================================================
# SIMPLE DASHBOARD
# ==============================================================================

def create_simple_dashboard(lda_model, lda_corpus, lda_dict, nmf_model, nmf_features, num_topics=3):
    """Create a simple working dashboard"""
    print("Creating dashboard...")
    
    try:
        app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        
        # Get topic data
        lda_topics = []
        if lda_model:
            for idx in range(num_topics):
                topic_words = lda_model.show_topic(idx, topn=10)
                lda_topics.append({
                    'words': [w for w, _ in topic_words],
                    'weights': [float(p) for _, p in topic_words]
                })
        
        nmf_topics = []
        if nmf_model:
            for idx in range(num_topics):
                topic = nmf_model.components_[idx]
                top_indices = topic.argsort()[-10:][::-1]
                nmf_topics.append({
                    'words': [nmf_features[i] for i in top_indices],
                    'weights': [float(topic[i]) for i in top_indices]
                })
        
        # Layout
        app.layout = dbc.Container([
            html.H1("🔬 Topic Modeling Dashboard", className="text-center my-4"),
            html.Hr(),
            
            # Model Selector
            dbc.Row([
                dbc.Col([
                    html.Label("Select Model:", className="fw-bold"),
                    dcc.Dropdown(
                        id='model-dropdown',
                        options=[
                            {'label': 'LDA (Latent Dirichlet Allocation)', 'value': 'lda'},
                            {'label': 'NMF (Non-negative Matrix Factorization)', 'value': 'nmf'}
                        ],
                        value='lda'
                    )
                ], width=6)
            ], className="mb-4"),
            
            # Topics Display
            dbc.Row([
                dbc.Col([
                    html.H3("📊 Top Words per Topic", className="mb-3"),
                    dcc.Graph(id='topics-graph')
                ])
            ])
        ], fluid=True)
        
        # Callback
        @app.callback(
            Output('topics-graph', 'figure'),
            Input('model-dropdown', 'value')
        )
        def update_graph(selected_model):
            try:
                topics = lda_topics if selected_model == 'lda' else nmf_topics
                
                if not topics:
                    return go.Figure().add_annotation(
                        text="No data available",
                        xref="paper", yref="paper",
                        x=0.5, y=0.5, showarrow=False
                    )
                
                fig = go.Figure()
                
                for idx, topic in enumerate(topics):
                    fig.add_trace(go.Bar(
                        name=f'Topic {idx}',
                        y=topic['words'][:8],
                        x=topic['weights'][:8],
                        orientation='h'
                    ))
                
                fig.update_layout(
                    title=f'{selected_model.upper()} Topics',
                    xaxis_title='Weight',
                    yaxis_title='Words',
                    height=500,
                    barmode='group'
                )
                
                return fig
            
            except Exception as e:
                print(f"Error in callback: {e}")
                return go.Figure()
        
        print("✓ Dashboard created successfully!\n")
        return app
    
    except Exception as e:
        print(f"✗ Error creating dashboard: {e}")
        return None

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    """Main execution"""
    print("="*70)
    print("TOPIC MODELING RESEARCH DASHBOARD - DEBUG VERSION")
    print("="*70)
    print()
    
    # Load data
    documents = load_small_dataset()
    
    # Train models
    num_topics = 3
    lda_model, lda_corpus, lda_dict, lda_tokenized = train_simple_lda(documents, num_topics)
    nmf_model, nmf_vectorizer, nmf_features = train_simple_nmf(documents, num_topics)
    
    # Check if at least one model trained successfully
    if lda_model is None and nmf_model is None:
        print("✗ Both models failed to train. Please check errors above.")
        return
    
    # Create dashboard
    app = create_simple_dashboard(lda_model, lda_corpus, lda_dict, 
                                  nmf_model, nmf_features, num_topics)
    
    if app is None:
        print("✗ Failed to create dashboard")
        return
    
    # Start server
    print("="*70)
    print("🚀 Starting dashboard server...")
    print("="*70)
    print()
    print("Dashboard URL: http://127.0.0.1:8050")
    print()
    print("Press Ctrl+C to stop the server")
    print("="*70)
    print()
    
    try:
        # Try new method name first (Dash 2.x)
        app.run(debug=False, host='127.0.0.1', port=8050)
    except AttributeError:
        # Fall back to old method name (Dash 1.x)
        app.run_server(debug=False, host='127.0.0.1', port=8050)
    except Exception as e:
        print(f"\n✗ Error starting server: {e}")
        print("\nTrying alternative port 8051...")
        try:
            app.run(debug=False, host='127.0.0.1', port=8051)
            print("Dashboard URL: http://127.0.0.1:8051")
        except Exception as e2:
            print(f"✗ Failed to start on port 8051: {e2}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()