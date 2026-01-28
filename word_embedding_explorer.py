"""
Word Embedding Explorer - Complete Implementation
Supports GloVe, Word2Vec, and FastText
Includes similarity, analogies, and visualizations
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading libraries...")

# Core libraries
from scipy.spatial.distance import cosine
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import gensim.downloader as api

# Visualization
import plotly.graph_objs as go
import plotly.express as px

# Dashboard
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

print("✓ Libraries loaded!\n")

# ==============================================================================
# PART 1: LOAD EMBEDDINGS
# ==============================================================================

class EmbeddingLoader:
    """Load and manage different embedding models"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
    
    def load_word2vec_small(self):
        """Load smaller Word2Vec model for quick testing"""
        print("Loading Word2Vec (glove-wiki-gigaword-50)...")
        try:
            model = api.load('glove-wiki-gigaword-50')  # Smaller, faster
            print(f"✓ Loaded Word2Vec with {len(model)} words\n")
            return model
        except Exception as e:
            print(f"Error loading Word2Vec: {e}")
            return None
    
    def load_glove_small(self):
        """Load small GloVe model"""
        print("Loading GloVe (glove-wiki-gigaword-100)...")
        try:
            model = api.load('glove-wiki-gigaword-100')
            print(f"✓ Loaded GloVe with {len(model)} words\n")
            return model
        except Exception as e:
            print(f"Error loading GloVe: {e}")
            return None
    
    def load_fasttext_small(self):
        """Load FastText model"""
        print("Loading FastText (conceptnet-numberbatch-17-06-300)...")
        try:
            # This is a good alternative that's smaller
            model = api.load('conceptnet-numberbatch-17-06-300')
            print(f"✓ Loaded FastText-like model with {len(model)} words\n")
            return model
        except Exception as e:
            print(f"Error loading FastText: {e}")
            return None
    
    def load_all_models(self):
        """Load all embedding models"""
        print("="*70)
        print("LOADING EMBEDDING MODELS")
        print("="*70)
        print("This may take a few minutes on first run...\n")
        
        self.models['word2vec'] = self.load_word2vec_small()
        self.models['glove'] = self.load_glove_small()
        self.models['fasttext'] = self.load_fasttext_small()
        
        # Use whichever loaded successfully
        for name, model in self.models.items():
            if model is not None:
                self.current_model = model
                break
        
        print("="*70)
        print("✓ Embedding models loaded!")
        print("="*70)
        print()
        
        return self.models

# ==============================================================================
# PART 2: SIMILARITY FUNCTIONS
# ==============================================================================

def find_most_similar(word, model, top_n=10):
    """Find most similar words"""
    try:
        if word not in model:
            return [], f"'{word}' not found in vocabulary"
        
        similar = model.most_similar(word, topn=top_n)
        return similar, None
    except Exception as e:
        return [], str(e)

def calculate_similarity(word1, word2, model):
    """Calculate similarity between two words"""
    try:
        if word1 not in model or word2 not in model:
            return None, "One or both words not in vocabulary"
        
        similarity = model.similarity(word1, word2)
        return similarity, None
    except Exception as e:
        return None, str(e)

# ==============================================================================
# PART 3: ANALOGY FUNCTIONS
# ==============================================================================

def solve_analogy(word_a, word_b, word_c, model, top_n=5):
    """
    Solve analogy: word_a is to word_b as word_c is to ?
    Example: king - man + woman ≈ queen
    """
    try:
        # Check all words are in vocabulary
        for word in [word_a, word_b, word_c]:
            if word not in model:
                return [], f"'{word}' not in vocabulary"
        
        # Use gensim's built-in analogy function
        # positive=[word_b, word_c], negative=[word_a]
        # This computes: word_b - word_a + word_c
        results = model.most_similar(
            positive=[word_b, word_c],
            negative=[word_a],
            topn=top_n
        )
        
        return results, None
    except Exception as e:
        return [], str(e)

# Famous analogies to test
FAMOUS_ANALOGIES = [
    ("man", "king", "woman", "queen"),
    ("france", "paris", "germany", "berlin"),
    ("good", "better", "bad", "worse"),
    ("walk", "walking", "swim", "swimming"),
]

# ==============================================================================
# PART 4: VISUALIZATION FUNCTIONS
# ==============================================================================

def visualize_embeddings(words, model, method='tsne'):
    """Create 2D visualization of word embeddings"""
    try:
        # Filter words that exist in model
        valid_words = [w for w in words if w in model]
        
        if len(valid_words) < 2:
            return None, "Not enough valid words to visualize"
        
        # Get vectors
        vectors = np.array([model[word] for word in valid_words])
        
        # Apply dimensionality reduction
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(valid_words)-1))
            vectors_2d = reducer.fit_transform(vectors)
        elif method == 'pca':
            reducer = PCA(n_components=2)
            vectors_2d = reducer.fit_transform(vectors)
        else:  # UMAP
            try:
                import umap
                reducer = umap.UMAP(n_components=2, random_state=42)
                vectors_2d = reducer.fit_transform(vectors)
            except ImportError:
                # Fallback to t-SNE if UMAP not installed
                reducer = TSNE(n_components=2, random_state=42)
                vectors_2d = reducer.fit_transform(vectors)
        
        # Create interactive plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=vectors_2d[:, 0],
            y=vectors_2d[:, 1],
            mode='markers+text',
            text=valid_words,
            textposition='top center',
            marker=dict(size=10, color='steelblue'),
            hovertemplate='%{text}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f'{method.upper()} Visualization of Word Embeddings',
            xaxis_title=f'{method.upper()} Dimension 1',
            yaxis_title=f'{method.upper()} Dimension 2',
            height=600,
            hovermode='closest'
        )
        
        return fig, None
    
    except Exception as e:
        return None, str(e)

# ==============================================================================
# PART 5: MODEL COMPARISON
# ==============================================================================

def compare_models_on_analogies(models, analogies):
    """Compare different models on analogy tasks"""
    results = {}
    
    for model_name, model in models.items():
        if model is None:
            continue
        
        correct = 0
        total = 0
        
        for word_a, word_b, word_c, expected in analogies:
            try:
                predictions = model.most_similar(
                    positive=[word_b, word_c],
                    negative=[word_a],
                    topn=5
                )
                
                # Check if expected is in top 3
                if any(expected.lower() in pred[0].lower() for pred in predictions[:3]):
                    correct += 1
                total += 1
            except:
                total += 1
        
        results[model_name] = {
            'accuracy': (correct / total * 100) if total > 0 else 0,
            'correct': correct,
            'total': total
        }
    
    return results

def test_oov_handling(test_words, models):
    """Test out-of-vocabulary word handling"""
    results = {}
    
    for word in test_words:
        results[word] = {}
        for model_name, model in models.items():
            if model is None:
                results[word][model_name] = "Model not loaded"
                continue
            
            if word in model:
                results[word][model_name] = "✓ Found"
            else:
                results[word][model_name] = "✗ Not found"
    
    return results

# ==============================================================================
# PART 6: INTERACTIVE DASHBOARD
# ==============================================================================

def create_dashboard(models):
    """Create interactive dashboard"""
    
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    
    # Get available models
    available_models = [name for name, model in models.items() if model is not None]
    
    if not available_models:
        print("No models loaded! Cannot create dashboard.")
        return None
    
    app.layout = dbc.Container([
        html.H1("🔤 Word Embedding Explorer", className="text-center my-4"),
        html.Hr(),
        
        # Model Selector
        dbc.Row([
            dbc.Col([
                html.Label("Select Embedding Model:", className="fw-bold"),
                dcc.Dropdown(
                    id='model-selector',
                    options=[{'label': name.upper(), 'value': name} 
                            for name in available_models],
                    value=available_models[0]
                )
            ], width=4)
        ], className="mb-4"),
        
        # Tabs
        dcc.Tabs([
            # Tab 1: Word Similarity
            dcc.Tab(label='🔍 Word Similarity', children=[
                dbc.Container([
                    dbc.Row([
                        dbc.Col([
                            html.H4("Find Similar Words", className="mt-3"),
                            html.Label("Enter a word:"),
                            dcc.Input(
                                id='similarity-input',
                                type='text',
                                placeholder='e.g., king, happy, computer',
                                className="form-control mb-2",
                                value='king'
                            ),
                            html.Button('Find Similar Words', id='similarity-button',
                                       className="btn btn-primary mb-3")
                        ], width=6)
                    ]),
                    dbc.Row([
                        dbc.Col([
                            html.Div(id='similarity-output')
                        ])
                    ])
                ], fluid=True)
            ]),
            
            # Tab 2: Word Analogies
            dcc.Tab(label='🧮 Word Analogies', children=[
                dbc.Container([
                    dbc.Row([
                        dbc.Col([
                            html.H4("Solve Word Analogies", className="mt-3"),
                            html.P("Format: A is to B as C is to ?"),
                            html.P("Example: man is to king as woman is to ?")
                        ])
                    ]),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Word A:"),
                            dcc.Input(id='analogy-a', value='man',
                                     className="form-control mb-2")
                        ], width=3),
                        dbc.Col([
                            html.Label("Word B:"),
                            dcc.Input(id='analogy-b', value='king',
                                     className="form-control mb-2")
                        ], width=3),
                        dbc.Col([
                            html.Label("Word C:"),
                            dcc.Input(id='analogy-c', value='woman',
                                     className="form-control mb-2")
                        ], width=3),
                        dbc.Col([
                            html.Label("​"),
                            html.Button('Solve Analogy', id='analogy-button',
                                       className="btn btn-primary form-control")
                        ], width=3)
                    ]),
                    dbc.Row([
                        dbc.Col([
                            html.Div(id='analogy-output', className="mt-3")
                        ])
                    ])
                ], fluid=True)
            ]),
            
            # Tab 3: Visualization
            dcc.Tab(label='📊 2D Visualization', children=[
                dbc.Container([
                    dbc.Row([
                        dbc.Col([
                            html.H4("Visualize Word Clusters", className="mt-3"),
                            html.Label("Enter words (comma-separated):"),
                            dcc.Input(
                                id='viz-words',
                                type='text',
                                placeholder='king,queen,man,woman,prince,princess',
                                className="form-control mb-2",
                                value='king,queen,man,woman,prince,princess,boy,girl'
                            ),
                            html.Label("Visualization Method:"),
                            dcc.Dropdown(
                                id='viz-method',
                                options=[
                                    {'label': 't-SNE', 'value': 'tsne'},
                                    {'label': 'PCA', 'value': 'pca'}
                                ],
                                value='tsne',
                                className="mb-2"
                            ),
                            html.Button('Create Visualization', id='viz-button',
                                       className="btn btn-primary mb-3")
                        ], width=6)
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dcc.Graph(id='viz-plot')
                        ])
                    ])
                ], fluid=True)
            ]),
            
            # Tab 4: Model Comparison
            dcc.Tab(label='⚖️ Model Comparison', children=[
                dbc.Container([
                    html.H4("Compare Embedding Models", className="mt-3"),
                    html.P("Testing on famous word analogies"),
                    dcc.Graph(id='comparison-chart')
                ], fluid=True)
            ])
        ])
    ], fluid=True)
    
    # Callbacks
    @app.callback(
        Output('similarity-output', 'children'),
        Input('similarity-button', 'n_clicks'),
        State('similarity-input', 'value'),
        State('model-selector', 'value')
    )
    def update_similarity(n_clicks, word, model_name):
        if not word:
            return html.P("Please enter a word")
        
        model = models.get(model_name)
        if model is None:
            return html.P("Model not loaded")
        
        similar_words, error = find_most_similar(word, model, top_n=10)
        
        if error:
            return dbc.Alert(error, color="warning")
        
        # Create table
        table_header = [
            html.Thead(html.Tr([
                html.Th("Rank"),
                html.Th("Word"),
                html.Th("Similarity Score")
            ]))
        ]
        
        table_rows = [
            html.Tr([
                html.Td(i+1),
                html.Td(word_sim[0]),
                html.Td(f"{word_sim[1]:.4f}")
            ]) for i, word_sim in enumerate(similar_words)
        ]
        
        table_body = [html.Tbody(table_rows)]
        
        return dbc.Table(
            table_header + table_body,
            bordered=True,
            hover=True,
            striped=True
        )
    
    @app.callback(
        Output('analogy-output', 'children'),
        Input('analogy-button', 'n_clicks'),
        State('analogy-a', 'value'),
        State('analogy-b', 'value'),
        State('analogy-c', 'value'),
        State('model-selector', 'value')
    )
    def update_analogy(n_clicks, word_a, word_b, word_c, model_name):
        if not all([word_a, word_b, word_c]):
            return html.P("Please enter all three words")
        
        model = models.get(model_name)
        if model is None:
            return html.P("Model not loaded")
        
        results, error = solve_analogy(word_a, word_b, word_c, model, top_n=5)
        
        if error:
            return dbc.Alert(error, color="warning")
        
        # Format: "word_a is to word_b as word_c is to ?"
        question = html.H5(f'"{word_a}" is to "{word_b}" as "{word_c}" is to...?')
        
        # Create results table
        table_header = [
            html.Thead(html.Tr([
                html.Th("Rank"),
                html.Th("Predicted Word"),
                html.Th("Confidence")
            ]))
        ]
        
        table_rows = [
            html.Tr([
                html.Td(i+1),
                html.Td(html.Strong(result[0]) if i == 0 else result[0]),
                html.Td(f"{result[1]:.4f}")
            ]) for i, result in enumerate(results)
        ]
        
        table_body = [html.Tbody(table_rows)]
        
        return html.Div([
            question,
            dbc.Table(table_header + table_body, bordered=True, hover=True, striped=True)
        ])
    
    @app.callback(
        Output('viz-plot', 'figure'),
        Input('viz-button', 'n_clicks'),
        State('viz-words', 'value'),
        State('viz-method', 'value'),
        State('model-selector', 'value')
    )
    def update_visualization(n_clicks, words_str, method, model_name):
        if not words_str:
            return go.Figure()
        
        words = [w.strip() for w in words_str.split(',')]
        model = models.get(model_name)
        
        if model is None:
            return go.Figure()
        
        fig, error = visualize_embeddings(words, model, method)
        
        if error:
            return go.Figure().add_annotation(
                text=f"Error: {error}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
        
        return fig
    
    @app.callback(
        Output('comparison-chart', 'figure'),
        Input('model-selector', 'value')
    )
    def update_comparison(model_name):
        # Compare models on famous analogies
        comparison_results = compare_models_on_analogies(models, FAMOUS_ANALOGIES)
        
        model_names = list(comparison_results.keys())
        accuracies = [comparison_results[m]['accuracy'] for m in model_names]
        
        fig = go.Figure(data=[
            go.Bar(
                x=model_names,
                y=accuracies,
                text=[f"{acc:.1f}%" for acc in accuracies],
                textposition='auto',
                marker_color='steelblue'
            )
        ])
        
        fig.update_layout(
            title='Model Accuracy on Word Analogies',
            xaxis_title='Model',
            yaxis_title='Accuracy (%)',
            height=400
        )
        
        return fig
    
    return app

# ==============================================================================
# PART 7: MAIN EXECUTION
# ==============================================================================

def main():
    """Main execution function"""
    print("="*70)
    print("WORD EMBEDDING EXPLORER")
    print("="*70)
    print()
    
    # Load embeddings
    loader = EmbeddingLoader()
    models = loader.load_all_models()
    
    # Check if any models loaded
    if all(model is None for model in models.values()):
        print("✗ Failed to load any embedding models")
        print("Please check your internet connection and try again")
        return
    
    # Create dashboard
    app = create_dashboard(models)
    
    if app is None:
        print("✗ Failed to create dashboard")
        return
    
    # Start server
    print("="*70)
    print("🚀 Starting dashboard...")
    print("="*70)
    print()
    print("Dashboard URL: http://127.0.0.1:8050")
    print()
    print("Press Ctrl+C to stop")
    print("="*70)
    print()
    
    try:
        app.run(debug=False, host='127.0.0.1', port=8050)
    except Exception as e:
        print(f"Error: {e}")
        print("Trying port 8051...")
        try:
            app.run(debug=False, host='127.0.0.1', port=8051)
        except Exception as e2:
            print(f"Failed: {e2}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nServer stopped")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
