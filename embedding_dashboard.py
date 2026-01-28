import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import numpy as np
from embedding_utils import *

# ---- Load Embeddings ----
GLOVE_PATH = 'glove.6B.100d.txt'  # Update if needed
glove = load_glove_embeddings(GLOVE_PATH, vocab_size=50000)
word2vec = load_word2vec()
fasttext = load_fasttext()
models = {'glove': glove, 'word2vec': word2vec, 'fasttext': fasttext}

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    html.H1("🔤 Word Embedding Explorer", className="text-center my-4"),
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
    dcc.Tabs([
        dcc.Tab(label='Word Similarity', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Enter a word:"),
                    dcc.Input(id='similarity-input', type='text', placeholder='e.g., king', className="form-control"),
                    html.Button('Find Similar', id='similarity-button', className="btn btn-primary mt-2")
                ], width=6)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    html.Div(id='similarity-output')
                ])
            ])
        ]),
        dcc.Tab(label='Word Analogies', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Word A:"),
                    dcc.Input(id='analogy-a', placeholder='king', className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("Word B:"),
                    dcc.Input(id='analogy-b', placeholder='man', className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("Word C:"),
                    dcc.Input(id='analogy-c', placeholder='woman', className="form-control")
                ], width=3),
                dbc.Col([
                    html.Label("\u200b"),
                    html.Button('Solve', id='analogy-button', className="btn btn-primary form-control")
                ], width=3)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    html.Div(id='analogy-output')
                ])
            ])
        ]),
        dcc.Tab(label='2D Visualization', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Enter words (comma-separated):"),
                    dcc.Input(id='viz-words', placeholder='king,queen,man,woman,prince,princess', className="form-control"),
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
                    html.Button('Visualize', id='viz-button', className="btn btn-primary mt-2")
                ], width=6)
            ], className="my-3"),
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id='viz-plot')
                ])
            ])
        ]),
        dcc.Tab(label='Model Comparison', children=[
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id='comparison-chart')
                ])
            ])
        ])
    ])
], fluid=True)

# ---- Callbacks ----
@app.callback(
    Output('similarity-output', 'children'),
    Input('similarity-button', 'n_clicks'),
    State('similarity-input', 'value'),
    State('model-selector', 'value')
)
def update_similarity(n_clicks, word, model_name):
    if not n_clicks or not word:
        return ''
    model = models[model_name]
    if model_name == 'glove':
        results = find_most_similar(word, model)
    else:
        results = find_similar_gensim(word, model)
    if not results:
        return f"No similar words found for '{word}'."
    return html.Ul([html.Li(f"{w}: {sim:.3f}") for w, sim in results])

@app.callback(
    Output('analogy-output', 'children'),
    Input('analogy-button', 'n_clicks'),
    State('analogy-a', 'value'),
    State('analogy-b', 'value'),
    State('analogy-c', 'value'),
    State('model-selector', 'value')
)
def update_analogy(n_clicks, a, b, c, model_name):
    if not n_clicks or not a or not b or not c:
        return ''
    model = models[model_name]
    if model_name == 'glove':
        results = solve_analogy(a, b, c, model)
    else:
        try:
            results = model.most_similar(positive=[b, c], negative=[a], topn=5)
        except Exception:
            results = []
    if not results:
        return f"No analogy result for {a}:{b}::{c}:?"
    return html.Ul([html.Li(f"{w}: {sim:.3f}") for w, sim in results])

@app.callback(
    Output('viz-plot', 'figure'),
    Input('viz-button', 'n_clicks'),
    State('viz-words', 'value'),
    State('viz-method', 'value'),
    State('model-selector', 'value')
)
def update_viz(n_clicks, words, method, model_name):
    if not n_clicks or not words:
        return go.Figure()
    word_list = [w.strip() for w in words.split(',') if w.strip()]
    model = models[model_name]
    vectors = [model[w] if model_name != 'glove' else model.get(w) for w in word_list if (w in model if model_name != 'glove' else w in model)]
    valid_words = [w for w in word_list if (w in model if model_name != 'glove' else w in model)]
    if len(vectors) < 2:
        return go.Figure()
    if method == 'tsne':
        from sklearn.manifold import TSNE
        vectors_2d = TSNE(n_components=2, random_state=42).fit_transform(vectors)
    elif method == 'pca':
        from sklearn.decomposition import PCA
        vectors_2d = PCA(n_components=2).fit_transform(vectors)
    else:
        import umap
        vectors_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(vectors)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vectors_2d[:,0], y=vectors_2d[:,1], mode='markers+text', text=valid_words, textposition='top center'))
    fig.update_layout(title=f'{method.upper()} Visualization', xaxis_title='Dim 1', yaxis_title='Dim 2')
    return fig

@app.callback(
    Output('comparison-chart', 'figure'),
    Input('model-selector', 'value')
)
def update_comparison(model_name):
    test_analogies = [
        ('king', 'man', 'woman', 'queen'),
        ('paris', 'france', 'germany', 'berlin'),
        ('good', 'better', 'bad', 'worse'),
        ('walk', 'walking', 'swim', 'swimming'),
        ('japan', 'tokyo', 'france', 'paris'),
    ]
    results = compare_models_performance(test_analogies, models)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(results.keys()), y=[v['accuracy'] for v in results.values()], name='Analogy Accuracy'))
    fig.update_layout(title='Model Analogy Accuracy', yaxis=dict(range=[0,1]))
    return fig

if __name__ == '__main__':
    app.run(debug=True)
