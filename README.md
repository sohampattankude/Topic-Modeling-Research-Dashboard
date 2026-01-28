# 🔬 Topic Modeling Research Dashboard - Quick Start Guide

A comprehensive implementation comparing LDA, NMF, and BERTopic models with interactive visualizations.

## 🚀 Quick Start (5 Minutes)

### Step 1: Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv topic_env
source topic_env/bin/activate  # On Windows: topic_env\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### Step 2: Download NLTK Data
```python
# Run this in Python console
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### Step 2.1: Download GloVe Embeddings
**Note:** The GloVe file is too large for GitHub. Download it manually from:
https://nlp.stanford.edu/projects/glove/
Place `glove.6B.100d.txt` in the project folder after downloading.

### Step 3: Run the Dashboard
```bash
python topic_modeling_dashboard.py
```

### Step 4: Open Browser
Navigate to: **http://127.0.0.1:8050**

---

## 📋 What You'll Get

✅ **LDA Model** with pyLDAvis interactive visualization  
✅ **NMF Model** with TF-IDF weighting  
✅ **Coherence & Perplexity** metrics  
✅ **Interactive Dashboard** with model comparison  
✅ **Topic Distribution** visualizations  
✅ **Top Words** per topic analysis  

### Optional: BERTopic
To add transformer-based topic modeling:

```bash
pip install bertopic sentence-transformers umap-learn hdbscan
```

Uncomment BERTopic lines in `requirements.txt` and re-run.

---

## 📊 Features

### 1. Model Comparison
- Side-by-side coherence scores
- Perplexity vs reconstruction error
- Training time comparison

### 2. Interactive Visualizations
- **LDA**: Full pyLDAvis interactive plot
- **NMF**: Custom topic visualization
- **BERTopic**: Topic hierarchy and clusters

### 3. Topic Analysis
- Top 10 words per topic with weights
- Document-topic distributions
- Topic prevalence across corpus

### 4. Dashboard Components
- Model selector dropdown
- Real-time metric updates
- Interactive topic explorer
- Downloadable visualizations

---

## 🎯 Usage Examples

### Basic Usage
```python
from topic_modeling_dashboard import LDATopicModel, NMFTopicModel

# Load your data
documents = ["text 1", "text 2", ...]

# LDA
lda = LDATopicModel(num_topics=10)
lda.train(documents)
coherence, perplexity = lda.evaluate(documents)

# NMF
nmf = NMFTopicModel(num_topics=10)
nmf.train(documents)
topics = nmf.get_topics()
```

### Custom Dataset
```python
# Replace the load_dataset() function with your data
def load_custom_data():
    # Load from CSV, database, etc.
    import pandas as pd
    df = pd.read_csv('your_data.csv')
    return df['text'].tolist(), df['label'].tolist()
```

### Hyperparameter Tuning
```python
# Try different numbers of topics
for n_topics in [5, 10, 15, 20]:
    lda = LDATopicModel(num_topics=n_topics)
    lda.train(documents)
    print(f"Topics: {n_topics}, Coherence: {lda.coherence}")
```

---

## 📈 Performance Tips

### For Large Datasets
1. **Reduce sample size** for testing:
   ```python
   documents = documents[:1000]  # Use first 1000 docs
   ```

2. **Adjust vocabulary size**:
   ```python
   dictionary.filter_extremes(no_below=10, no_above=0.3, keep_n=500)
   ```

3. **Use fewer passes**:
   ```python
   LDATopicModel(num_topics=10, passes=5)  # Instead of 10
   ```

### For Better Topics
1. **More preprocessing**:
   - Add domain-specific stopwords
   - Use bigrams/trigrams
   - Apply POS tagging

2. **Tune hyperparameters**:
   - LDA: alpha, beta, passes
   - NMF: init method, max_iter
   - BERTopic: embedding model, clustering params

---

## 🔧 Customization

### Change Color Scheme
```python
# In create_dashboard()
external_stylesheets=[dbc.themes.DARKLY]  # or FLATLY, CERULEAN, etc.
```

### Add More Metrics
```python
# In evaluate() methods
from sklearn.metrics import silhouette_score
# Calculate and display additional metrics
```

### Save Models
```python
# LDA
lda_model.model.save('models/lda_model')

# NMF
import joblib
joblib.dump(nmf_model.model, 'models/nmf_model.pkl')
```

---

## 📚 Understanding the Metrics

### Coherence Score (Higher is Better)
- Measures semantic similarity between top words
- Range: 0 to 1
- **Good**: > 0.5
- **Excellent**: > 0.7

### Perplexity (Lower is Better)
- Measures how well model predicts sample
- Only for probabilistic models (LDA)
- Compare relatively, not absolutely

### Reconstruction Error (Lower is Better)
- NMF-specific metric
- Measures matrix factorization quality
- Lower = better fit

---

## 🐛 Troubleshooting

### Error: "No module named 'nltk'"
```bash
pip install nltk
```

### Error: "Resource stopwords not found"
```python
import nltk
nltk.download('all')  # Download all resources
```

### Dashboard won't load
- Check port 8050 is available
- Try different port: `app.run_server(port=8051)`
- Check firewall settings

### Memory Error
- Reduce sample size
- Reduce max_features in vectorizer
- Use smaller embedding model for BERTopic

### BERTopic is slow
- Use CPU instead of GPU for small datasets
- Reduce nr_topics parameter
- Use lighter sentence transformer model

---

## 📦 Project Structure

```
topic_modeling_project/
│
├── topic_modeling_dashboard.py  # Main script
├── requirements.txt              # Dependencies
├── topic_modeling_guide.md       # Complete guide
├── README.md                     # This file
│
├── models/                       # Saved models (created on first run)
│   ├── lda_model/
│   ├── nmf_model/
│   └── bertopic_model/
│
└── visualizations/               # Saved visualizations
    ├── lda_visualization.html
    └── model_comparison.png
```

---

## 🎓 Learning Resources

### Topic Modeling Basics
- [Gensim LDA Tutorial](https://radimrehurek.com/gensim/auto_examples/tutorials/run_lda.html)
- [scikit-learn NMF Guide](https://scikit-learn.org/stable/modules/decomposition.html#nmf)
- [BERTopic Documentation](https://maartengr.github.io/BERTopic/)

### Evaluation Metrics
- [Topic Coherence](https://towardsdatascience.com/evaluate-topic-model-in-python-latent-dirichlet-allocation-lda-7d57484bb5d0)
- [Perplexity Explained](https://en.wikipedia.org/wiki/Perplexity)

### Visualization
- [pyLDAvis Paper](https://github.com/bmabey/pyLDAvis)
- [Plotly Dash](https://dash.plotly.com/)

---

## 🚀 Next Steps

1. **Try different datasets**
   - arXiv papers
   - News articles
   - Social media posts
   - Your own data

2. **Experiment with preprocessing**
   - Add bigrams/trigrams
   - Use POS tagging
   - Domain-specific stopwords

3. **Advanced features**
   - Dynamic topic modeling
   - Hierarchical topics
   - Multi-lingual support
   - Real-time updates

4. **Deploy**
   - Heroku
   - AWS Elastic Beanstalk
   - Google Cloud Run
   - Docker container

---

## 📝 Example Output

```
================================================================================
TOPIC MODELING RESEARCH DASHBOARD
================================================================================

Loaded 500 documents from 6 categories

Preprocessing documents...
Preprocessing complete!

================================================================================
Training LDA with 6 topics...
LDA training complete!
Evaluating LDA...
LDA Coherence: 0.5234
LDA Perplexity: -7.8912

================================================================================
Training NMF with 6 topics...
NMF training complete!
Evaluating NMF...
NMF Coherence: 0.4876
NMF Reconstruction Error: 1.2345

================================================================================
LDA TOPICS:

Topic 0: space, nasa, launch, orbit, shuttle, mission, satellite, earth, flight, moon
Topic 1: game, team, player, season, hockey, win, play, score, league, baseball
Topic 2: graphic, image, file, format, software, program, version, window, display, computer

================================================================================
🚀 Dashboard ready! Visit http://127.0.0.1:8050
================================================================================
```

---

## 💡 Tips for Best Results

1. **Data Quality**: Clean data = better topics
2. **Right Number of Topics**: Try 5-20 for most datasets
3. **Interpretability**: Manually review topics
4. **Domain Knowledge**: Use to validate and refine
5. **Iterate**: Topic modeling is exploratory!

---

## 🤝 Contributing

Feel free to:
- Add new models
- Improve visualizations
- Optimize performance
- Add more metrics
- Enhance documentation

---

## 📄 License

This project is provided as-is for educational purposes.

---

**Happy Topic Modeling! 🎉**
