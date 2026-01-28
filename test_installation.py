"""
Simple test script to verify installation and run a quick topic modeling example
This uses a minimal dataset for fast testing
"""

import warnings
warnings.filterwarnings('ignore')

def test_installation():
    """Test if all required packages are installed"""
    print("Testing installation...")
    
    packages = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'scikit-learn'),
        ('gensim', 'Gensim'),
        ('nltk', 'NLTK'),
        ('pyLDAvis', 'pyLDAvis'),
        ('plotly', 'Plotly'),
        ('dash', 'Dash'),
    ]
    
    missing = []
    for module, name in packages:
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - MISSING")
            missing.append(name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages installed!")
    return True

def quick_test():
    """Run a quick topic modeling test"""
    print("\n" + "="*60)
    print("Running Quick Topic Modeling Test")
    print("="*60)
    
    # Simple sample documents
    documents = [
        "I love playing basketball and football",
        "Basketball is my favorite sport to watch",
        "Python programming is very useful",
        "Machine learning uses Python extensively",
        "Deep learning and neural networks are powerful",
        "The basketball game was exciting yesterday",
        "Python has many libraries for data science",
        "Sports and exercise are good for health",
        "Programming requires logical thinking",
        "The football match ended in a draw"
    ]
    
    print(f"\nUsing {len(documents)} sample documents")
    
    # Import required libraries
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation, NMF
    
    # Vectorize
    vectorizer = CountVectorizer(max_features=20, stop_words='english')
    doc_term_matrix = vectorizer.fit_transform(documents)
    
    print("\n--- LDA Topics ---")
    lda = LatentDirichletAllocation(n_components=2, random_state=42)
    lda.fit(doc_term_matrix)
    
    feature_names = vectorizer.get_feature_names_out()
    for idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[-5:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        print(f"Topic {idx}: {', '.join(top_words)}")
    
    print("\n--- NMF Topics ---")
    nmf = NMF(n_components=2, random_state=42)
    nmf.fit(doc_term_matrix)
    
    for idx, topic in enumerate(nmf.components_):
        top_indices = topic.argsort()[-5:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        print(f"Topic {idx}: {', '.join(top_words)}")
    
    print("\n✓ Quick test completed successfully!")
    print("\nNext step: Run 'python topic_modeling_dashboard.py' for full dashboard")

def download_nltk_data():
    """Download required NLTK data"""
    print("\nDownloading NLTK data...")
    import nltk
    
    datasets = ['stopwords', 'punkt', 'wordnet', 'omw-1.4']
    for dataset in datasets:
        try:
            nltk.download(dataset, quiet=True)
            print(f"✓ {dataset}")
        except Exception as e:
            print(f"✗ {dataset}: {e}")
    
    print("✓ NLTK data download complete!")

if __name__ == "__main__":
    print("="*60)
    print("TOPIC MODELING - INSTALLATION TEST")
    print("="*60)
    
    # Test installation
    if test_installation():
        # Download NLTK data
        try:
            download_nltk_data()
        except Exception as e:
            print(f"\nWarning: Could not download NLTK data: {e}")
        
        # Run quick test
        try:
            quick_test()
        except Exception as e:
            print(f"\nError during quick test: {e}")
            print("Please check your installation and try again.")
    else:
        print("\nPlease install missing packages before continuing.")
    
    print("\n" + "="*60)
