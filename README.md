# NLP & LLM Fundamentals

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-orange.svg)](https://jupyter.org/)
[![Hugging Face](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A comprehensive course on Natural Language Processing and Large Language Model foundations. From one-hot encoding to transformers, this repository provides hands-on Jupyter notebooks for understanding modern NLP.

## Overview

This course is designed for mid-level developers who want to understand the foundations of modern NLP and LLMs. Each notebook is self-contained with theory, code examples, and visualizations.

## Curriculum

### 1. Text Representation
- **01_one_hot_encoding.ipynb** - Understanding sparse representations, limitations, and why we need dense embeddings

### 2. Tokenization
- **02a_tokenization_fundamentals.ipynb** - Tokenization strategies, BPE, WordPiece, SentencePiece, HuggingFace tokenizers

### 3. Embeddings
- **03a_word_embeddings.ipynb** - Word2Vec, GloVe, word arithmetic (King - Man + Woman = Queen)
- **03b_sentence_embeddings.ipynb** - Sentence-BERT, semantic similarity
- **03c_multilingual_embeddings.ipynb** - Cross-lingual models (mBERT, XLM-R, LaBSE)

### 4. Vector Similarity
- **04_cosine_similarity.ipynb** - Similarity metrics, semantic search, FAISS for efficient retrieval

### 5. NLP Fundamentals
- **05a_text_preprocessing.ipynb** - Cleaning, normalization, stemming vs lemmatization, spaCy pipelines

### 6. Named Entity Recognition
- **06a_named_entity_recognition.ipynb** - NER with spaCy and transformers, multilingual NER

### 7. Keyword Extraction
- **07_keyword_extraction.ipynb** - TF-IDF, RAKE, KeyBERT for semantic keyword extraction

### 8. Topic Modeling
- **08_topic_modeling.ipynb** - LDA, BERTopic, topic visualization

### 9. Encoder-Decoder Architecture
- **09_encoder_decoder.ipynb** - Seq2seq models, bottleneck problem, T5

### 10. Transformers
- **10_transformers_attention.ipynb** - Attention mechanism, self-attention, multi-head attention, positional encoding
  - Based on ["Attention Is All You Need" (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
  - Visualizations inspired by [Jay Alammar's Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

### Exercises
- **exercises.ipynb** - Practice problems for all topics
- **solutions.ipynb** - Complete solutions with explanations

## Installation

```bash
# Clone the repository
git clone https://github.com/hasanhalacli/nlp-llm-fundamentals.git
cd nlp-llm-fundamentals

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
# Or with uv:
uv pip install -e .
```

## Dependencies

- Python 3.9+
- PyTorch
- Transformers (HuggingFace)
- sentence-transformers
- spaCy
- Gensim
- NLTK
- KeyBERT
- BERTopic
- FAISS
- scikit-learn
- Matplotlib, Seaborn, Plotly

## Quick Start

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load a sentence embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode sentences
sentences = [
    "Machine learning is fascinating.",
    "I love artificial intelligence.",
    "The weather is nice today."
]
embeddings = model.encode(sentences)

# Calculate cosine similarity
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(f"ML vs AI: {cosine_sim(embeddings[0], embeddings[1]):.4f}")  # High
print(f"ML vs Weather: {cosine_sim(embeddings[0], embeddings[2]):.4f}")  # Low
```

## Structure

```
nlp-llm-fundamentals/
├── notebooks/
│   ├── 01_text_representation/
│   ├── 02_tokenization/
│   ├── 03_embeddings/
│   ├── 04_vector_similarity/
│   ├── 05_nlp_fundamentals/
│   ├── 06_ner/
│   ├── 07_keyword_extraction/
│   ├── 08_topic_modeling/
│   ├── 09_encoding_decoding/
│   ├── 10_transformers/
│   └── exercises/
├── src/nlp_fundamentals/
│   └── utils.py
├── data/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Key Concepts

| Concept | Description |
|---------|-------------|
| One-Hot Encoding | Sparse binary vectors, no semantic meaning |
| Word Embeddings | Dense vectors capturing word relationships |
| Sentence Embeddings | Fixed-size representations for sentences |
| Tokenization | Breaking text into subword units |
| Attention | Mechanism allowing tokens to "attend" to each other |
| Transformers | Architecture using self-attention, no recurrence |

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al., 2017
- [BERT Paper](https://arxiv.org/abs/1810.04805) - Devlin et al., 2018
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Jay Alammar
- [Sentence-BERT](https://arxiv.org/abs/1908.10084) - Reimers & Gurevych, 2019

## Author

**Hasan Halacli** — AI Solution Architect & Technical Lead

[Portfolio](https://www.halacli.com/) · [Blog](https://www.halacli.com/blog.html) · [LinkedIn](https://www.linkedin.com/in/hasan-h-326b5a171/) · [GitHub](https://github.com/hasanhalacli)

## License

MIT License - see [LICENSE](LICENSE) for details.
