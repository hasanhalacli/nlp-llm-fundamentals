"""Utility functions for NLP fundamentals notebooks."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Tuple
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def load_sample_texts() -> List[str]:
    """Load sample texts for demonstrations."""
    return [
        "Natural language processing enables computers to understand human language.",
        "Machine learning models can learn patterns from large amounts of data.",
        "Deep learning uses neural networks with multiple layers.",
        "Transformers revolutionized NLP with the attention mechanism.",
        "Word embeddings capture semantic relationships between words.",
        "Named entity recognition identifies people, places, and organizations.",
        "Topic modeling discovers abstract topics in document collections.",
        "Tokenization splits text into smaller units called tokens.",
    ]


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Calculate pairwise cosine similarity matrix.

    Args:
        embeddings: Array of shape (n_samples, embedding_dim)

    Returns:
        Similarity matrix of shape (n_samples, n_samples)
    """
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms

    # Compute cosine similarity
    similarity = np.dot(normalized, normalized.T)

    return similarity


def visualize_embeddings(
    embeddings: np.ndarray,
    labels: List[str],
    method: str = "tsne",
    figsize: Tuple[int, int] = (12, 8),
    title: str = "Embedding Visualization",
) -> plt.Figure:
    """Visualize high-dimensional embeddings in 2D.

    Args:
        embeddings: Array of shape (n_samples, embedding_dim)
        labels: List of labels for each embedding
        method: Dimensionality reduction method ('tsne' or 'pca')
        figsize: Figure size
        title: Plot title

    Returns:
        Matplotlib figure
    """
    # Reduce dimensionality
    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)-1))
    else:
        reducer = PCA(n_components=2)

    coords = reducer.fit_transform(embeddings)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Scatter plot
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=range(len(labels)), cmap='viridis', s=100)

    # Add labels
    for i, label in enumerate(labels):
        ax.annotate(
            label[:30] + "..." if len(label) > 30 else label,
            (coords[i, 0], coords[i, 1]),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=9,
        )

    ax.set_title(title)
    ax.set_xlabel(f"{method.upper()} Component 1")
    ax.set_ylabel(f"{method.upper()} Component 2")

    plt.tight_layout()
    return fig


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    tokens: List[str],
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Attention Weights",
) -> plt.Figure:
    """Plot attention weights as a heatmap.

    Args:
        attention_weights: Attention matrix of shape (seq_len, seq_len)
        tokens: List of tokens
        figsize: Figure size
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        attention_weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='viridis',
        ax=ax,
        annot=True if len(tokens) <= 10 else False,
        fmt='.2f',
    )

    ax.set_title(title)
    ax.set_xlabel("Key Tokens")
    ax.set_ylabel("Query Tokens")

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    return fig


def plot_similarity_heatmap(
    similarity_matrix: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Cosine Similarity Matrix",
) -> plt.Figure:
    """Plot similarity matrix as a heatmap.

    Args:
        similarity_matrix: Similarity matrix
        labels: Labels for each item
        figsize: Figure size
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Truncate labels for display
    display_labels = [l[:20] + "..." if len(l) > 20 else l for l in labels]

    sns.heatmap(
        similarity_matrix,
        xticklabels=display_labels,
        yticklabels=display_labels,
        cmap='RdYlGn',
        center=0.5,
        ax=ax,
        annot=True if len(labels) <= 8 else False,
        fmt='.2f',
        vmin=0,
        vmax=1,
    )

    ax.set_title(title)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    return fig


def highlight_entities(text: str, entities: List[Tuple[str, str, int, int]]) -> str:
    """Create HTML highlighted text with entities.

    Args:
        text: Original text
        entities: List of (text, label, start, end) tuples

    Returns:
        HTML string with highlighted entities
    """
    colors = {
        'PERSON': '#ff9999',
        'ORG': '#99ff99',
        'GPE': '#9999ff',
        'LOC': '#ffff99',
        'DATE': '#ff99ff',
        'MONEY': '#99ffff',
        'PRODUCT': '#ffcc99',
    }

    # Sort entities by start position (reverse)
    sorted_entities = sorted(entities, key=lambda x: x[2], reverse=True)

    result = text
    for ent_text, label, start, end in sorted_entities:
        color = colors.get(label, '#cccccc')
        replacement = f'<mark style="background-color: {color}; padding: 2px 4px; border-radius: 3px;">{ent_text} <small>[{label}]</small></mark>'
        result = result[:start] + replacement + result[end:]

    return result


def create_vocabulary(texts: List[str], min_freq: int = 1) -> dict:
    """Create vocabulary from texts.

    Args:
        texts: List of texts
        min_freq: Minimum frequency threshold

    Returns:
        Dictionary mapping words to indices
    """
    from collections import Counter

    # Tokenize and count
    word_counts = Counter()
    for text in texts:
        words = text.lower().split()
        word_counts.update(words)

    # Filter by frequency
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab[word] = len(vocab)

    return vocab
