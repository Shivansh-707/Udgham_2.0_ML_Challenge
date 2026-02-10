"""
Transformer-based Models
Contains Sentence Transformer, DeBERTa, ELECTRA, RoBERTa implementations
"""

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMER_AVAILABLE = False


# ============================================================================
# SENTENCE TRANSFORMER
# ============================================================================

def get_sentence_transformer_embeddings(texts, model_name='all-MiniLM-L6-v2', batch_size=64, device='cuda'):
    """Generate Sentence Transformer embeddings"""
    if not SENTENCE_TRANSFORMER_AVAILABLE:
        raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")

    model = SentenceTransformer(model_name).to(device)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, device=device)
    del model
    torch.cuda.empty_cache()
    return embeddings


# ============================================================================
# DEBERTA
# ============================================================================

def get_deberta_embeddings(texts, model_name='microsoft/deberta-v3-large', batch_size=16, device='cuda'):
    """Generate DeBERTa embeddings"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="  DeBERTa"):
        batch = texts[i:i+batch_size]

        inputs = tokenizer(batch, padding=True, truncation=True, 
                          return_tensors="pt", max_length=256).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token
            batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        embeddings.append(batch_emb)

    del model, tokenizer
    torch.cuda.empty_cache()

    return np.vstack(embeddings)


# ============================================================================
# ELECTRA
# ============================================================================

def get_electra_embeddings(texts, model_name='google/electra-large-discriminator', batch_size=16, device='cuda'):
    """Generate ELECTRA embeddings"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="  ELECTRA"):
        batch = texts[i:i+batch_size]

        inputs = tokenizer(batch, padding=True, truncation=True, 
                          return_tensors="pt", max_length=256).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        embeddings.append(batch_emb)

    del model, tokenizer
    torch.cuda.empty_cache()

    return np.vstack(embeddings)


# ============================================================================
# ROBERTA
# ============================================================================

def get_roberta_embeddings(texts, model_name='roberta-large', batch_size=16, device='cuda'):
    """Generate RoBERTa embeddings"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="  RoBERTa"):
        batch = texts[i:i+batch_size]

        inputs = tokenizer(batch, padding=True, truncation=True, 
                          return_tensors="pt", max_length=256).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        embeddings.append(batch_emb)

    del model, tokenizer
    torch.cuda.empty_cache()

    return np.vstack(embeddings)


# ============================================================================
# UNIFIED INTERFACE
# ============================================================================

def get_transformer_embeddings(texts, model_type='sentence-transformer', **kwargs):
    """
    Unified interface for getting transformer embeddings

    Args:
        texts: list of text strings
        model_type: one of ['sentence-transformer', 'deberta', 'electra', 'roberta']
        **kwargs: additional arguments for specific models

    Returns:
        embeddings: numpy array of embeddings
    """
    device = kwargs.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')

    if model_type == 'sentence-transformer':
        return get_sentence_transformer_embeddings(texts, device=device, **kwargs)
    elif model_type == 'deberta':
        return get_deberta_embeddings(texts, device=device, **kwargs)
    elif model_type == 'electra':
        return get_electra_embeddings(texts, device=device, **kwargs)
    elif model_type == 'roberta':
        return get_roberta_embeddings(texts, device=device, **kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")