"""
Feature Engineering Module
Contains all feature extraction and engineering functions
"""

import pandas as pd
import numpy as np
import math
from collections import Counter, defaultdict
from scipy import stats
from config import TOKEN_QUALITY_MAP, HIGH_QUALITY_TOKENS, LOW_QUALITY_TOKENS, TOP_FREQUENT_TOKENS


def compute_bm25_features(all_sequences):
    """BM25-inspired features"""
    doc_freq = defaultdict(int)
    N = len(all_sequences)

    for seq in all_sequences:
        unique_tokens = set(seq)
        for token in unique_tokens:
            doc_freq[token] += 1

    idf = {}
    for token, df in doc_freq.items():
        idf[token] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    bm25_features = []
    k1 = 1.5
    b = 0.75
    avg_len = np.mean([len(seq) for seq in all_sequences])

    for seq in all_sequences:
        token_freq = Counter(seq)
        seq_len = len(seq)

        bm25_scores = []
        for token, freq in token_freq.items():
            tf = freq
            idf_val = idf.get(token, 0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (seq_len / avg_len))
            bm25_score = idf_val * (numerator / denominator)
            bm25_scores.append(bm25_score)

        feat = {}
        feat['bm25_sum'] = np.sum(bm25_scores)
        feat['bm25_mean'] = np.mean(bm25_scores)
        feat['bm25_max'] = np.max(bm25_scores) if bm25_scores else 0
        feat['bm25_std'] = np.std(bm25_scores) if len(bm25_scores) > 1 else 0

        weighted_quality = []
        for token in seq:
            quality = TOKEN_QUALITY_MAP.get(token, 0.5)
            importance = idf.get(token, 0)
            weighted_quality.append(quality * importance)

        feat['weighted_quality_sum'] = np.sum(weighted_quality)
        feat['weighted_quality_mean'] = np.mean(weighted_quality)

        bm25_features.append(feat)

    return pd.DataFrame(bm25_features)


def advanced_feature_engineering(df):
    """COMPLETE feature engineering with co-occurrence and clustering"""
    features = []

    for idx, row in df.iterrows():
        if idx % 10000 == 0:
            print(f"  Progress: {idx}/{len(df)}")

        input_ids = row['input_ids']
        attention_mask = row['attention_mask']
        real_tokens = [t for t, m in zip(input_ids, attention_mask) if m == 1]

        if len(real_tokens) == 0:
            real_tokens = input_ids

        feat = {}
        tokens_arr = np.array(real_tokens)

        feat['seq_length'] = len(input_ids)
        feat['real_length'] = len(real_tokens)

        if len(real_tokens) > 0:
            # Core statistics
            feat['unique_tokens'] = len(np.unique(tokens_arr))
            feat['diversity'] = feat['unique_tokens'] / len(real_tokens)
            feat['mean'] = np.mean(tokens_arr)
            feat['std'] = np.std(tokens_arr)
            feat['median'] = np.median(tokens_arr)
            feat['min'] = np.min(tokens_arr)
            feat['max'] = np.max(tokens_arr)
            feat['range'] = feat['max'] - feat['min']

            percentiles = np.percentile(tokens_arr, [10, 25, 75, 90])
            feat['p10'], feat['p25'], feat['p75'], feat['p90'] = percentiles
            feat['iqr'] = feat['p75'] - feat['p25']

            if len(real_tokens) > 1:
                feat['skew'] = stats.skew(tokens_arr)
                feat['kurtosis'] = stats.kurtosis(tokens_arr)
            else:
                feat['skew'] = 0
                feat['kurtosis'] = 0

            # Entropy
            unique, counts = np.unique(tokens_arr, return_counts=True)
            probs = counts / len(real_tokens)
            feat['entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
            feat['normalized_entropy'] = feat['entropy'] / np.log2(feat['unique_tokens'] + 1e-10)

            # Repetition
            consecutive_same = np.sum(tokens_arr[1:] == tokens_arr[:-1])
            feat['repetition_ratio'] = consecutive_same / len(real_tokens)

            # Max consecutive repetitions
            max_rep = 1
            current_rep = 1
            for i in range(1, len(real_tokens)):
                if real_tokens[i] == real_tokens[i-1]:
                    current_rep += 1
                    max_rep = max(max_rep, current_rep)
                else:
                    current_rep = 1
            feat['max_consecutive'] = max_rep

            # Transitions
            if len(real_tokens) > 1:
                diffs = np.diff(tokens_arr)
                feat['mean_transition'] = np.mean(diffs)
                feat['std_transition'] = np.std(diffs)
                feat['mean_abs_transition'] = np.mean(np.abs(diffs))
                feat['change_rate'] = np.sum(diffs != 0) / (len(real_tokens) - 1)
            else:
                feat['mean_transition'] = 0
                feat['std_transition'] = 0
                feat['mean_abs_transition'] = 0
                feat['change_rate'] = 0

            # N-gram features
            if len(real_tokens) > 1:
                bigrams = list(zip(real_tokens[:-1], real_tokens[1:]))
                feat['unique_bigrams'] = len(set(bigrams))
                feat['bigram_diversity'] = feat['unique_bigrams'] / max(1, len(real_tokens)-1)
            else:
                feat['unique_bigrams'] = 0
                feat['bigram_diversity'] = 0

            if len(real_tokens) > 2:
                trigrams = list(zip(real_tokens[:-2], real_tokens[1:-1], real_tokens[2:]))
                feat['unique_trigrams'] = len(set(trigrams))
                feat['trigram_diversity'] = feat['unique_trigrams'] / max(1, len(real_tokens)-2)
            else:
                feat['unique_trigrams'] = 0
                feat['trigram_diversity'] = 0

            # Position features
            feat['first'] = real_tokens[0]
            feat['last'] = real_tokens[-1]
            feat['second'] = real_tokens[1] if len(real_tokens) > 1 else 0

            # Statistical measures
            if feat['std'] > 0:
                outliers = np.sum(np.abs(tokens_arr - feat['mean']) > 2 * feat['std'])
                feat['outlier_ratio'] = outliers / len(real_tokens)
            else:
                feat['outlier_ratio'] = 0

            feat['cv'] = feat['std'] / max(feat['mean'], 1e-10)
            feat['most_common_freq'] = counts.max() / len(real_tokens)
            feat['top5_freq'] = np.sort(counts)[-min(5, len(counts)):].sum() / len(real_tokens)

            # Gini coefficient
            sorted_t = sorted(real_tokens)
            n = len(sorted_t)
            idx_arr = np.arange(1, n+1)
            feat['gini'] = (2 * np.sum(idx_arr * sorted_t)) / (n * np.sum(sorted_t)) - (n+1)/n

            # Quartile stats
            q1_end = len(real_tokens) // 4
            q4_start = 3 * len(real_tokens) // 4
            feat['first_quartile_mean'] = np.mean(tokens_arr[:q1_end]) if q1_end > 0 else 0
            feat['last_quartile_mean'] = np.mean(tokens_arr[q4_start:]) if q4_start < len(real_tokens) else 0

            # Token quality features
            quality_scores = [TOKEN_QUALITY_MAP.get(t, 0.5) for t in real_tokens]
            feat['avg_token_quality'] = np.mean(quality_scores)
            feat['std_token_quality'] = np.std(quality_scores)
            feat['min_token_quality'] = np.min(quality_scores)
            feat['max_token_quality'] = np.max(quality_scores)

            if len(quality_scores) > 1:
                quality_diffs = np.diff(quality_scores)
                feat['quality_gradient_mean'] = np.mean(quality_diffs)
                feat['quality_gradient_std'] = np.std(quality_diffs)
                feat['quality_trend'] = quality_scores[-1] - quality_scores[0]
            else:
                feat['quality_gradient_mean'] = 0
                feat['quality_gradient_std'] = 0
                feat['quality_trend'] = 0

            # Positional quality
            n = len(quality_scores)
            feat['start_quality'] = np.mean(quality_scores[:n//3]) if n >= 3 else feat['avg_token_quality']
            feat['middle_quality'] = np.mean(quality_scores[n//3:2*n//3]) if n >= 3 else feat['avg_token_quality']
            feat['end_quality'] = np.mean(quality_scores[2*n//3:]) if n >= 3 else feat['avg_token_quality']

            high_count = sum(1 for t in real_tokens if t in HIGH_QUALITY_TOKENS)
            low_count = sum(1 for t in real_tokens if t in LOW_QUALITY_TOKENS)
            feat['high_quality_count'] = high_count
            feat['low_quality_count'] = low_count
            feat['quality_ratio'] = high_count / max(1, low_count + 1)
            feat['quality_balance'] = high_count - low_count

            # Frequent tokens
            freq_count = sum(1 for t in real_tokens if t in TOP_FREQUENT_TOKENS)
            feat['freq_tokens_pct'] = freq_count / len(real_tokens)

            # Co-occurrence features
            token_pairs = list(zip(real_tokens[:-1], real_tokens[1:]))
            unique_pairs = len(set(token_pairs))
            feat['pair_diversity'] = unique_pairs / max(1, len(token_pairs))

            # Co-occurrence within window of 5
            co_freq = {}
            for i, t1 in enumerate(real_tokens):
                for j, t2 in enumerate(real_tokens):
                    if i != j and abs(i-j) <= 5:
                        pair = tuple(sorted([t1, t2]))
                        co_freq[pair] = co_freq.get(pair, 0) + 1

            if co_freq:
                feat['avg_cooccurrence'] = np.mean(list(co_freq.values()))
                feat['max_cooccurrence'] = max(co_freq.values())
                feat['num_cooccurrence_pairs'] = len(co_freq)
            else:
                feat['avg_cooccurrence'] = 0
                feat['max_cooccurrence'] = 0
                feat['num_cooccurrence_pairs'] = 0

            # Clustering coefficient
            if len(real_tokens) > 2:
                clustering = []
                for i, t in enumerate(real_tokens):
                    neighbors = [real_tokens[j] for j in range(len(real_tokens)) 
                               if abs(i-j) <= 2 and i != j]
                    if len(neighbors) > 1:
                        neighbor_pairs = sum(1 for a, b in zip(neighbors[:-1], neighbors[1:]) 
                                           if a != b)
                        clustering.append(neighbor_pairs / (len(neighbors)-1))

                feat['avg_clustering'] = np.mean(clustering) if clustering else 0
            else:
                feat['avg_clustering'] = 0

            # Local context windows
            for window_size in [2, 3, 5]:
                if len(real_tokens) >= window_size:
                    window_qualities = []
                    for j in range(len(real_tokens) - window_size + 1):
                        window_tokens = real_tokens[j:j+window_size]
                        quality = np.mean([TOKEN_QUALITY_MAP.get(t, 0.5) for t in window_tokens])
                        window_qualities.append(quality)

                    feat[f'context_{window_size}_quality'] = np.mean(window_qualities)
                    feat[f'context_{window_size}_diversity'] = np.std(window_qualities)
                else:
                    feat[f'context_{window_size}_quality'] = 0
                    feat[f'context_{window_size}_diversity'] = 0

            # Positional encoding
            pos_weights = np.array([1.0 / (i + 1) for i in range(len(real_tokens))])
            pos_weights = pos_weights / pos_weights.sum()
            feat['pos_quality_weighted'] = np.sum(np.array(quality_scores) * pos_weights)

        else:
            # Fill zeros for empty sequences
            for key in ['unique_tokens', 'diversity', 'mean', 'std', 'median', 'min', 'max',
                       'range', 'p10', 'p25', 'p75', 'p90', 'iqr', 'skew', 'kurtosis',
                       'entropy', 'normalized_entropy', 'repetition_ratio', 'max_consecutive',
                       'mean_transition', 'std_transition', 'mean_abs_transition',
                       'change_rate', 'unique_bigrams', 'bigram_diversity', 'unique_trigrams',
                       'trigram_diversity', 'first', 'last', 'second', 'outlier_ratio',
                       'cv', 'most_common_freq', 'top5_freq', 'gini', 'first_quartile_mean',
                       'last_quartile_mean', 'avg_token_quality', 'std_token_quality',
                       'min_token_quality', 'max_token_quality', 'quality_gradient_mean',
                       'quality_gradient_std', 'quality_trend', 'start_quality', 'middle_quality',
                       'end_quality', 'high_quality_count', 'low_quality_count', 'quality_ratio',
                       'quality_balance', 'freq_tokens_pct', 'pair_diversity', 'avg_cooccurrence',
                       'max_cooccurrence', 'num_cooccurrence_pairs', 'avg_clustering',
                       'pos_quality_weighted']:
                feat[key] = 0

            for window_size in [2, 3, 5]:
                feat[f'context_{window_size}_quality'] = 0
                feat[f'context_{window_size}_diversity'] = 0

        features.append(feat)

    return pd.DataFrame(features)


def structural_features(df):
    """Focus on STRUCTURE patterns"""
    features = []

    for idx, row in df.iterrows():
        if idx % 10000 == 0:
            print(f"  {idx}/{len(df)}")

        tokens = [t for t, m in zip(row['input_ids'], row['attention_mask']) if m == 1]
        if len(tokens) == 0:
            tokens = row['input_ids']

        feat = {}
        tokens_arr = np.array(tokens)

        # Structural complexity
        feat['length'] = len(tokens)
        feat['unique_ratio'] = len(np.unique(tokens_arr)) / len(tokens)

        # Transition graph complexity
        if len(tokens) > 1:
            transitions = list(zip(tokens[:-1], tokens[1:]))
            feat['unique_transitions'] = len(set(transitions))
            feat['transition_ratio'] = feat['unique_transitions'] / (len(tokens) - 1)
        else:
            feat['unique_transitions'] = 0
            feat['transition_ratio'] = 0

        # Pattern repetition
        token_counts = Counter(tokens)
        counts = np.array(list(token_counts.values()))
        feat['max_freq'] = counts.max() / len(tokens)
        feat['count_entropy'] = stats.entropy(counts)

        # Positional patterns
        n = len(tokens)
        if n >= 9:
            start = tokens[:n//3]
            middle = tokens[n//3:2*n//3]
            end = tokens[2*n//3:]
            feat['start_unique'] = len(set(start)) / len(start)
            feat['middle_unique'] = len(set(middle)) / len(middle)
            feat['end_unique'] = len(set(end)) / len(end)
            feat['position_variance'] = np.var([feat['start_unique'], feat['middle_unique'], feat['end_unique']])
        else:
            feat['start_unique'] = feat['unique_ratio']
            feat['middle_unique'] = feat['unique_ratio']
            feat['end_unique'] = feat['unique_ratio']
            feat['position_variance'] = 0

        # Sequential properties
        if len(tokens) > 1:
            diffs = np.diff(tokens_arr)
            feat['mean_diff'] = np.mean(diffs)
            feat['std_diff'] = np.std(diffs)
            feat['abs_diff_mean'] = np.mean(np.abs(diffs))

            # Monotonicity
            increasing = np.sum(diffs > 0) / len(diffs)
            decreasing = np.sum(diffs < 0) / len(diffs)
            feat['monotonicity'] = max(increasing, decreasing)
        else:
            feat['mean_diff'] = 0
            feat['std_diff'] = 0
            feat['abs_diff_mean'] = 0
            feat['monotonicity'] = 0

        # Basic stats
        feat['mean'] = np.mean(tokens_arr)
        feat['std'] = np.std(tokens_arr)
        feat['median'] = np.median(tokens_arr)
        percentiles = np.percentile(tokens_arr, [25, 75])
        feat['iqr'] = percentiles[1] - percentiles[0]

        # Global entropy
        probs = counts / len(tokens)
        feat['token_entropy'] = -np.sum(probs * np.log2(probs + 1e-10))

        # N-gram patterns
        if len(tokens) >= 3:
            trigrams = [tuple(tokens[i:i+3]) for i in range(len(tokens)-2)]
            feat['trigram_unique_ratio'] = len(set(trigrams)) / len(trigrams)
        else:
            feat['trigram_unique_ratio'] = 0

        features.append(feat)

    return pd.DataFrame(features)