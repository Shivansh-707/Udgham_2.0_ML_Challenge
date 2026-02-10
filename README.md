🏆 1st Place Solution – Udhgam 2.0 ML Challenge (Woxsen University, Hyderabad)
This repository contains the 1st place solution to the Udhgam 2.0 ML Challenge by Woxsen University, Hyderabad.

Task: Predict a continuous prompt quality score from obfuscated token sequences

Metric: Mean Absolute Error (MAE)

Final Public Leaderboard MAE : 0.14631 (1st place)
Final Private Leaderboard MAE: 0.14374 (1st place)

## 🔄 Reproducing the Winning Solution

To reproduce the exact leaderboard result (MAE: 0.14374):

1. **Extract the pre-computed predictions**:
   ```bash
   tar -xzf oof_predictions.tar.gz
Run the final ensemble:

Apply LightGBM meta-learner with seed 42 and Optuna hyperparameter optimization ( 100 trials will do ) on:

top_55_train.csv (OOF predictions from 55 base models)

top_55_test.csv (test predictions from 55 base models)

The meta-learner stacks all 55 model predictions and produces the final submission.

🧠 Problem Overview
Modern LLMs are extremely sensitive to prompt quality. In this competition, the goal was to score how "good" a prompt is without ever seeing the raw text.

You are given, for each example:

input_ids: a sequence of scrambled token IDs (integers)

attention_mask: which positions are real vs padding

label (only for train): a float in **** representing prompt quality
​

Key constraints:

Token IDs are obfuscated via a fixed secret permutation.

The tokenizer and permutation key are not provided.

IDs are consistent within the dataset but not decodable back to natural language.

This means:

You can use: sequence models, CNNs over tokens, Transformers-from-scratch, pooling + MLPs, heavy feature engineering (length, entropy, repetition, pseudo-punctuation patterns inferred from tokens, etc.).

You cannot rely on pretrained LM vocabularies or embeddings (e.g., using a standard tokenizer + embedding matrix tied to known token IDs), because the IDs are deliberately made meaningless outside the dataset.

The task is a supervised regression:

Input: (input_ids, attention_mask)

Output: label_pred ∈ [0, 1]

🏗️ High-Level Approach
The final solution is a stacked ensemble built on top of a large zoo of models and feature sets.

1. Token-Level Feature Engineering
Even though the raw text is hidden, the token sequences still carry a lot of signal. The solution extracts rich numeric features from the input_ids and attention_mask, including:

Length & coverage: sequence length, real vs padded length

Distribution stats: mean, std, median, percentiles, range, IQR

Frequency & diversity:

number of unique tokens, diversity ratio

top frequency ratios, entropy of token counts

Order & transitions:

differences between consecutive tokens

transition diversity (unique bigrams/trigrams)

change rate and monotonicity-like patterns

Repetition patterns:

consecutive repeat ratios, max run length

Co-occurrence & local structure:

token co-occurrence within sliding windows

approximate clustering-like scores over local neighborhoods

Heuristic token quality buckets:

predefined sets of "high-quality" / "low-quality" / frequent tokens

position-aware quality scores (beginning / middle / end)

These features are combined into a large tabular feature matrix, later used by gradient boosting models and meta-learners.

2. Sequence Models over Tokens
In addition to hand-crafted features, the solution trains many sequence models directly on input_ids:

BiLSTM + Attention variants (depth- and width-scaled)

GRU + Attention variants

CNN and TCN-style architectures over token sequences

All of these treat input_ids as abstract indices, not as interpretable text tokens. Embeddings are learned from scratch on the competition data only.

In total, around 55 different architectures / configurations were explored across LSTM/GRU/CNN/TCN families and feature-based models.

Each model outputs:

OOF predictions on the training set

Test predictions on the test set

These OOF predictions become features for the ensemble layer.

3. Gradient Boosting Models
On top of the engineered features (BM25-style stats, structural features, etc.), the solution trains:

LightGBM regressors

XGBoost regressors

These models capture non-linear interactions in the tabular feature space and provide strong, diverse predictions to feed into the final ensemble.

4. Two-Stage Ensemble Strategy
The final leaderboard score is achieved via a stacked ensemble and careful blending:

Base layer

All neural sequence models (LSTM/GRU/CNN/TCN)

Gradient boosting models (LightGBM, XGBoost)

Each trained with K-Fold CV and multiple random seeds

Produce a rich set of OOF predictions (one column per model)

Meta / Ensemble layer

Ridge Regression Ensemble:

Stack all base-model OOF predictions into a meta-feature matrix

Train several Ridge models with different alpha values

Average their outputs to obtain a robust final prediction

(Explored) LightGBM meta-learner and hill climbing strategies on top of the base model OOFs for further tuning and selection.

The final submitted solution is an ensemble carefully selected from these experiments, with stacking playing a central role towards adding diversity.