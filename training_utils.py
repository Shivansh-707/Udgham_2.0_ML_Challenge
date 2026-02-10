"""
Training Utilities
Contains dataset class, training loops, and cross-validation functions
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from config import device, set_seed


# ============================================================================
# DATASET
# ============================================================================

class TokenDataset(Dataset):
    def __init__(self, sequences, labels=None, max_len=256):
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_len]
        if len(seq) < self.max_len:
            seq = seq + [0] * (self.max_len - len(seq))
        seq_tensor = torch.LongTensor(seq)
        if self.labels is not None:
            return seq_tensor, torch.FloatTensor([self.labels[idx]])
        return seq_tensor


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_model_fold(model_class, train_seqs, train_labels, val_seqs, val_labels,
                     test_seqs, vocab_size, epochs=15, batch_size=64, seed=42, **kwargs):
    """Train model on a single fold"""
    set_seed(seed)

    train_dataset = TokenDataset(train_seqs, train_labels, max_len=256)
    val_dataset = TokenDataset(val_seqs, val_labels, max_len=256)
    test_dataset = TokenDataset(test_seqs, max_len=256)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, 
                           num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size*2, 
                            num_workers=0, pin_memory=True)

    model = model_class(vocab_size, **kwargs).to(device)
    optimizer = AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5)
    criterion = nn.L1Loss()

    best_loss = float('inf')
    patience = 0

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y.squeeze())
                val_losses.append(loss.item())

        val_loss = np.mean(val_losses)
        scheduler.step()

        if val_loss < best_loss:
            best_loss = val_loss
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                break

    model.eval()
    val_preds = []
    with torch.no_grad():
        for batch_x, _ in val_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            val_preds.extend(outputs.cpu().numpy())

    test_preds = []
    with torch.no_grad():
        for batch_x in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            test_preds.extend(outputs.cpu().numpy())

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    return np.array(val_preds), np.array(test_preds)


def train_model_cv(model_class, model_name, train_seqs, y_train, test_seqs, vocab_size,
                   n_splits=4, n_seeds=3, **kwargs):
    """Train model with cross-validation and multiple seeds"""
    print(f"\n{'='*70}")
    print(f"Training: {model_name}")
    print(f"{'='*70}")

    all_oof = []
    all_test = []
    seeds = [42, 123, 456][:n_seeds]

    for seed_idx, seed in enumerate(seeds):
        print(f"Seed {seed_idx+1}/{n_seeds} (seed={seed})")
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(train_seqs))
        test_pred = np.zeros(len(test_seqs))

        for fold, (train_idx, val_idx) in enumerate(kf.split(train_seqs)):
            train_s = [train_seqs[i] for i in train_idx]
            val_s = [train_seqs[i] for i in val_idx]
            train_y = y_train.iloc[train_idx].values
            val_y = y_train.iloc[val_idx].values

            val_p, test_p = train_model_fold(model_class, train_s, train_y, val_s, val_y,
                                            test_seqs, vocab_size, seed=seed, **kwargs)
            oof[val_idx] = val_p
            test_pred += test_p / n_splits
            print(f"  Fold {fold+1}/{n_splits} - MAE: {mean_absolute_error(val_y, val_p):.5f}")

        all_oof.append(oof)
        all_test.append(test_pred)
        print(f"  Seed {seed} OOF MAE: {mean_absolute_error(y_train, oof):.5f}")

    final_oof = np.mean(all_oof, axis=0)
    final_test = np.mean(all_test, axis=0)
    final_mae = mean_absolute_error(y_train, final_oof)
    print(f"FINAL OOF MAE: {final_mae:.5f}")

    return final_oof, final_test