
"""
Neural Network Model Architectures
Contains LSTM, GRU, CNN, TCN, and Attention-based models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# LSTM/ATTENTION ARCHITECTURES
# ============================================================================

class BiLSTMAttention(nn.Module):
    """Winner architecture - 2 layer BiLSTM with attention"""
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=2, 
                           batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context).squeeze()


class DeepBiLSTMAttention(nn.Module):
    """Deeper version - 3 layers"""
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=3, 
                           batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context).squeeze()


class WideBiLSTMAttention(nn.Module):
    """Wider hidden dimension"""
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=192):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=2, 
                           batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context).squeeze()


class BiGRUAttention(nn.Module):
    """GRU variant with attention"""
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=2, 
                         batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        gru_out, _ = self.gru(emb)
        attn_weights = F.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(attn_weights * gru_out, dim=1)
        return self.fc(context).squeeze()


class MultiHeadAttentionLSTM(nn.Module):
    """Multi-head attention on LSTM outputs"""
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, num_heads=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=2, 
                           batch_first=True, bidirectional=True, dropout=0.3)

        self.multihead_attn = nn.MultiheadAttention(hidden_dim * 2, num_heads, dropout=0.2, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)

        attn_out, _ = self.multihead_attn(lstm_out, lstm_out, lstm_out)
        pooled = torch.mean(attn_out, dim=1)
        return self.fc(pooled).squeeze()


# ============================================================================
# CNN ARCHITECTURES
# ============================================================================

class WideCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, num_filters=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embedding_dim, num_filters, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_filters * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)
        c1 = F.relu(self.conv1(emb))
        c2 = F.relu(self.conv2(emb))
        p1 = self.pool(c1).squeeze(2)
        p2 = self.pool(c2).squeeze(2)
        return self.fc(torch.cat([p1, p2], dim=1)).squeeze()


class ResidualCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, num_filters=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.shortcut = nn.Conv1d(embedding_dim, num_filters, kernel_size=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_filters, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)
        identity = self.shortcut(emb)
        x = F.relu(self.conv1(emb))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        x = F.relu(x + identity)
        x = self.pool(x).squeeze(2)
        return self.fc(x).squeeze()


class WideTCN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, num_channels=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, num_channels, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=4, dilation=4)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_channels, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)
        x = F.relu(self.conv1(emb))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).squeeze(2)
        return self.fc(x).squeeze()


class CNN1D(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        x = F.relu(self.conv1(emb))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(2)
        return self.fc(x).squeeze()


class WideCNN1D(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, 256, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        x = F.relu(self.conv1(emb))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(2)
        return self.fc(x).squeeze()


# ============================================================================
# TCN ARCHITECTURE
# ============================================================================

class TemporalConvNet(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, num_channels=[64, 128, 64], kernel_size=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            in_channels = embedding_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            layers.append(nn.Conv1d(in_channels, out_channels, kernel_size, 
                                   padding=padding, dilation=dilation))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))

        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Linear(num_channels[-1], 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        tcn_out = self.tcn(emb)
        pooled = F.adaptive_max_pool1d(tcn_out, 1).squeeze(2)
        return self.fc(pooled).squeeze()