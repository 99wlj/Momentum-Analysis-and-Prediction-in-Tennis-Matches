import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. RNN 模型
class RNNPredictor(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=64, output_dim=1):
        super(RNNPredictor, self).__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))

# 2. LSTM + Dropout + Dense
class LSTMPredictor(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=64, output_dim=1, dropout=0.5):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return torch.sigmoid(self.fc(out))

# 3. GRU + Attention
class GRUAttentionPredictor(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=64, output_dim=1):
        super(GRUAttentionPredictor, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.attention = nn.Linear(hidden_dim, 1)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, _ = self.gru(x)
        attn_weights = F.softmax(self.attention(out), dim=1)
        context = torch.sum(attn_weights * out, dim=1)
        return torch.sigmoid(self.fc(context))

# 4. Transformer 模型
class TransformerPredictor(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=64, output_dim=1, nhead=4):
        super(TransformerPredictor, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        out = self.transformer(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))
