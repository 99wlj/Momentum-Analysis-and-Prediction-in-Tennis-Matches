import pandas as pd
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from models import RNNPredictor, LSTMPredictor, GRUAttentionPredictor, TransformerPredictor

# 导入你新写的可视化函数
from visualization import (
    plot_model_performance, 
    plot_momentum_comparison, 
    plot_advanced_visualizations
)

class TennisMomentumDataProcessor:
    def __init__(self, seq_length=10):
        self.seq_length = seq_length
        self.feature_cols = [
            'p1_sets','p2_sets','p1_games','p2_games','p1_score','p2_score',
            'server','serve_no','p1_win_rate','p2_win_rate','point_diff','game_diff',
            'p1_distance_run','p2_distance_run','rally_count','speed_mph'
        ]

    def preprocess(self, file_path):
        df = pd.read_csv(file_path)
        df['p1_score'] = df['p1_score'].replace('AD', 50).astype(int)
        df['p2_score'] = df['p2_score'].replace('AD', 50).astype(int)
        df['speed_mph'] = df['speed_mph'].fillna(df['speed_mph'].mean())
        # 修正逻辑：避免除以0，计算胜率
        df['p1_win_rate'] = df['p1_points_won'] / (df['point_no'] + 1e-6)
        df['p2_win_rate'] = df['p2_points_won'] / (df['point_no'] + 1e-6)
        df['point_diff'] = df['p1_points_won'] - df['p2_points_won']
        df['game_diff'] = df['p1_games'] - df['p2_games']
        df['target'] = (df['point_victor'].shift(-1) == 1).astype(float)
        return df.dropna(subset=['target'])

    def create_sequences(self, df):
        X, y, meta = [], [], []
        for match_id, group in df.groupby('match_id'):
            if len(group) < self.seq_length:
                continue
            features = StandardScaler().fit_transform(group[self.feature_cols].values)
            targets = group['target'].values
            raw_meta = group.iloc[self.seq_length:].copy()
            for i in range(len(features)-self.seq_length):
                X.append(features[i:i+self.seq_length])
                y.append(targets[i+self.seq_length])
            meta.append(raw_meta)
        return (
            torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1),
            pd.concat(meta)
        )

def run_experiment(data_path):
    processor = TennisMomentumDataProcessor(seq_length=10)
    full_df = processor.preprocess(data_path)
    
    match_ids = full_df['match_id'].unique()
    split_idx = int(len(match_ids)*0.8)
    train_df = full_df[full_df['match_id'].isin(match_ids[:split_idx])]
    test_df = full_df[full_df['match_id'].isin(match_ids[split_idx:])]

    X_train, y_train, _ = processor.create_sequences(train_df)
    X_test, y_test, meta_test = processor.create_sequences(test_df)

    input_dim = X_train.shape[-1]
    models = {
        "RNN": RNNPredictor(input_dim=input_dim),
        "LSTM+Dropout": LSTMPredictor(input_dim=input_dim),
        "GRU+Attention": GRUAttentionPredictor(input_dim=input_dim),
        "Transformer": TransformerPredictor(input_dim=input_dim)
    }

    results_metrics = {}
    test_predictions = {}

    for name, model in models.items():
        print(f"Training {name} ...")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCELoss()
        model.train()
        for epoch in range(30):
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = criterion(outputs, y_train)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            probs = model(X_test).numpy().flatten()
            preds = (probs > 0.5).astype(int)
            res_df = meta_test.copy()
            res_df['pred_win_prob_p1'] = probs
            res_df['actual_winner'] = y_test.numpy().flatten()
            test_predictions[name] = res_df
            
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds)
            results_metrics[name] = (acc, f1)
            print(f"[{name}] ACC={acc:.4f}, F1={f1:.4f}")

    # 返回可视化所需的所有对象
    return results_metrics, test_predictions, models, X_test, processor

if __name__ == "__main__":
    data_file = "data\\2024_Wimbledon_featured_matches.csv"
    
    if os.path.exists(data_file):
        # 核心：接收函数返回的变量
        results_metrics, test_predictions, models, X_test, processor = run_experiment(data_file)
        
        print("Starting advanced visualization...")
        
        # 1. 绘制性能图 (生成 accuracy_comparison.png)
        plot_model_performance(results_metrics)

        # 2. 绘制动量对比曲线 (生成 momentum_curve_sample.png)
        sample_id = list(test_predictions.values())[0]['match_id'].iloc[0]
        plot_momentum_comparison(test_predictions, sample_id)

        # 3. 运行高级分析 (生成热力图、相空间图、特征重要性图等)
        # 以 Transformer 为例进行深度解释
        transformer_model = models["Transformer"]
        plot_advanced_visualizations(
            test_predictions["Transformer"], 
            transformer_model, 
            X_test, 
            processor.feature_cols
        )
        
        print("All experiments and visualizations completed.")
    else:
        print(f"Data file not found: {data_file}")