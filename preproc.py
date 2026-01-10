import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


class TennisGameDataProcessor:
    """
    构造 Game-level 预测数据
    """
    def __init__(self, seq_length=20):
        self.seq_length = seq_length

        # Game 级别最有效的特征组合
        self.feature_cols = [
            'server',
            'serve_no',
            'p1_score',
            'p2_score',
            'p1_games',
            'p2_games',
            'game_diff',
            'point_diff',
            'p1_win_rate_5',
            'p2_win_rate_5',
            'is_break_point',
            'rally_count',
            'speed_mph'
        ]

    def preprocess(self, file_path):
        df = pd.read_csv(file_path)

        # 基础清洗
        df['p1_score'] = df['p1_score'].replace('AD', 50).astype(int)
        df['p2_score'] = df['p2_score'].replace('AD', 50).astype(int)
        df['speed_mph'] = df['speed_mph'].fillna(df['speed_mph'].mean())

        # 滑动胜率（强特征）
        df['p1_win_rate_5'] = (
            (df['point_victor'] == 1)
            .rolling(5, min_periods=1)
            .mean()
        )
        df['p2_win_rate_5'] = 1 - df['p1_win_rate_5']

        # 分差 / 局差
        df['point_diff'] = df['p1_points_won'] - df['p2_points_won']
        df['game_diff'] = df['p1_games'] - df['p2_games']

        # 破发点（Game-level 核心）
        df['is_break_point'] = (
            ((df['server'] == 2) & (df['p1_score'] >= 40) & (df['p1_score'] > df['p2_score'])) |
            ((df['server'] == 1) & (df['p2_score'] >= 40) & (df['p2_score'] > df['p1_score']))
        ).astype(int)

        return df

    def build_game_labels(self, df):
        """
        构造：每一局的最终胜者
        """
        game_results = []

        for match_id, group in df.groupby('match_id'):
            for (_, game_id), g in group.groupby(['set_no', 'game_no']):
                winner = g['game_victor'].iloc[-1]
                game_results.append({
                    'match_id': match_id,
                    'set_no': g['set_no'].iloc[0],
                    'game_no': game_id,
                    'game_winner': 1 if winner == 1 else 0
                })

        return pd.DataFrame(game_results)

    def create_sequences(self, df, game_labels):
        """
        用局开始前的 seq_length 个 point 作为输入
        """
        X, y = [], []

        scaler = StandardScaler()

        for _, row in game_labels.iterrows():
            match_id = row['match_id']
            set_no = row['set_no']
            game_no = row['game_no']

            game_df = df[
                (df['match_id'] == match_id) &
                (df['set_no'] == set_no) &
                (df['game_no'] == game_no)
            ]

            if len(game_df) < self.seq_length:
                continue

            seq_df = game_df.iloc[:self.seq_length]
            features = scaler.fit_transform(seq_df[self.feature_cols])

            X.append(features)
            y.append(row['game_winner'])

        return (
            torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)
        )
