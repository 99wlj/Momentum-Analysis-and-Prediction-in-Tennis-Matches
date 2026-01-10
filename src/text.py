import unittest
import torch
import pandas as pd
import numpy as np
import os
from models import RNNPredictor, LSTMPredictor, GRUAttentionPredictor, TransformerPredictor
from main import TennisMomentumDataProcessor
from visualization import plot_model_performance

class TestTennisMomentumSystem(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """初始化测试环境和模拟数据"""
        cls.seq_length = 10
        cls.input_dim = 16
        cls.batch_size = 8
        cls.processor = TennisMomentumDataProcessor(seq_length=cls.seq_length)
        
        # 构造模拟的 DataFrame 模拟原始 CSV 结构
        data = {
            'match_id': ['2024-test'] * 50,
            'point_no': list(range(1, 51)),
            'p1_sets': [0]*50, 'p2_sets': [0]*50,
            'p1_games': [0]*50, 'p2_games': [0]*50,
            'p1_score': [15]*50, 'p2_score': [30]*50,
            'server': [1]*50, 'serve_no': [1]*50,
            'p1_points_won': [5]*50, 'p2_points_won': [10]*50,
            'p1_distance_run': [10.5]*50, 'p2_distance_run': [11.2]*50,
            'rally_count': [4]*50, 'speed_mph': [100.0]*50,
            'point_victor': [1, 2] * 25
        }
        cls.mock_df = pd.DataFrame(data)

    def test_data_processor_dimensions(self):
        """测试预处理后的张量维度是否正确"""
        # 模拟保存和读取
        self.mock_df.to_csv("test_temp.csv", index=False)
        processed_df = self.processor.preprocess("test_temp.csv")
        X, y, meta = self.processor.create_sequences(processed_df)
        
        # 验证维度: [Samples, Seq_Len, Features]
        self.assertEqual(len(X.shape), 3)
        self.assertEqual(X.shape[1], self.seq_length)
        self.assertEqual(X.shape[2], self.input_dim)
        # 验证 Label 维度: [Samples, 1]
        self.assertEqual(y.shape[1], 1)
        
        if os.path.exists("test_temp.csv"):
            os.remove("test_temp.csv")

    def test_model_outputs(self):
        """测试所有模型是否能正常进行 Forward pass 并输出概率 (0-1)"""
        test_input = torch.randn(self.batch_size, self.seq_length, self.input_dim)
        
        models = [
            RNNPredictor(input_dim=self.input_dim),
            LSTMPredictor(input_dim=self.input_dim),
            GRUAttentionPredictor(input_dim=self.input_dim),
            TransformerPredictor(input_dim=self.input_dim)
        ]
        
        for model in models:
            output = model(test_input)
            # 检查输出形状
            self.assertEqual(output.shape, (self.batch_size, 1))
            # 检查是否使用了 Sigmoid (值在0-1之间)
            self.assertTrue(torch.all(output >= 0) and torch.all(output <= 1))

    def test_transformer_specific(self):
        """专门测试 Transformer 的多头注意力配置"""
        # 测试不匹配的维度是否会报错 (Transformer 默认 d_model 需能被 nhead 整除)
        try:
            model = TransformerPredictor(input_dim=16, nhead=4)
            success = True
        except Exception:
            success = False
        self.assertTrue(success)

    def test_visualization_interface(self):
        """测试可视化函数是否接受正确的字典格式"""
        results_metrics = {
            "RNN": (0.6, 0.55),
            "LSTM": (0.62, 0.58)
        }
        save_path = 'test_acc_plot.png'
        try:
            plot_model_performance(results_metrics, save_path=save_path)
            plot_exists = os.path.exists(save_path)
        finally:
            if os.path.exists(save_path):
                os.remove(save_path)
        
        self.assertTrue(plot_exists)

    def test_score_conversion(self):
        """测试 'AD' 分数是否正确转换为数值"""
        df_ad = pd.DataFrame({
            'match_id': ['M1', 'M1'],
            'p1_score': ['AD', '15'],
            'p2_score': ['40', 'AD'],
            'point_no': [1, 2],
            'p1_points_won': [1,1], 'p2_points_won': [1,1],
            'speed_mph': [100, 100], 'point_victor': [1, 2]
        })
        df_ad.to_csv("test_ad.csv", index=False)
        processed = self.processor.preprocess("test_ad.csv")
        
        self.assertEqual(processed['p1_score'].iloc[0], 50)
        self.assertEqual(processed['p2_score'].iloc[1], 50)
        
        if os.path.exists("test_ad.csv"):
            os.remove("test_ad.csv")

if __name__ == '__main__':
    unittest.main()