import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

# 设置绘图风格
plt.style.use('seaborn-v0_8-muted')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文支持
plt.rcParams['axes.unicode_minus'] = False

def plot_model_performance(results_metrics, save_path='accuracy_comparison.png'):
    """
    1. 模型性能对比图 (对应报告 6.1)
    展示不同架构 (RNN, LSTM, GRU, Transformer) 的准确率
    """
    plt.figure(figsize=(10, 6))
    names = list(results_metrics.keys())
    accs = [m[0] for m in results_metrics.values()]
    
    colors = sns.color_palette("viridis", len(names))
    bars = plt.bar(names, accs, color=colors)
    
    # 添加数值标签
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.005, f'{yval:.3f}', ha='center', va='bottom')

    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison (Next Point Prediction)")
    plt.ylim(0.5, 0.65) # 聚焦差异
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(save_path)
    plt.close()

def plot_momentum_comparison(test_predictions, sample_match_id, save_path='momentum_curve_sample.png'):
    """
    2. 动量演变曲线对比图 (对应报告 6.2)
    对比 LSTM (平滑) 与 Transformer (灵敏) 的势头捕获能力
    """
    plt.figure(figsize=(15, 6))
    
    # 至少对比这两个核心模型
    for name in ["LSTM+Dropout", "Transformer"]:
        if name in test_predictions:
            res_df = test_predictions[name]
            match_data = res_df[res_df['match_id'] == sample_match_id]
            plt.plot(match_data['point_no'], match_data['pred_win_prob_p1'], label=f"{name} Momentum", alpha=0.8)
    
    plt.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel("Point Number")
    plt.ylabel("P1 Win Probability (Momentum)")
    plt.title(f"Momentum Trajectory Comparison (Match: {sample_match_id})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(save_path)
    plt.close()

def plot_advanced_visualizations(results_df, model, X_test, feature_cols):
    """
    高级动力学与特征分析 (对应报告 6.3, 6.4, 7.3)
    """
    # --- 3. 动量热力图: 比分 vs 势头 ---
    plt.figure(figsize=(10, 8))
    pivot_table = results_df.pivot_table(
        values='pred_win_prob_p1', 
        index='p1_score', 
        columns='p2_score', 
        aggfunc='mean'
    )
    sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap='RdYlGn', center=0.5)
    plt.title('Momentum Heatmap: Avg P1 Win Prob by Game Score')
    plt.xlabel('Player 2 Point Score')
    plt.ylabel('Player 1 Point Score')
    plt.savefig('momentum_score_heatmap.png')
    plt.close()

    # --- 4. 动量相空间图: 状态 vs 变化率 ---
    results_df['momentum_delta'] = results_df.groupby('match_id')['pred_win_prob_p1'].diff()
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=results_df, x='pred_win_prob_p1', y='momentum_delta', 
                    hue='point_victor', alpha=0.4, palette='coolwarm', edgecolor=None)
    plt.axhline(0, color='black', lw=1, ls='--')
    plt.axvline(0.5, color='black', lw=1, ls='--')
    plt.title('Momentum Phase Space: Current State vs. Rate of Change')
    plt.xlabel('Momentum ($M_t$)')
    plt.ylabel('Momentum Change ($\Delta M$)')
    plt.savefig('momentum_phase_portrait.png')
    plt.close()

    # --- 5. 关键分冲击分析: 破发点的影响 ---
    # 定义关键分: 任何一方得分 >= 40 
    results_df['is_critical'] = ((results_df['p1_score'] >= 40) | (results_df['p2_score'] >= 40)).astype(int)
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='is_critical', y=results_df['momentum_delta'].abs(), data=results_df, palette='Set2')
    plt.title('Momentum Volatility at Critical Points')
    plt.xticks([0, 1], ['Normal Point', 'Critical Point (Set/Break)'])
    plt.ylabel('Abs Momentum Shift ($|\Delta M|$)')
    plt.savefig('critical_point_impact.png')
    plt.close()

    # --- 6. 特征重要性分析 (Permutation) ---
    print("Calculating Feature Importance...")
    def model_predict(X):
        model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            return model(X_t).numpy().flatten()

    sample_size = min(500, len(X_test))
    base_preds = model_predict(X_test[:sample_size].cpu() if hasattr(X_test, 'cpu') else X_test[:sample_size])
    importances = []
    
    for i in range(len(feature_cols)):
        X_shuffled = X_test[:sample_size].clone().cpu().numpy()
        np.random.shuffle(X_shuffled[:, :, i])
        shuffled_preds = model_predict(X_shuffled)
        importance = np.mean(np.abs(base_preds - shuffled_preds))
        importances.append(importance)

    importance_df = pd.DataFrame({'feature': feature_cols, 'importance': importances}).sort_values('importance', ascending=True)
    plt.figure(figsize=(10, 8))
    plt.barh(importance_df['feature'], importance_df['importance'], color='teal')
    plt.title('Feature Importance: What Drives Momentum?')
    plt.xlabel('Mean Absolute Shift in Prediction')
    plt.savefig('feature_importance.png')
    plt.close()

    # --- 7. 累计动量流图 (Integrated Advantage) ---
    sample_match = results_df[results_df['match_id'] == results_df['match_id'].iloc[0]].copy()
    sample_match['cum_momentum'] = (sample_match['pred_win_prob_p1'] - 0.5).cumsum()
    plt.figure(figsize=(14, 6))
    plt.fill_between(sample_match['point_no'], sample_match['cum_momentum'], 
                     where=(sample_match['cum_momentum'] >= 0), color='green', alpha=0.3, label='P1 Cumulative Advantage')
    plt.fill_between(sample_match['point_no'], sample_match['cum_momentum'], 
                     where=(sample_match['cum_momentum'] < 0), color='red', alpha=0.3, label='P2 Cumulative Advantage')
    plt.plot(sample_match['point_no'], sample_match['cum_momentum'], color='black', lw=1)
    plt.title('Cumulative Momentum Flow: Integrated Advantage over Match')
    plt.xlabel('Point Number')
    plt.ylabel('Momentum Index (Cumulative)')
    plt.legend()
    plt.savefig('cumulative_momentum_flow.png')
    plt.close()

    # --- 8. [新增] 回合长度与动量稳定性 ---
    plt.figure(figsize=(10, 6))
    sns.regplot(data=results_df.sample(min(1000, len(results_df))), 
                x='rally_count', y='pred_win_prob_p1', 
                scatter_kws={'alpha':0.2}, line_kws={'color':'red'})
    plt.title('Impact of Rally Length on Momentum')
    plt.xlabel('Rally Count (Number of strokes)')
    plt.ylabel('Momentum Score')
    plt.savefig('rally_momentum_corr.png')
    plt.close()

    # --- 9. [新增] 发球优势分布图 ---
    plt.figure(figsize=(8, 6))
    sns.violinplot(x='server', y='pred_win_prob_p1', data=results_df, palette='muted')
    plt.title('Momentum Distribution by Server')
    plt.xticks([0, 1], ['Player 1 Serving', 'Player 2 Serving'])
    plt.ylabel('Momentum Score')
    plt.savefig('server_momentum_dist.png')
    plt.close()

    print("所有核心及高级可视化图表（共 9 张）已成功保存。")