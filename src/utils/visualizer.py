"""
可视化工具模块
负责数据可视化和结果展示
"""

from src.utils.data_loader import SlopeDataLoader
from src.utils.preprocessor import DataPreprocessor

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')  # 设置后端为TkAgg

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ResultVisualizer:
    """结果可视化器"""
    
    def __init__(self, save_dir=None):
        """
        初始化可视化器
        
        Args:
            save_dir (str): 图片保存目录
        """
        if save_dir is None:
            project_root = Path(__file__).parent.parent.parent
            save_dir = project_root / "docs" / "figures"
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置绘图风格
        sns.set_style("whitegrid")
        plt.style.use('seaborn-v0_8')
    
    def plot_data_distribution(self, features, targets, feature_names, target_names, save=True):
        """
        绘制数据分布图
        
        Args:
            features (np.ndarray): 特征矩阵
            targets (np.ndarray): 目标矩阵
            feature_names (list): 特征名称
            target_names (list): 目标名称
            save (bool): 是否保存图片
        """
        # 特征分布图
        n_features = features.shape[1]
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i in range(n_features):
            axes[i].hist(features[:, i], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'{feature_names[i] if i < len(feature_names) else f"特征{i+1}"}')
            axes[i].set_xlabel('数值')
            axes[i].set_ylabel('频数')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save:
            plt.savefig(self.save_dir / "feature_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # 目标分布图
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for i in range(targets.shape[1]):
            axes[i].hist(targets[:, i], bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
            axes[i].set_title(f'{target_names[i] if i < len(target_names) else f"目标{i+1}"}')
            axes[i].set_xlabel('数值')
            axes[i].set_ylabel('频数')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save:
            plt.savefig(self.save_dir / "target_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_matrix(self, features, targets, feature_names, target_names, save=True):
        """
        绘制相关性矩阵
        
        Args:
            features (np.ndarray): 特征矩阵
            targets (np.ndarray): 目标矩阵
            feature_names (list): 特征名称
            target_names (list): 目标名称
            save (bool): 是否保存图片
        """
        # 合并特征和目标
        all_data = np.hstack([features, targets])
        all_names = feature_names + target_names
        
        # 计算相关性矩阵
        corr_matrix = np.corrcoef(all_data.T)
        
        # 绘制热力图
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   xticklabels=all_names,
                   yticklabels=all_names,
                   fmt='.2f',
                   cbar_kws={"shrink": .8})
        
        plt.title('特征和目标变量相关性矩阵')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save:
            plt.savefig(self.save_dir / "correlation_matrix.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_prediction_results(self, y_true, y_pred, target_names, algorithm_name, save=True):
        """
        绘制预测结果对比图
        
        Args:
            y_true (np.ndarray): 真实值
            y_pred (np.ndarray): 预测值
            target_names (list): 目标名称
            algorithm_name (str): 算法名称
            save (bool): 是否保存图片
        """
        n_targets = y_true.shape[1] if len(y_true.shape) > 1 else 1
        
        if n_targets == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        
        fig, axes = plt.subplots(1, n_targets, figsize=(6*n_targets, 5))
        if n_targets == 1:
            axes = [axes]
        
        for i in range(n_targets):
            # 散点图
            axes[i].scatter(y_true[:, i], y_pred[:, i], alpha=0.6, s=50)
            
            # 绘制理想线 (y=x)
            min_val = min(y_true[:, i].min(), y_pred[:, i].min())
            max_val = max(y_true[:, i].max(), y_pred[:, i].max())
            axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想预测线')
            
            # 计算R²
            from sklearn.metrics import r2_score
            r2 = r2_score(y_true[:, i], y_pred[:, i])
            
            axes[i].set_xlabel('真实值')
            axes[i].set_ylabel('预测值')
            axes[i].set_title(f'{target_names[i] if i < len(target_names) else f"目标{i+1}"}\nR² = {r2:.4f}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle(f'{algorithm_name} - 预测结果对比')
        plt.tight_layout()
        
        if save:
            filename = f"{algorithm_name}_prediction_results.png"
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self, history, algorithm_name, save=True):
        """
        绘制训练历史
        
        Args:
            history (dict): 训练历史，包含loss等指标
            algorithm_name (str): 算法名称
            save (bool): 是否保存图片
        """
        fig, axes = plt.subplots(1, len(history), figsize=(6*len(history), 5))
        if len(history) == 1:
            axes = [axes]
        
        for i, (metric, values) in enumerate(history.items()):
            axes[i].plot(values, linewidth=2)
            axes[i].set_title(f'{metric}')
            axes[i].set_xlabel('迭代次数')
            axes[i].set_ylabel(metric)
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle(f'{algorithm_name} - 训练历史')
        plt.tight_layout()
        
        if save:
            filename = f"{algorithm_name}_training_history.png"
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self, results_dict, target_names, save=True):
        """
        绘制模型对比图
        
        Args:
            results_dict (dict): 各算法的结果字典
            target_names (list): 目标名称
            save (bool): 是否保存图片
        """
        algorithms = list(results_dict.keys())
        n_targets = len(target_names)
        
        # 提取各算法的R²分数
        r2_scores = []
        for alg in algorithms:
            scores = []
            for i in range(n_targets):
                from sklearn.metrics import r2_score
                y_true = results_dict[alg]['y_true']
                y_pred = results_dict[alg]['y_pred']
                if len(y_true.shape) > 1:
                    score = r2_score(y_true[:, i], y_pred[:, i])
                else:
                    score = r2_score(y_true, y_pred)
                scores.append(score)
            r2_scores.append(scores)
        
        r2_scores = np.array(r2_scores)
        
        # 绘制柱状图
        x = np.arange(len(target_names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, alg in enumerate(algorithms):
            offset = (i - len(algorithms)/2) * width + width/2
            bars = ax.bar(x + offset, r2_scores[i], width, label=alg, alpha=0.8)
            
            # 在柱状图上添加数值
            for bar, score in zip(bars, r2_scores[i]):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('目标变量')
        ax.set_ylabel('R² 分数')
        ax.set_title('各算法性能对比 (R² 分数)')
        ax.set_xticks(x)
        ax.set_xticklabels(target_names)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.save_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, importance_scores, feature_names, algorithm_name, save=True):
        """
        绘制特征重要性图
        
        Args:
            importance_scores (np.ndarray): 特征重要性分数
            feature_names (list): 特征名称
            algorithm_name (str): 算法名称
            save (bool): 是否保存图片
        """
        # 按重要性排序
        sorted_indices = np.argsort(importance_scores)[::-1]
        sorted_scores = importance_scores[sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(sorted_scores)), sorted_scores, alpha=0.8, color='steelblue')
        
        # 在柱状图上添加数值
        for bar, score in zip(bars, sorted_scores):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{score:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.xlabel('特征')
        plt.ylabel('重要性分数')
        plt.title(f'{algorithm_name} - 特征重要性')
        plt.xticks(range(len(sorted_names)), sorted_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            filename = f"{algorithm_name}_feature_importance.png"
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    # 测试可视化器

    
    # 加载和预处理数据
    loader = SlopeDataLoader()
    features, targets = loader.extract_features_targets()
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.process_data(features, targets, scale=False)
    
    # 创建可视化器
    visualizer = ResultVisualizer()
    
    try:
        # 绘制数据分布
        feature_names = loader.get_feature_names()
        target_names = loader.get_target_names()
        
        visualizer.plot_data_distribution(X_train, y_train, feature_names, target_names, save=False)
        visualizer.plot_correlation_matrix(X_train, y_train, feature_names, target_names, save=False)
        
        print("可视化测试完成")
        
    except Exception as e:
        print(f"可视化测试失败: {e}")
