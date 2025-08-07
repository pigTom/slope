"""
智能边坡稳定性预测系统

这个包提供了多种机器学习算法用于边坡稳定性预测，包括：
- 随机森林回归
- 遗传算法优化BP神经网络  
- 卷积神经网络回归
- 粒子群优化BP神经网络

主要模块：
- algorithms: 机器学习算法实现
- utils: 数据处理和可视化工具
- gui: 图形用户界面
"""

__version__ = "1.0.0"
__author__ = "Slope Prediction Team"
__email__ = "slope@example.com"

# 导入主要类和函数
from .utils.data_loader import SlopeDataLoader
from .utils.preprocessor import DataPreprocessor
from .utils.visualizer import ResultVisualizer

from .algorithms.random_forest import RandomForestPredictor
from .algorithms.bp_genetic import GeneticBPPredictor
from .algorithms.cnn_regression import CNNRegressor
from .algorithms.bp_pso import PSOBPPredictor

__all__ = [
    'SlopeDataLoader',
    'DataPreprocessor', 
    'ResultVisualizer',
    'RandomForestPredictor',
    'GeneticBPPredictor',
    'CNNRegressor',
    'PSOBPPredictor'
]
