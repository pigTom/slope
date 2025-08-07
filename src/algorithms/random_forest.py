"""
随机森林回归算法实现
基于scikit-learn的随机森林算法进行边坡稳定性预测
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class RandomForestPredictor:
    """随机森林预测器"""
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42, n_jobs=-1):
        """
        初始化随机森林预测器
        
        Args:
            n_estimators (int): 树的数量，默认100
            max_depth (int): 树的最大深度，默认None
            random_state (int): 随机种子，默认42
            n_jobs (int): 并行任务数，默认-1(使用所有CPU)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        # 初始化模型
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        
        # 存储训练历史
        self.training_history = {
            'train_scores': [],
            'val_scores': [],
            'feature_importance': None
        }
        
        # 存储最佳参数
        self.best_params = None
        self.is_trained = False
    
    def tune_hyperparameters(self, X_train, y_train, cv=5, scoring='r2'):
        """
        超参数调优
        
        Args:
            X_train (np.ndarray): 训练特征
            y_train (np.ndarray): 训练目标
            cv (int): 交叉验证折数
            scoring (str): 评分指标
        
        Returns:
            dict: 最佳参数
        """
        print("开始随机森林超参数调优...")
        
        # 定义参数网格
        param_grid = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        
        # 创建网格搜索对象
        grid_search = GridSearchCV(
            estimator=RandomForestRegressor(random_state=self.random_state, n_jobs=self.n_jobs),
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=1
        )
        
        # 执行网格搜索
        grid_search.fit(X_train, y_train)
        
        # 保存最佳参数
        self.best_params = grid_search.best_params_
        
        # 使用最佳参数更新模型
        self.model = RandomForestRegressor(**self.best_params, random_state=self.random_state, n_jobs=self.n_jobs)
        
        print(f"最佳参数: {self.best_params}")
        print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")
        
        return self.best_params
    
    def train(self, X_train, y_train, tune_params=True, cv=5):
        """
        训练随机森林模型
        
        Args:
            X_train (np.ndarray): 训练特征
            y_train (np.ndarray): 训练目标
            tune_params (bool): 是否进行参数调优
            cv (int): 交叉验证折数
        """
        print("开始训练随机森林模型...")
        
        # 超参数调优
        if tune_params:
            self.tune_hyperparameters(X_train, y_train, cv=cv)
        
        # 训练模型
        self.model.fit(X_train, y_train)
        
        # 计算特征重要性
        self.training_history['feature_importance'] = self.model.feature_importances_
        
        # 交叉验证评分
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=cv, scoring='r2')
        self.training_history['cv_scores'] = cv_scores
        
        print(f"交叉验证R²分数: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"特征重要性: {self.training_history['feature_importance']}")
        
        self.is_trained = True
        print("随机森林模型训练完成")
    
    def predict(self, X):
        """
        进行预测
        
        Args:
            X (np.ndarray): 输入特征
            
        Returns:
            np.ndarray: 预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        评估模型性能
        
        Args:
            X_test (np.ndarray): 测试特征
            y_test (np.ndarray): 测试目标
            
        Returns:
            dict: 评估结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        # 预测
        y_pred = self.predict(X_test)
        
        # 计算各种指标
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # 如果是多输出回归，计算每个输出的指标
        if len(y_test.shape) > 1 and y_test.shape[1] > 1:
            metrics = {
                'overall': {
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2
                }
            }
            
            # 计算每个输出的指标
            for i in range(y_test.shape[1]):
                mse_i = mean_squared_error(y_test[:, i], y_pred[:, i])
                rmse_i = np.sqrt(mse_i)
                mae_i = mean_absolute_error(y_test[:, i], y_pred[:, i])
                r2_i = r2_score(y_test[:, i], y_pred[:, i])
                
                metrics[f'output_{i}'] = {
                    'mse': mse_i,
                    'rmse': rmse_i,
                    'mae': mae_i,
                    'r2': r2_i
                }
        else:
            metrics = {
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            }
        
        return metrics, y_pred
    
    def get_feature_importance(self):
        """
        获取特征重要性
        
        Returns:
            np.ndarray: 特征重要性分数
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        return self.training_history['feature_importance']
    
    def save_model(self, filepath):
        """
        保存模型
        
        Args:
            filepath (str): 保存路径
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        model_data = {
            'model': self.model,
            'training_history': self.training_history,
            'best_params': self.best_params,
            'hyperparameters': {
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'random_state': self.random_state
            }
        }
        
        joblib.dump(model_data, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        """
        加载模型
        
        Args:
            filepath (str): 模型文件路径
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.training_history = model_data['training_history']
        self.best_params = model_data.get('best_params', None)
        
        hyperparams = model_data.get('hyperparameters', {})
        self.n_estimators = hyperparams.get('n_estimators', 100)
        self.max_depth = hyperparams.get('max_depth', None)
        self.random_state = hyperparams.get('random_state', 42)
        
        self.is_trained = True
        print(f"模型已从 {filepath} 加载")
    
    def predict_single(self, features):
        """
        单样本预测
        
        Args:
            features (list or np.ndarray): 单个样本的特征
            
        Returns:
            np.ndarray: 预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        # 确保输入是正确的形状
        if isinstance(features, list):
            features = np.array(features)
        
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        return self.model.predict(features)[0]
    
    def get_model_info(self):
        """
        获取模型信息
        
        Returns:
            dict: 模型信息
        """
        info = {
            'algorithm': 'Random Forest',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'random_state': self.random_state,
            'is_trained': self.is_trained,
            'best_params': self.best_params
        }
        
        if self.is_trained:
            info['feature_importance'] = self.training_history['feature_importance'].tolist()
            if 'cv_scores' in self.training_history:
                info['cv_mean_score'] = self.training_history['cv_scores'].mean()
                info['cv_std_score'] = self.training_history['cv_scores'].std()
        
        return info


if __name__ == "__main__":
    # 测试随机森林预测器
    import sys
    sys.path.append('..')
    
    from utils.data_loader import SlopeDataLoader
    from utils.preprocessor import DataPreprocessor
    
    # 加载数据
    loader = SlopeDataLoader()
    features, targets = loader.extract_features_targets()
    
    # 预处理数据
    preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
    X_train, X_test, y_train, y_test = preprocessor.process_data(
        features, targets, clean=True, split=True, scale=True
    )
    
    # 创建和训练模型
    rf_predictor = RandomForestPredictor(n_estimators=100)
    
    try:
        # 训练模型
        rf_predictor.train(X_train, y_train, tune_params=True, cv=3)
        
        # 评估模型
        metrics, y_pred = rf_predictor.evaluate(X_test, y_test)
        print(f"\n模型评估结果:")
        if isinstance(metrics, dict) and 'overall' in metrics:
            for key, value in metrics['overall'].items():
                print(f"{key.upper()}: {value:.4f}")
        else:
            for key, value in metrics.items():
                print(f"{key.upper()}: {value:.4f}")
        
        # 获取特征重要性
        importance = rf_predictor.get_feature_importance()
        feature_names = loader.get_feature_names()
        print(f"\n特征重要性:")
        for name, imp in zip(feature_names, importance):
            print(f"{name}: {imp:.4f}")
        
        # 测试单样本预测
        sample_features = X_test[0]
        prediction = rf_predictor.predict_single(sample_features)
        print(f"\n单样本预测:")
        print(f"输入特征: {sample_features}")
        print(f"预测结果: {prediction}")
        print(f"真实值: {y_test[0]}")
        
    except Exception as e:
        print(f"随机森林测试失败: {e}")
        import traceback
        traceback.print_exc()
