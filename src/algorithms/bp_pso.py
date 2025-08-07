"""
粒子群优化BP神经网络实现
使用粒子群算法优化BP神经网络的权重和偏置
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
import warnings
warnings.filterwarnings('ignore')


class ParticleSwarmOptimizer:
    """粒子群优化算法实现"""
    
    def __init__(self, n_particles=30, n_dimensions=None, max_iterations=100,
                 w=0.729, c1=1.494, c2=1.494, bounds=(-2, 2)):
        """
        初始化粒子群优化器
        
        Args:
            n_particles (int): 粒子数量
            n_dimensions (int): 问题维度
            max_iterations (int): 最大迭代次数
            w (float): 惯性权重
            c1 (float): 认知系数
            c2 (float): 社会系数
            bounds (tuple): 搜索边界
        """
        self.n_particles = n_particles
        self.n_dimensions = n_dimensions
        self.max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.bounds = bounds
        
        # 粒子群状态
        self.particles = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        
        # 优化历史
        self.fitness_history = []
        self.best_fitness_history = []
    
    def initialize_swarm(self):
        """初始化粒子群"""
        # 随机初始化粒子位置
        self.particles = np.random.uniform(
            self.bounds[0], self.bounds[1], 
            (self.n_particles, self.n_dimensions)
        )
        
        # 随机初始化粒子速度
        self.velocities = np.random.uniform(
            -abs(self.bounds[1] - self.bounds[0]) * 0.1,
            abs(self.bounds[1] - self.bounds[0]) * 0.1,
            (self.n_particles, self.n_dimensions)
        )
        
        # 初始化个体最佳
        self.personal_best_positions = self.particles.copy()
        self.personal_best_fitness = np.full(self.n_particles, float('inf'))
        
        # 初始化全局最佳
        self.global_best_position = None
        self.global_best_fitness = float('inf')
    
    def evaluate_fitness(self, position, X, y, network_structure):
        """
        评估粒子适应度
        
        Args:
            position (np.ndarray): 粒子位置（权重向量）
            X (np.ndarray): 输入特征
            y (np.ndarray): 目标值
            network_structure (tuple): 网络结构
            
        Returns:
            float: 适应度值（MSE）
        """
        try:
            # 创建神经网络
            network = MLPRegressor(
                hidden_layer_sizes=network_structure,
                max_iter=1,
                warm_start=True,
                random_state=42
            )
            
            # 初始化网络
            network.fit(X[:1], y[:1])
            
            # 设置权重
            self._set_weights(network, position)
            
            # 预测
            y_pred = network.predict(X)
            
            # 计算MSE作为适应度（越小越好）
            mse = mean_squared_error(y, y_pred)
            
            return mse
            
        except Exception as e:
            return float('inf')  # 返回极大值表示适应度很差
    
    def _set_weights(self, network, weights):
        """设置网络权重"""
        start_idx = 0
        
        # 设置权重矩阵
        for i, coef in enumerate(network.coefs_):
            size = coef.size
            network.coefs_[i] = weights[start_idx:start_idx+size].reshape(coef.shape)
            start_idx += size
        
        # 设置偏置
        for i, intercept in enumerate(network.intercepts_):
            size = intercept.size
            network.intercepts_[i] = weights[start_idx:start_idx+size].reshape(intercept.shape)
            start_idx += size
    
    def _get_weights_size(self, input_size, hidden_sizes, output_size):
        """计算权重向量的总大小"""
        sizes = [input_size] + list(hidden_sizes) + [output_size]
        total_size = 0
        
        # 权重矩阵大小
        for i in range(len(sizes) - 1):
            total_size += sizes[i] * sizes[i + 1]
        
        # 偏置大小
        for i in range(1, len(sizes)):
            total_size += sizes[i]
        
        return total_size
    
    def update_velocities_and_positions(self):
        """更新粒子速度和位置"""
        r1 = np.random.random((self.n_particles, self.n_dimensions))
        r2 = np.random.random((self.n_particles, self.n_dimensions))
        
        # 更新速度
        cognitive_component = self.c1 * r1 * (self.personal_best_positions - self.particles)
        social_component = self.c2 * r2 * (self.global_best_position - self.particles)
        
        self.velocities = (self.w * self.velocities + 
                          cognitive_component + 
                          social_component)
        
        # 限制速度
        max_velocity = abs(self.bounds[1] - self.bounds[0]) * 0.2
        self.velocities = np.clip(self.velocities, -max_velocity, max_velocity)
        
        # 更新位置
        self.particles += self.velocities
        
        # 确保粒子在边界内
        self.particles = np.clip(self.particles, self.bounds[0], self.bounds[1])
    
    def optimize(self, X, y, network_structure):
        """
        执行粒子群优化
        
        Args:
            X (np.ndarray): 训练特征
            y (np.ndarray): 训练目标
            network_structure (tuple): 网络结构
            
        Returns:
            np.ndarray: 最优权重向量
        """
        input_size = X.shape[1]
        output_size = y.shape[1] if len(y.shape) > 1 else 1
        
        # 设置问题维度
        self.n_dimensions = self._get_weights_size(input_size, network_structure, output_size)
        
        # 初始化粒子群
        self.initialize_swarm()
        
        print(f"开始粒子群优化，粒子数: {self.n_particles}, 最大迭代数: {self.max_iterations}")
        print(f"问题维度: {self.n_dimensions}")
        
        for iteration in range(self.max_iterations):
            iteration_fitness = []
            
            # 评估所有粒子
            for i in range(self.n_particles):
                fitness = self.evaluate_fitness(self.particles[i], X, y, network_structure)
                iteration_fitness.append(fitness)
                
                # 更新个体最佳
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.particles[i].copy()
                
                # 更新全局最佳
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.particles[i].copy()
            
            # 记录历史
            avg_fitness = np.mean(iteration_fitness)
            self.fitness_history.append(avg_fitness)
            self.best_fitness_history.append(self.global_best_fitness)
            
            # 打印进度
            if iteration % 10 == 0:
                print(f"第 {iteration} 代 - 最佳适应度: {self.global_best_fitness:.4f}, "
                      f"平均适应度: {avg_fitness:.4f}")
            
            # 更新粒子速度和位置
            if iteration < self.max_iterations - 1:
                self.update_velocities_and_positions()
        
        print(f"粒子群优化完成，最佳适应度: {self.global_best_fitness:.4f}")
        
        return self.global_best_position


class PSOBPPredictor:
    """粒子群优化的BP神经网络预测器"""
    
    def __init__(self, hidden_layers=(64, 32), n_particles=30, max_iterations=50,
                 w=0.729, c1=1.494, c2=1.494, random_state=42):
        """
        初始化粒子群优化的BP网络
        
        Args:
            hidden_layers (tuple): 隐藏层结构
            n_particles (int): 粒子数量
            max_iterations (int): 最大迭代次数
            w (float): 惯性权重
            c1 (float): 认知系数
            c2 (float): 社会系数
            random_state (int): 随机种子
        """
        self.hidden_layers = hidden_layers
        self.n_particles = n_particles
        self.max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.random_state = random_state
        
        # 设置随机种子
        np.random.seed(random_state)
        
        # 初始化组件
        self.pso = ParticleSwarmOptimizer(
            n_particles=n_particles,
            max_iterations=max_iterations,
            w=w,
            c1=c1,
            c2=c2
        )
        
        self.network = None
        self.best_weights = None
        self.training_history = {}
        self.is_trained = False
    
    def train(self, X_train, y_train, verbose=True):
        """
        训练模型
        
        Args:
            X_train (np.ndarray): 训练特征
            y_train (np.ndarray): 训练目标
            verbose (bool): 是否打印训练信息
        """
        print("开始粒子群优化BP神经网络训练...")
        
        # 确保y_train是二维的
        if len(y_train.shape) == 1:
            y_train = y_train.reshape(-1, 1)
        
        # 创建基础网络结构
        self.network = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            max_iter=1,
            warm_start=True,
            random_state=self.random_state
        )
        
        # 初始化网络
        self.network.fit(X_train[:1], y_train[:1])
        
        # 使用粒子群算法优化权重
        self.best_weights = self.pso.optimize(X_train, y_train, self.hidden_layers)
        
        # 将最佳权重设置到网络中
        self._set_best_weights()
        
        # 保存训练历史
        self.training_history = {
            'best_fitness': self.pso.best_fitness_history,
            'avg_fitness': self.pso.fitness_history
        }
        
        self.is_trained = True
        print("粒子群优化BP神经网络训练完成")
        
        if verbose:
            print(f"最佳适应度: {min(self.training_history['best_fitness']):.4f}")
    
    def _set_best_weights(self):
        """设置最佳权重到网络中"""
        start_idx = 0
        
        # 设置权重矩阵
        for i, coef in enumerate(self.network.coefs_):
            size = coef.size
            self.network.coefs_[i] = self.best_weights[start_idx:start_idx+size].reshape(coef.shape)
            start_idx += size
        
        # 设置偏置
        for i, intercept in enumerate(self.network.intercepts_):
            size = intercept.size
            self.network.intercepts_[i] = self.best_weights[start_idx:start_idx+size].reshape(intercept.shape)
            start_idx += size
    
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
        
        return self.network.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        评估模型性能
        
        Args:
            X_test (np.ndarray): 测试特征
            y_test (np.ndarray): 测试目标
            
        Returns:
            tuple: (评估指标, 预测结果)
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        # 预测
        y_pred = self.predict(X_test)
        
        # 确保维度一致
        if len(y_test.shape) == 1:
            y_test = y_test.reshape(-1, 1)
        if len(y_pred.shape) == 1:
            y_pred = y_pred.reshape(-1, 1)
        
        # 计算各种指标
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # 如果是多输出回归，计算每个输出的指标
        if y_test.shape[1] > 1:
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
        
        prediction = self.network.predict(features)[0]
        return prediction if len(prediction.shape) > 0 else np.array([prediction])
    
    def get_training_history(self):
        """
        获取训练历史
        
        Returns:
            dict: 训练历史
        """
        return self.training_history
    
    def get_model_info(self):
        """
        获取模型信息
        
        Returns:
            dict: 模型信息
        """
        info = {
            'algorithm': 'Particle Swarm Optimization BP Neural Network',
            'hidden_layers': self.hidden_layers,
            'n_particles': self.n_particles,
            'max_iterations': self.max_iterations,
            'w': self.w,
            'c1': self.c1,
            'c2': self.c2,
            'random_state': self.random_state,
            'is_trained': self.is_trained
        }
        
        if self.is_trained:
            info['best_fitness'] = min(self.training_history['best_fitness'])
            info['final_avg_fitness'] = self.training_history['avg_fitness'][-1]
        
        return info


if __name__ == "__main__":
    # 测试粒子群优化BP网络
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
    pso_bp_predictor = PSOBPPredictor(
        hidden_layers=(32, 16),
        n_particles=20,
        max_iterations=30,
        w=0.729,
        c1=1.494,
        c2=1.494
    )
    
    try:
        # 训练模型
        pso_bp_predictor.train(X_train, y_train)
        
        # 评估模型
        metrics, y_pred = pso_bp_predictor.evaluate(X_test, y_test)
        print(f"\n模型评估结果:")
        if isinstance(metrics, dict) and 'overall' in metrics:
            for key, value in metrics['overall'].items():
                print(f"{key.upper()}: {value:.4f}")
        else:
            for key, value in metrics.items():
                print(f"{key.upper()}: {value:.4f}")
        
        # 获取训练历史
        history = pso_bp_predictor.get_training_history()
        print(f"\n训练历史:")
        print(f"最佳适应度: {min(history['best_fitness']):.4f}")
        print(f"最终平均适应度: {history['avg_fitness'][-1]:.4f}")
        
        # 测试单样本预测
        sample_features = X_test[0]
        prediction = pso_bp_predictor.predict_single(sample_features)
        print(f"\n单样本预测:")
        print(f"预测结果: {prediction}")
        print(f"真实值: {y_test[0]}")
        
    except Exception as e:
        print(f"粒子群优化BP网络测试失败: {e}")
        import traceback
        traceback.print_exc()
