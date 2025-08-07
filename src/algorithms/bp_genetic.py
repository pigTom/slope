"""
遗传算法优化BP神经网络实现
使用遗传算法优化BP神经网络的权重和偏置
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
import warnings
warnings.filterwarnings('ignore')

# 简化版遗传算法实现，避免DEAP依赖问题
class SimpleGeneticAlgorithm:
    """简化的遗传算法实现"""
    
    def __init__(self, population_size=50, mutation_rate=0.1, crossover_rate=0.8, 
                 elitism_rate=0.1, max_generations=100):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_rate = elitism_rate
        self.max_generations = max_generations
        self.population = None
        self.fitness_history = []
        
    def create_individual(self, size):
        """创建个体（随机权重）"""
        return np.random.uniform(-1, 1, size)
    
    def create_population(self, individual_size):
        """创建初始种群"""
        return [self.create_individual(individual_size) for _ in range(self.population_size)]
    
    def evaluate_fitness(self, individual, X, y, network_structure):
        """评估个体适应度"""
        try:
            # 将个体权重设置到神经网络中
            network = MLPRegressor(
                hidden_layer_sizes=network_structure,
                max_iter=1,
                warm_start=True,
                random_state=42
            )
            
            # 初始化网络
            network.fit(X[:1], y[:1])
            
            # 设置权重
            self._set_weights(network, individual)
            
            # 预测
            y_pred = network.predict(X)
            
            # 计算适应度（使用负MSE，因为我们要最大化适应度）
            mse = mean_squared_error(y, y_pred)
            fitness = -mse
            
            return fitness
            
        except Exception as e:
            return -float('inf')  # 返回极低的适应度值
    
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
    
    def selection(self, population, fitness_scores, k=3):
        """锦标赛选择"""
        selected = []
        for _ in range(len(population)):
            # 随机选择k个个体进行锦标赛
            tournament_indices = np.random.choice(len(population), k, replace=False)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(population[winner_idx].copy())
        return selected
    
    def crossover(self, parent1, parent2):
        """单点交叉"""
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        crossover_point = np.random.randint(1, len(parent1))
        
        child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
        child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
        
        return child1, child2
    
    def mutate(self, individual):
        """变异操作"""
        mutated = individual.copy()
        for i in range(len(mutated)):
            if np.random.random() < self.mutation_rate:
                mutated[i] += np.random.normal(0, 0.1)
                # 保持权重在合理范围内
                mutated[i] = np.clip(mutated[i], -2, 2)
        return mutated
    
    def evolve(self, X, y, network_structure):
        """进化过程"""
        input_size = X.shape[1]
        output_size = y.shape[1] if len(y.shape) > 1 else 1
        
        # 计算权重向量大小
        weights_size = self._get_weights_size(input_size, network_structure, output_size)
        
        # 创建初始种群
        self.population = self.create_population(weights_size)
        
        best_fitness_history = []
        avg_fitness_history = []
        
        print(f"开始遗传算法优化，种群大小: {self.population_size}, 最大代数: {self.max_generations}")
        
        for generation in range(self.max_generations):
            # 评估适应度
            fitness_scores = []
            for individual in self.population:
                fitness = self.evaluate_fitness(individual, X, y, network_structure)
                fitness_scores.append(fitness)
            
            # 记录最佳和平均适应度
            best_fitness = max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)
            
            # 打印进度
            if generation % 10 == 0:
                print(f"第 {generation} 代 - 最佳适应度: {best_fitness:.4f}, 平均适应度: {avg_fitness:.4f}")
            
            # 精英保留
            elite_count = int(self.population_size * self.elitism_rate)
            elite_indices = np.argsort(fitness_scores)[-elite_count:]
            elite_individuals = [self.population[i].copy() for i in elite_indices]
            
            # 选择
            selected = self.selection(self.population, fitness_scores)
            
            # 交叉和变异
            new_population = elite_individuals.copy()
            
            while len(new_population) < self.population_size:
                parent1, parent2 = np.random.choice(len(selected), 2, replace=False)
                child1, child2 = self.crossover(selected[parent1], selected[parent2])
                
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            # 确保种群大小
            self.population = new_population[:self.population_size]
        
        # 返回最佳个体
        final_fitness_scores = [self.evaluate_fitness(ind, X, y, network_structure) for ind in self.population]
        best_individual = self.population[np.argmax(final_fitness_scores)]
        
        self.fitness_history = {
            'best_fitness': best_fitness_history,
            'avg_fitness': avg_fitness_history
        }
        
        return best_individual


class GeneticBPPredictor:
    """遗传算法优化的BP神经网络预测器"""
    
    def __init__(self, hidden_layers=(64, 32), population_size=30, max_generations=50, 
                 mutation_rate=0.1, random_state=42):
        """
        初始化遗传算法优化的BP网络
        
        Args:
            hidden_layers (tuple): 隐藏层结构
            population_size (int): 种群大小
            max_generations (int): 最大进化代数
            mutation_rate (float): 变异率
            random_state (int): 随机种子
        """
        self.hidden_layers = hidden_layers
        self.population_size = population_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.random_state = random_state
        
        # 设置随机种子
        np.random.seed(random_state)
        
        # 初始化组件
        self.genetic_algorithm = SimpleGeneticAlgorithm(
            population_size=population_size,
            max_generations=max_generations,
            mutation_rate=mutation_rate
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
        print("开始遗传算法优化BP神经网络训练...")
        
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
        
        # 使用遗传算法优化权重
        self.best_weights = self.genetic_algorithm.evolve(X_train, y_train, self.hidden_layers)
        
        # 将最佳权重设置到网络中
        self._set_best_weights()
        
        # 保存训练历史
        self.training_history = self.genetic_algorithm.fitness_history
        
        self.is_trained = True
        print("遗传算法优化BP神经网络训练完成")
        
        if verbose:
            print(f"最佳适应度: {max(self.training_history['best_fitness']):.4f}")
    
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
            'algorithm': 'Genetic Algorithm Optimized BP Neural Network',
            'hidden_layers': self.hidden_layers,
            'population_size': self.population_size,
            'max_generations': self.max_generations,
            'mutation_rate': self.mutation_rate,
            'random_state': self.random_state,
            'is_trained': self.is_trained
        }
        
        if self.is_trained:
            info['best_fitness'] = max(self.training_history['best_fitness'])
            info['final_avg_fitness'] = self.training_history['avg_fitness'][-1]
        
        return info


if __name__ == "__main__":
    # 测试遗传算法优化BP网络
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
    ga_bp_predictor = GeneticBPPredictor(
        hidden_layers=(32, 16),
        population_size=20,
        max_generations=30,
        mutation_rate=0.1
    )
    
    try:
        # 训练模型
        ga_bp_predictor.train(X_train, y_train)
        
        # 评估模型
        metrics, y_pred = ga_bp_predictor.evaluate(X_test, y_test)
        print(f"\n模型评估结果:")
        if isinstance(metrics, dict) and 'overall' in metrics:
            for key, value in metrics['overall'].items():
                print(f"{key.upper()}: {value:.4f}")
        else:
            for key, value in metrics.items():
                print(f"{key.upper()}: {value:.4f}")
        
        # 获取训练历史
        history = ga_bp_predictor.get_training_history()
        print(f"\n训练历史:")
        print(f"最佳适应度: {max(history['best_fitness']):.4f}")
        print(f"最终平均适应度: {history['avg_fitness'][-1]:.4f}")
        
        # 测试单样本预测
        sample_features = X_test[0]
        prediction = ga_bp_predictor.predict_single(sample_features)
        print(f"\n单样本预测:")
        print(f"预测结果: {prediction}")
        print(f"真实值: {y_test[0]}")
        
    except Exception as e:
        print(f"遗传算法BP网络测试失败: {e}")
        import traceback
        traceback.print_exc()
