"""
卷积神经网络回归模型实现
使用TensorFlow/Keras构建CNN回归模型进行边坡稳定性预测
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 设置TensorFlow日志级别
tf.get_logger().setLevel('ERROR')


class CNNRegressor:
    """CNN回归预测器"""
    
    def __init__(self, input_shape=None, conv_layers=[(32, 3), (64, 3)], 
                 dense_layers=[128, 64], dropout_rate=0.3, learning_rate=0.001, 
                 random_state=42):
        """
        初始化CNN回归模型
        
        Args:
            input_shape (tuple): 输入形状，对于1D数据会自动调整
            conv_layers (list): 卷积层配置，每个元素为(filters, kernel_size)
            dense_layers (list): 全连接层配置
            dropout_rate (float): Dropout率
            learning_rate (float): 学习率
            random_state (int): 随机种子
        """
        self.input_shape = input_shape
        self.conv_layers = conv_layers
        self.dense_layers = dense_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.random_state = random_state
        
        # 设置随机种子
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
        
        self.model = None
        self.training_history = {}
        self.is_trained = False
    
    def _reshape_data_for_cnn(self, X):
        """
        将1D数据重塑为适合CNN的形状
        
        Args:
            X (np.ndarray): 输入数据
            
        Returns:
            np.ndarray: 重塑后的数据
        """
        if len(X.shape) == 2:
            # 对于1D特征，我们需要添加一个维度用于卷积
            # 可以将特征重塑为1D序列或者扩展为2D图像
            n_samples, n_features = X.shape
            
            # 方法1: 直接扩展维度，将每个样本的特征作为1D序列
            X_reshaped = X.reshape(n_samples, n_features, 1)
            
            # 方法2: 如果特征数量合适，可以重塑为2D
            # 例如，6个特征可以重塑为2x3或3x2
            if n_features == 6:
                # 重塑为2x3的"图像"
                X_reshaped = X.reshape(n_samples, 2, 3, 1)
            elif n_features == 8:
                # 重塑为2x4的"图像"
                X_reshaped = X.reshape(n_samples, 2, 4, 1)
            elif n_features == 9:
                # 重塑为3x3的"图像"
                X_reshaped = X.reshape(n_samples, 3, 3, 1)
            else:
                # 默认使用1D卷积方法
                X_reshaped = X.reshape(n_samples, n_features, 1)
        else:
            X_reshaped = X
        
        return X_reshaped
    
    def _build_model(self, input_shape, output_dim):
        """
        构建CNN模型
        
        Args:
            input_shape (tuple): 输入形状
            output_dim (int): 输出维度
        """
        model = keras.Sequential()
        
        # 输入层
        model.add(layers.Input(shape=input_shape))
        
        # 判断是1D还是2D卷积
        if len(input_shape) == 2:  # 1D数据 (length, channels)
            # 1D卷积层
            for i, (filters, kernel_size) in enumerate(self.conv_layers):
                model.add(layers.Conv1D(
                    filters=filters,
                    kernel_size=kernel_size,
                    activation='relu',
                    padding='same',
                    name=f'conv1d_{i+1}'
                ))
                model.add(layers.BatchNormalization())
                model.add(layers.MaxPooling1D(pool_size=2, padding='same'))
                model.add(layers.Dropout(self.dropout_rate))
        
        elif len(input_shape) == 3:  # 2D数据 (height, width, channels)
            # 2D卷积层
            for i, (filters, kernel_size) in enumerate(self.conv_layers):
                model.add(layers.Conv2D(
                    filters=filters,
                    kernel_size=(kernel_size, kernel_size),
                    activation='relu',
                    padding='same',
                    name=f'conv2d_{i+1}'
                ))
                model.add(layers.BatchNormalization())
                model.add(layers.MaxPooling2D(pool_size=(2, 2), padding='same'))
                model.add(layers.Dropout(self.dropout_rate))
        
        # 展平层
        model.add(layers.Flatten())
        
        # 全连接层
        for i, units in enumerate(self.dense_layers):
            model.add(layers.Dense(
                units=units,
                activation='relu',
                name=f'dense_{i+1}'
            ))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(self.dropout_rate))
        
        # 输出层
        model.add(layers.Dense(
            units=output_dim,
            activation='linear',
            name='output'
        ))
        
        # 编译模型
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100, 
              batch_size=32, verbose=1, early_stopping=True, patience=10):
        """
        训练CNN模型
        
        Args:
            X_train (np.ndarray): 训练特征
            y_train (np.ndarray): 训练目标
            X_val (np.ndarray): 验证特征
            y_val (np.ndarray): 验证目标
            epochs (int): 训练轮数
            batch_size (int): 批大小
            verbose (int): 详细程度
            early_stopping (bool): 是否使用早停
            patience (int): 早停耐心
        """
        print("开始训练CNN回归模型...")
        
        # 重塑数据
        X_train_reshaped = self._reshape_data_for_cnn(X_train)
        
        if X_val is not None:
            X_val_reshaped = self._reshape_data_for_cnn(X_val)
        else:
            # 如果没有提供验证集，从训练集中分割20%
            from sklearn.model_selection import train_test_split
            X_train_reshaped, X_val_reshaped, y_train, y_val = train_test_split(
                X_train_reshaped, y_train, test_size=0.2, random_state=self.random_state
            )
        
        # 确保y是二维的
        if len(y_train.shape) == 1:
            y_train = y_train.reshape(-1, 1)
        if len(y_val.shape) == 1:
            y_val = y_val.reshape(-1, 1)
        
        # 构建模型
        input_shape = X_train_reshaped.shape[1:]
        output_dim = y_train.shape[1]
        self.model = self._build_model(input_shape, output_dim)
        
        print(f"模型结构:")
        self.model.summary()
        print(f"输入形状: {input_shape}")
        print(f"输出维度: {output_dim}")
        
        # 设置回调函数
        callbacks = []
        
        if early_stopping:
            early_stop = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)
        
        # 学习率调度
        lr_scheduler = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience//2,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(lr_scheduler)
        
        # 训练模型
        history = self.model.fit(
            X_train_reshaped, y_train,
            validation_data=(X_val_reshaped, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # 保存训练历史
        self.training_history = {
            'loss': history.history['loss'],
            'val_loss': history.history['val_loss'],
            'mae': history.history['mae'],
            'val_mae': history.history['val_mae']
        }
        
        self.is_trained = True
        print("CNN模型训练完成")
    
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
        
        X_reshaped = self._reshape_data_for_cnn(X)
        return self.model.predict(X_reshaped, verbose=0)
    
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
        
        prediction = self.predict(features)[0]
        return prediction
    
    def get_training_history(self):
        """
        获取训练历史
        
        Returns:
            dict: 训练历史
        """
        return self.training_history
    
    def save_model(self, filepath):
        """
        保存模型
        
        Args:
            filepath (str): 保存路径
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        self.model.save(filepath)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        """
        加载模型
        
        Args:
            filepath (str): 模型文件路径
        """
        self.model = keras.models.load_model(filepath)
        self.is_trained = True
        print(f"模型已从 {filepath} 加载")
    
    def get_model_info(self):
        """
        获取模型信息
        
        Returns:
            dict: 模型信息
        """
        info = {
            'algorithm': 'Convolutional Neural Network',
            'conv_layers': self.conv_layers,
            'dense_layers': self.dense_layers,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'random_state': self.random_state,
            'is_trained': self.is_trained
        }
        
        if self.is_trained and self.training_history:
            info['final_train_loss'] = self.training_history['loss'][-1]
            info['final_val_loss'] = self.training_history['val_loss'][-1]
            info['best_val_loss'] = min(self.training_history['val_loss'])
            info['training_epochs'] = len(self.training_history['loss'])
        
        return info


if __name__ == "__main__":
    # 测试CNN回归模型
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
    cnn_predictor = CNNRegressor(
        conv_layers=[(16, 3), (32, 3)],
        dense_layers=[64, 32],
        dropout_rate=0.3,
        learning_rate=0.001
    )
    
    try:
        # 训练模型
        cnn_predictor.train(
            X_train, y_train,
            X_val=X_test, y_val=y_test,
            epochs=50,
            batch_size=16,
            verbose=1
        )
        
        # 评估模型
        metrics, y_pred = cnn_predictor.evaluate(X_test, y_test)
        print(f"\n模型评估结果:")
        if isinstance(metrics, dict) and 'overall' in metrics:
            for key, value in metrics['overall'].items():
                print(f"{key.upper()}: {value:.4f}")
        else:
            for key, value in metrics.items():
                print(f"{key.upper()}: {value:.4f}")
        
        # 获取训练历史
        history = cnn_predictor.get_training_history()
        print(f"\n训练历史:")
        print(f"最终训练损失: {history['loss'][-1]:.4f}")
        print(f"最终验证损失: {history['val_loss'][-1]:.4f}")
        print(f"最佳验证损失: {min(history['val_loss']):.4f}")
        
        # 测试单样本预测
        sample_features = X_test[0]
        prediction = cnn_predictor.predict_single(sample_features)
        print(f"\n单样本预测:")
        print(f"预测结果: {prediction}")
        print(f"真实值: {y_test[0]}")
        
    except Exception as e:
        print(f"CNN模型测试失败: {e}")
        import traceback
        traceback.print_exc()
