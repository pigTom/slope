"""
数据预处理模块
负责数据清洗、标准化、分割等预处理操作
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, test_size=0.2, random_state=42, scaler_type='standard'):
        """
        初始化预处理器
        
        Args:
            test_size (float): 测试集比例，默认0.2
            random_state (int): 随机种子，默认42
            scaler_type (str): 标准化类型，'standard'或'minmax'
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler_type = scaler_type
        
        # 初始化标准化器
        if scaler_type == 'standard':
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.feature_scaler = MinMaxScaler()
            self.target_scaler = MinMaxScaler()
        else:
            raise ValueError(f"不支持的标准化类型: {scaler_type}")
        
        # 初始化缺失值填充器
        self.feature_imputer = SimpleImputer(strategy='mean')
        self.target_imputer = SimpleImputer(strategy='mean')
        
        # 存储预处理后的数据
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.y_train_scaled = None
        self.y_test_scaled = None
    
    def clean_data(self, features, targets, feature_names=None, target_names=None):
        """
        清洗数据，处理缺失值和异常值
        
        Args:
            features (np.ndarray): 特征矩阵
            targets (np.ndarray): 目标矩阵
            feature_names (list): 特征名称列表
            target_names (list): 目标名称列表
            
        Returns:
            tuple: 清洗后的(features, targets)
        """
        print("开始数据清洗...")
        
        # 检查数据形状
        print(f"原始数据形状 - 特征: {features.shape}, 目标: {targets.shape}")
        
        # 检查缺失值
        feature_missing = np.isnan(features).sum()
        target_missing = np.isnan(targets).sum()
        
        if feature_missing > 0:
            print(f"特征中发现 {feature_missing} 个缺失值，使用均值填充")
            # 打印每个特征的缺失值详情
            for i in range(features.shape[1]):
                missing_indices = np.where(np.isnan(features[:, i]))[0]
                if len(missing_indices) > 0:
                    feature_name = feature_names[i] if feature_names else f"特征{i+1}"
                    print(f"  {feature_name}: {len(missing_indices)}个缺失值，索引: {missing_indices.tolist()}")
            features = self.feature_imputer.fit_transform(features)
        
        if target_missing > 0:
            print(f"目标中发现 {target_missing} 个缺失值，使用均值填充")
            # 打印每个目标的缺失值详情
            for i in range(targets.shape[1]):
                missing_indices = np.where(np.isnan(targets[:, i]))[0]
                if len(missing_indices) > 0:
                    target_name = target_names[i] if target_names else f"目标{i+1}"
                    print(f"  {target_name}: {len(missing_indices)}个缺失值，索引: {missing_indices.tolist()}")
            targets = self.target_imputer.fit_transform(targets)
        
        # 检查异常值 (使用3σ准则)
        feature_outliers = 0
        target_outliers = 0
        
        print("检查特征异常值...")
        for i in range(features.shape[1]):
            col_data = features[:, i]
            mean_val = np.mean(col_data)
            std_val = np.std(col_data)
            outlier_mask = np.abs(col_data - mean_val) > 3 * std_val
            outlier_count = np.sum(outlier_mask)
            if outlier_count > 0:
                feature_outliers += outlier_count
                feature_name = feature_names[i] if feature_names else f"特征{i+1}"
                outlier_indices = np.where(outlier_mask)[0]
                outlier_values = col_data[outlier_mask]
                print(f"  {feature_name}: {outlier_count}个异常值")
                print(f"    索引: {outlier_indices.tolist()}")
                print(f"    异常值: {outlier_values.tolist()}")
                print(f"    均值: {mean_val:.4f}, 标准差: {std_val:.4f}")
                # 将异常值替换为均值
                features[outlier_mask, i] = mean_val
        
        print("检查目标异常值...")
        for i in range(targets.shape[1]):
            col_data = targets[:, i]
            mean_val = np.mean(col_data)
            std_val = np.std(col_data)
            outlier_mask = np.abs(col_data - mean_val) > 3 * std_val
            outlier_count = np.sum(outlier_mask)
            if outlier_count > 0:
                target_outliers += outlier_count
                target_name = target_names[i] if target_names else f"目标{i+1}"
                outlier_indices = np.where(outlier_mask)[0]
                outlier_values = col_data[outlier_mask]
                print(f"  {target_name}: {outlier_count}个异常值")
                print(f"    索引: {outlier_indices.tolist()}")
                print(f"    异常值: {outlier_values.tolist()}")
                print(f"    均值: {mean_val:.4f}, 标准差: {std_val:.4f}")
                # 将异常值替换为均值
                targets[outlier_mask, i] = mean_val
        
        if feature_outliers > 0:
            print(f"特征中发现并处理了 {feature_outliers} 个异常值")
        if target_outliers > 0:
            print(f"目标中发现并处理了 {target_outliers} 个异常值")
        
        print("数据清洗完成")
        return features, targets
    
    def split_data(self, features, targets):
        """
        分割数据为训练集和测试集
        
        Args:
            features (np.ndarray): 特征矩阵
            targets (np.ndarray): 目标矩阵
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print(f"数据分割，测试集比例: {self.test_size}")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            features, targets,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True
        )
        
        print(f"训练集形状 - 特征: {self.X_train.shape}, 目标: {self.y_train.shape}")
        print(f"测试集形状 - 特征: {self.X_test.shape}, 目标: {self.y_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def scale_data(self, fit_on_train=True):
        """
        标准化数据
        
        Args:
            fit_on_train (bool): 是否仅在训练集上拟合标准化器
        """
        if self.X_train is None or self.X_test is None:
            raise ValueError("请先调用split_data方法分割数据")
        
        print(f"数据标准化，使用 {self.scaler_type} 标准化")
        
        if fit_on_train:
            # 仅在训练集上拟合标准化器，然后应用到测试集
            self.X_train_scaled = self.feature_scaler.fit_transform(self.X_train)
            self.X_test_scaled = self.feature_scaler.transform(self.X_test)
            
            self.y_train_scaled = self.target_scaler.fit_transform(self.y_train)
            self.y_test_scaled = self.target_scaler.transform(self.y_test)
        else:
            # 在所有数据上拟合标准化器
            all_features = np.vstack([self.X_train, self.X_test])
            all_targets = np.vstack([self.y_train, self.y_test])
            
            self.feature_scaler.fit(all_features)
            self.target_scaler.fit(all_targets)
            
            self.X_train_scaled = self.feature_scaler.transform(self.X_train)
            self.X_test_scaled = self.feature_scaler.transform(self.X_test)
            
            self.y_train_scaled = self.target_scaler.transform(self.y_train)
            self.y_test_scaled = self.target_scaler.transform(self.y_test)
        
        print("数据标准化完成")
        return (self.X_train_scaled, self.X_test_scaled, 
                self.y_train_scaled, self.y_test_scaled)
    
    def inverse_transform_targets(self, scaled_targets):
        """
        反标准化目标变量
        
        Args:
            scaled_targets (np.ndarray): 标准化后的目标变量
            
        Returns:
            np.ndarray: 反标准化后的目标变量
        """
        return self.target_scaler.inverse_transform(scaled_targets)
    
    def inverse_transform_features(self, scaled_features):
        """
        反标准化特征变量
        
        Args:
            scaled_features (np.ndarray): 标准化后的特征变量
            
        Returns:
            np.ndarray: 反标准化后的特征变量
        """
        return self.feature_scaler.inverse_transform(scaled_features)
    
    def get_preprocessed_data(self, return_scaled=True):
        """
        获取预处理后的数据
        
        Args:
            return_scaled (bool): 是否返回标准化后的数据
            
        Returns:
            tuple: 预处理后的数据
        """
        if return_scaled:
            if self.X_train_scaled is None:
                raise ValueError("请先调用scale_data方法进行标准化")
            return (self.X_train_scaled, self.X_test_scaled,
                    self.y_train_scaled, self.y_test_scaled)
        else:
            if self.X_train is None:
                raise ValueError("请先调用split_data方法分割数据")
            return (self.X_train, self.X_test, self.y_train, self.y_test)
    
    def process_data(self, features, targets, clean=True, split=True, scale=True, feature_names=None, target_names=None):
        """
        一站式数据预处理
        
        Args:
            features (np.ndarray): 特征矩阵
            targets (np.ndarray): 目标矩阵
            clean (bool): 是否进行数据清洗
            split (bool): 是否分割数据
            scale (bool): 是否标准化数据
            feature_names (list): 特征名称列表
            target_names (list): 目标名称列表
            
        Returns:
            tuple: 预处理后的数据
        """
        print("开始完整数据预处理流程...")
        
        # 数据清洗
        if clean:
            features, targets = self.clean_data(features, targets, feature_names, target_names)
        
        # 数据分割
        if split:
            self.split_data(features, targets)
        else:
            self.X_train, self.y_train = features, targets
            self.X_test, self.y_test = features, targets
        
        # 数据标准化
        if scale:
            self.scale_data(fit_on_train=split)
            return self.get_preprocessed_data(return_scaled=True)
        else:
            return self.get_preprocessed_data(return_scaled=False)
    
    def get_data_statistics(self):
        """
        获取数据统计信息
        
        Returns:
            dict: 数据统计信息
        """
        stats = {}
        
        if self.X_train is not None:
            stats['train_samples'] = len(self.X_train)
            stats['feature_means'] = np.mean(self.X_train, axis=0)
            stats['feature_stds'] = np.std(self.X_train, axis=0)
            stats['target_means'] = np.mean(self.y_train, axis=0)
            stats['target_stds'] = np.std(self.y_train, axis=0)
        
        if self.X_test is not None:
            stats['test_samples'] = len(self.X_test)
        
        return stats


if __name__ == "__main__":
    # 测试数据预处理器
    from data_loader import SlopeDataLoader
    
    # 加载数据
    loader = SlopeDataLoader()
    features, targets = loader.extract_features_targets()
    
    # 预处理数据
    preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
    
    try:
        X_train, X_test, y_train, y_test = preprocessor.process_data(
            features, targets, clean=True, split=True, scale=True
        )
        
        print(f"\n预处理后数据形状:")
        print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
        print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
        
        # 获取统计信息
        stats = preprocessor.get_data_statistics()
        print(f"\n数据统计信息:")
        for key, value in stats.items():
            print(f"{key}: {value}")
        
    except Exception as e:
        print(f"预处理测试失败: {e}")
