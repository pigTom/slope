"""
数据加载模块
负责从Excel文件加载边坡稳定性数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class SlopeDataLoader:
    """边坡数据加载器"""
    
    def __init__(self, data_path=None):
        """
        初始化数据加载器
        
        Args:
            data_path (str): 数据文件路径，默认为项目根目录下的data/slope_data.xlsx
        """
        if data_path is None:
            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent
            data_path = project_root / "data" / "slope_data.xlsx"
        
        self.data_path = Path(data_path)
        self.raw_data = None
        self.features = None
        self.targets = None
        
        # 定义列名映射
        self.feature_columns = [
            '单轴抗压强度(MPa)',
            '粘聚力(MPa)',     # 岩石粘聚力
            '内摩擦角(°)',     # 岩石内摩擦角
            '边坡高度(m)',
            'CSMR值',
            'GSI'
        ]
        
        self.target_columns = [
            '粘聚力(KPa)',     # 岩体粘聚力
            '内摩擦角(°)'      # 岩体内摩擦角
        ]
    
    def load_data(self):
        """
        加载数据文件
        
        Returns:
            pd.DataFrame: 原始数据
        """
        try:
            if not self.data_path.exists():
                raise FileNotFoundError(f"数据文件不存在: {self.data_path}")
            
            # 读取Excel文件
            self.raw_data = pd.read_excel(self.data_path, engine='openpyxl')
            
            print(f"成功加载数据，共 {len(self.raw_data)} 条记录")
            print(f"数据列名: {list(self.raw_data.columns)}")
            
            return self.raw_data
            
        except Exception as e:
            print(f"加载数据文件失败: {e}")
            raise
    
    def extract_features_targets(self):
        """
        提取特征和目标变量
        
        Returns:
            tuple: (features, targets) 特征矩阵和目标矩阵
        """
        if self.raw_data is None:
            self.load_data()
        
        try:
            # 根据实际列名映射提取数据
            # 实际的列名可能与预期不同，需要根据实际情况调整
            actual_columns = list(self.raw_data.columns)
            print(f"实际列名: {actual_columns}")
            
            # 根据实际数据结构调整：前6列是输入特征，后2列是预测目标
            if len(actual_columns) >= 8:
                # 输入特征：单轴抗压强度、粘聚力、内摩擦角、边坡高度、CSMR值、GSI
                feature_cols = actual_columns[1:7]  # 跳过序号列，取6个输入特征
                # 预测目标：粘聚力(KPa)、内摩擦角(°)
                target_cols = actual_columns[7:9]   # 取最后2列作为预测目标
            else:
                raise ValueError(f"数据列数不足，期望至少8列，实际{len(actual_columns)}列")
            
            # 提取特征
            self.features = self.raw_data[feature_cols].values.astype(np.float32)
            
            # 提取目标
            self.targets = self.raw_data[target_cols].values.astype(np.float32)
            
            print(f"特征矩阵形状: {self.features.shape}")
            print(f"目标矩阵形状: {self.targets.shape}")
            print(f"特征列: {feature_cols}")
            print(f"目标列: {target_cols}")
            
            return self.features, self.targets
            
        except Exception as e:
            print(f"提取特征和目标变量失败: {e}")
            raise
    
    def get_feature_names(self):
        """
        获取特征名称
        
        Returns:
            list: 特征名称列表
        """
        if self.raw_data is None:
            self.load_data()
        
        actual_columns = list(self.raw_data.columns)
        if len(actual_columns) >= 8:
            return actual_columns[1:7]  # 返回6个输入特征列名
        else:
            return self.feature_columns  # 返回所有6个特征
    
    def get_target_names(self):
        """
        获取目标变量名称
        
        Returns:
            list: 目标变量名称列表
        """
        if self.raw_data is None:
            self.load_data()
        
        actual_columns = list(self.raw_data.columns)
        if len(actual_columns) >= 8:
            return actual_columns[7:9]  # 返回预测目标列名（粘聚力、内摩擦角）
        else:
            return self.target_columns
    
    def get_data_summary(self):
        """
        获取数据摘要信息
        
        Returns:
            dict: 数据摘要信息
        """
        if self.raw_data is None:
            self.load_data()
        
        summary = {
            'total_samples': len(self.raw_data),
            'feature_count': len(self.get_feature_names()),
            'target_count': len(self.get_target_names()),
            'feature_names': self.get_feature_names(),
            'target_names': self.get_target_names(),
            'data_types': self.raw_data.dtypes.to_dict(),
            'missing_values': self.raw_data.isnull().sum().to_dict(),
            'statistics': self.raw_data.describe().to_dict()
        }
        
        return summary


if __name__ == "__main__":
    # 测试数据加载器
    loader = SlopeDataLoader()
    
    try:
        # 加载数据
        data = loader.load_data()
        print(f"\n数据预览:\n{data.head()}")
        
        # 提取特征和目标
        features, targets = loader.extract_features_targets()
        print(f"\n特征前5行:\n{features[:5]}")
        print(f"\n目标前5行:\n{targets[:5]}")
        
        # 获取数据摘要
        summary = loader.get_data_summary()
        print(f"\n数据摘要:")
        for key, value in summary.items():
            if key not in ['statistics']:
                print(f"{key}: {value}")
        
    except Exception as e:
        print(f"测试失败: {e}")
