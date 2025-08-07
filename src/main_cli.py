"""
智能边坡稳定性预测系统 - 命令行版本
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.data_loader import SlopeDataLoader
from src.utils.preprocessor import DataPreprocessor
from src.algorithms import (
    RandomForestPredictor,
    GeneticBPPredictor,
    CNNRegressor,
    PSOBPPredictor
)


class SlopePredictionCLI:
    """边坡稳定性预测命令行界面"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.default_data_path = self.project_root / "data" / "slope_data.xlsx"
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        self.target_names = None
        
        # 算法映射
        self.algorithms = {
            '1': ('随机森林', RandomForestPredictor),
            '2': ('遗传算法BP神经网络', GeneticBPPredictor),
            '3': ('CNN回归', CNNRegressor),
            '4': ('PSO优化BP神经网络', PSOBPPredictor)
        }
    
    def print_banner(self):
        """打印程序横幅"""
        print("\n" + "="*60)
        print("          智能边坡稳定性预测系统 - 命令行版本")
        print("="*60)
        print("本系统可以预测边坡的粘聚力和内摩擦角")
        print("="*60)
    
    def select_algorithm(self):
        """第一步：选择算法模式"""
        print("\n第一步：选择算法模式")
        print("-" * 40)
        
        for key, (name, _) in self.algorithms.items():
            print(f"{key}. {name}")
        
        while True:
            try:
                choice = input("\n请选择算法 (1-4): ").strip()
                if choice in self.algorithms:
                    algorithm_name, algorithm_class = self.algorithms[choice]
                    print(f"✓ 已选择: {algorithm_name}")
                    return algorithm_class
                else:
                    print("❌ 无效选择，请输入1-4之间的数字")
            except KeyboardInterrupt:
                print("\n\n程序已退出")
                sys.exit(0)
    
    def select_data_file(self):
        """第二步：选择训练数据文件"""
        print("\n第二步：选择训练数据文件")
        print("-" * 40)
        
        # 检查默认路径
        if self.default_data_path.exists():
            print(f"默认数据文件路径: {self.default_data_path}")
            print("✓ 默认文件存在")
            
            use_default = input("是否使用默认文件? (y/n): ").strip().lower()
            if use_default in ['y', 'yes', '是', '']:
                return str(self.default_data_path)
        
        # 用户输入自定义路径
        while True:
            try:
                custom_path = input("请输入数据文件路径 (Excel格式): ").strip()
                if not custom_path:
                    print("❌ 路径不能为空")
                    continue
                
                path = Path(custom_path)
                if not path.exists():
                    print(f"❌ 文件不存在: {path}")
                    continue
                
                if not path.suffix.lower() in ['.xlsx', '.xls']:
                    print("❌ 请选择Excel文件 (.xlsx 或 .xls)")
                    continue
                
                print(f"✓ 文件路径有效: {path}")
                return str(path)
                
            except KeyboardInterrupt:
                print("\n\n程序已退出")
                sys.exit(0)
    
    def train_model(self, algorithm_class, data_path):
        """第三步：训练模型"""
        print("\n第三步：训练模型")
        print("-" * 40)
        
        try:
            # 加载数据
            print("1. 加载数据...")
            loader = SlopeDataLoader(data_path)
            features, targets = loader.extract_features_targets()
            self.feature_names = loader.get_feature_names()
            self.target_names = loader.get_target_names()
            
            print(f"✓ 数据加载成功: {features.shape[0]} 个样本, {features.shape[1]} 个特征")
            print(f"特征: {self.feature_names}")
            print(f"目标: {self.target_names}")
            
            # 数据预处理
            print("\n2. 数据预处理...")
            self.preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
            X_train, X_test, y_train, y_test = self.preprocessor.process_data(
                features, targets, clean=True, split=True, scale=True,
                feature_names=self.feature_names, target_names=self.target_names
            )
            print(f"✓ 训练集: {X_train.shape}, 测试集: {X_test.shape}")
            
            # 训练模型
            print("\n3. 训练模型...")
            if algorithm_class == RandomForestPredictor:
                self.model = algorithm_class(n_estimators=100)
            elif algorithm_class == CNNRegressor:
                self.model = algorithm_class(input_dim=X_train.shape[1], epochs=50)
            else:
                self.model = algorithm_class()
            
            self.model.train(X_train, y_train, tune_params=False)
            print("✓ 模型训练完成")
            
            # 模型评估
            print("\n4. 模型评估...")
            metrics, y_pred = self.model.evaluate(X_test, y_test)
            print("评估结果:")
            if isinstance(metrics, dict) and 'overall' in metrics:
                for key, value in metrics['overall'].items():
                    print(f"  {key.upper()}: {value:.4f}")
            else:
                for key, value in metrics.items():
                    print(f"  {key.upper()}: {value:.4f}")
            
            print("✓ 模型训练和评估完成")
            return True
            
        except Exception as e:
            print(f"❌ 模型训练失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_user_input(self):
        """第四步：获取用户输入"""
        print("\n第四步：输入待预测数据")
        print("-" * 40)
        print("请输入以下6个参数:")
        
        input_data = {}
        
        # 定义输入参数（6个输入特征）
        input_params = [
            ('单轴抗压强度（MPa）', '单轴抗压强度'),
            ('粘聚力', '粘聚力'),
            ('内摩擦（°）角', '内摩擦角'),
            ('边坡高度（m）', '边坡高度'),
            ('CSMR值', 'CSMR值'),
            ('GSI', 'GSI')
        ]
        
        for param_name, display_name in input_params:
            while True:
                try:
                    value = input(f"{display_name} ({param_name}): ").strip()
                    if not value:
                        print("❌ 输入不能为空")
                        continue
                    
                    float_value = float(value)
                    input_data[param_name] = float_value
                    break
                    
                except ValueError:
                    print("❌ 请输入有效的数字")
                except KeyboardInterrupt:
                    print("\n\n程序已退出")
                    sys.exit(0)
        
        return input_data
    
    def predict(self, input_data):
        """第五步：进行预测"""
        print("\n第五步：预测结果")
        print("-" * 40)
        
        try:
            # 构建输入特征向量
            input_features = []
            for param_name, _ in [
                ('单轴抗压强度（MPa）', '单轴抗压强度'),
                ('粘聚力', '粘聚力'),
                ('内摩擦（°）角', '内摩擦角'),
                ('边坡高度（m）', '边坡高度'),
                ('CSMR值', 'CSMR值'),
                ('GSI', 'GSI')
            ]:
                input_features.append(input_data[param_name])
            
            # 转换为numpy数组
            input_array = np.array(input_features, dtype=np.float32).reshape(1, -1)
            
            # 使用预处理器进行标准化
            scaled_input = self.preprocessor.feature_scaler.transform(input_array)
            
            # 进行预测
            prediction = self.model.predict_single(scaled_input[0])
            
            # 反标准化得到真实值
            prediction_original = self.preprocessor.inverse_transform_targets(
                prediction.reshape(1, -1)
            )[0]
            
            # 显示结果
            print("输入参数:")
            for param_name, value in input_data.items():
                print(f"  {param_name}: {value}")
            
            print("\n预测结果:")
            for i, target_name in enumerate(self.target_names):
                print(f"  {target_name}: {prediction_original[i]:.4f}")
            
            # 特别显示预测结果
            if len(prediction_original) >= 2:
                print(f"\n预测结果:")
                print(f"  粘聚力(KPa): {prediction_original[0]:.4f}")
                print(f"  内摩擦角(°): {prediction_original[1]:.4f}")
            
            return prediction_original
            
        except Exception as e:
            print(f"❌ 预测失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run(self):
        """运行主程序"""
        self.print_banner()
        
        try:
            # 第一步：选择算法
            algorithm_class = self.select_algorithm()
            
            # 第二步：选择数据文件
            data_path = self.select_data_file()
            
            # 第三步：训练模型
            if not self.train_model(algorithm_class, data_path):
                print("❌ 模型训练失败，程序退出")
                return
            
            # 第四步和第五步：循环预测
            while True:
                print("\n" + "="*60)
                print("开始新的预测")
                print("="*60)
                
                # 获取用户输入
                input_data = self.get_user_input()
                
                # 进行预测
                result = self.predict(input_data)
                
                if result is not None:
                    print("\n✓ 预测完成！")
                
                # 询问是否继续
                continue_prediction = input("\n是否继续预测? (y/n): ").strip().lower()
                if continue_prediction not in ['y', 'yes', '是']:
                    break
            
            print("\n感谢使用智能边坡稳定性预测系统！")
            
        except KeyboardInterrupt:
            print("\n\n程序已退出")
        except Exception as e:
            print(f"\n程序运行出错: {e}")
            import traceback
            traceback.print_exc()


def main():
    """主函数"""
    # 检查必要的依赖
    try:
        import numpy as np
        import pandas as pd
        import sklearn
        print("✓ 所有依赖库检查通过")
    except ImportError as e:
        print(f"❌ 缺少必要的依赖库: {e}")
        print("请运行: pip install -r requirements.txt 安装依赖")
        return
    
    # 运行命令行界面
    cli = SlopePredictionCLI()
    cli.run()


if __name__ == "__main__":
    main()
