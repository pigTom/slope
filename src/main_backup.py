"""
智能边坡稳定性预测系统主程序入口
"""

import sys
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    # 导入GUI主窗口
    from src.gui.main_window import SlopePredictionApp
    
    def main():
        """主函数"""
        print("启动智能边坡稳定性预测系统...")
        
        # 检查必要的依赖
        try:
            import numpy
            import pandas
            import sklearn
            import tensorflow
            import matplotlib
            import ttkbootstrap
            print("✓ 所有依赖库检查通过")
        except ImportError as e:
            print(f"✗ 缺少必要的依赖库: {e}")
            print("请运行: pip install -r requirements.txt 安装依赖")
            return
        
        # 检查数据文件
        data_path = project_root / "data" / "slope_data.xlsx"
        if not data_path.exists():
            print(f"⚠ 警告: 数据文件不存在 {data_path}")
            print("请确保slope_data.xlsx文件位于data目录中")
        else:
            print(f"✓ 数据文件检查通过: {data_path}")
        
        try:
            # 创建并运行应用
            app = SlopePredictionApp()
            print("✓ GUI界面初始化完成")
            print("启动应用界面...")
            app.run()
        except Exception as e:
            print(f"✗ 应用启动失败: {e}")
            import traceback
            traceback.print_exc()
    
    if __name__ == "__main__":
        main()

except ImportError as e:
    print(f"导入GUI模块失败: {e}")
    print("可能的解决方案:")
    print("1. 检查是否安装了ttkbootstrap: pip install ttkbootstrap")
    print("2. 检查项目结构是否完整")
    print("3. 尝试命令行模式")
    
    # 提供命令行备选方案
    def run_cli_demo():
        """命令行演示模式"""
        print("\n" + "="*50)
        print("命令行演示模式")
        print("="*50)
        
        try:
            # 导入必要的模块
            from src.utils.data_loader import SlopeDataLoader
            from src.utils.preprocessor import DataPreprocessor
            from src.algorithms.random_forest import RandomForestPredictor
            
            print("1. 加载数据...")
            data_path = project_root / "data" / "slope_data.xlsx"
            if not data_path.exists():
                print(f"错误: 数据文件不存在 {data_path}")
                return
            
            loader = SlopeDataLoader(data_path)
            features, targets = loader.extract_features_targets()
            feature_names = loader.get_feature_names()
            target_names = loader.get_target_names()
            
            print(f"✓ 数据加载成功: {features.shape[0]} 个样本, {features.shape[1]} 个特征")
            print(f"特征: {feature_names}")
            print(f"目标: {target_names}")
            
            print("\n2. 数据预处理...")
            preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
            X_train, X_test, y_train, y_test = preprocessor.process_data(
                features, targets, clean=True, split=True, scale=True
            )
            print(f"✓ 训练集: {X_train.shape}, 测试集: {X_test.shape}")
            
            print("\n3. 训练随机森林模型...")
            rf_model = RandomForestPredictor(n_estimators=50)
            rf_model.train(X_train, y_train, tune_params=False)
            print("✓ 模型训练完成")
            
            print("\n4. 模型评估...")
            metrics, y_pred = rf_model.evaluate(X_test, y_test)
            print("评估结果:")
            if isinstance(metrics, dict) and 'overall' in metrics:
                for key, value in metrics['overall'].items():
                    print(f"  {key.upper()}: {value:.4f}")
            else:
                for key, value in metrics.items():
                    print(f"  {key.upper()}: {value:.4f}")
            
            print("\n5. 单样本预测演示...")
            # 使用测试集中的第一个样本
            sample_features = X_test[0]
            prediction = rf_model.predict_single(sample_features)
            actual = y_test[0]
            
            # 反标准化以显示真实值
            sample_original = preprocessor.inverse_transform_features(sample_features.reshape(1, -1))[0]
            prediction_original = preprocessor.inverse_transform_targets(prediction.reshape(1, -1))[0]
            actual_original = preprocessor.inverse_transform_targets(actual.reshape(1, -1))[0]
            
            print("输入特征:")
            for name, value in zip(feature_names, sample_original):
                print(f"  {name}: {value:.2f}")
            
            print("预测结果:")
            for name, pred, real in zip(target_names, prediction_original, actual_original):
                print(f"  {name}: 预测={pred:.2f}, 实际={real:.2f}")
            
            print("\n演示完成！")
            print("要使用完整的GUI界面，请安装ttkbootstrap:")
            print("pip install ttkbootstrap")
            
        except Exception as e:
            print(f"命令行演示失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 询问是否运行命令行演示
    try:
        choice = input("\n是否运行命令行演示? (y/n): ").lower().strip()
        if choice in ['y', 'yes', '是']:
            run_cli_demo()
    except KeyboardInterrupt:
        print("\n用户取消操作")
    except:
        pass
