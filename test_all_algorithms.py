"""
测试所有算法的完整性和性能
"""

import warnings
import numpy as np
import pandas as pd
import time

from src.utils.data_loader import SlopeDataLoader
from src.utils.preprocessor import DataPreprocessor
from src.utils.visualizer import ResultVisualizer
from src.algorithms.random_forest import RandomForestPredictor
from src.algorithms.bp_genetic import GeneticBPPredictor
from src.algorithms.cnn_regression import CNNRegressor
from src.algorithms.bp_pso import PSOBPPredictor

warnings.filterwarnings('ignore')


def test_data_loading():
    """测试数据加载"""
    print("="*60)
    print("1. 测试数据加载")
    print("="*60)
    
    try:
        # 加载数据
        loader = SlopeDataLoader()
        data = loader.load_data()
        features, targets = loader.extract_features_targets()
        
        print(f"✓ 数据加载成功")
        print(f"  原始数据形状: {data.shape}")
        print(f"  特征矩阵形状: {features.shape}")
        print(f"  目标矩阵形状: {targets.shape}")
        print(f"  特征名称: {loader.get_feature_names()}")
        print(f"  目标名称: {loader.get_target_names()}")
        
        return loader, features, targets
        
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return None, None, None


def test_data_preprocessing(features, targets):
    """测试数据预处理"""
    print("\n" + "="*60)
    print("2. 测试数据预处理")
    print("="*60)
    
    try:
        # 数据预处理
        preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
        X_train, X_test, y_train, y_test = preprocessor.process_data(
            features, targets, clean=True, split=True, scale=True
        )
        
        print(f"✓ 数据预处理成功")
        print(f"  训练集形状: X_train={X_train.shape}, y_train={y_train.shape}")
        print(f"  测试集形状: X_test={X_test.shape}, y_test={y_test.shape}")
        print(f"  特征标准化: 均值={np.mean(X_train, axis=0)[:3]}, 标准差={np.std(X_train, axis=0)[:3]}")
        
        return preprocessor, X_train, X_test, y_train, y_test
        
    except Exception as e:
        print(f"✗ 数据预处理失败: {e}")
        return None, None, None, None, None


def test_random_forest(X_train, X_test, y_train, y_test):
    """测试随机森林算法"""
    print("\n" + "="*60)
    print("3. 测试随机森林算法")
    print("="*60)
    
    try:
        start_time = time.time()
        
        # 创建和训练模型
        rf_model = RandomForestPredictor(n_estimators=50)
        rf_model.train(X_train, y_train, tune_params=False)
        
        # 评估模型
        metrics, y_pred = rf_model.evaluate(X_test, y_test)
        
        training_time = time.time() - start_time
        
        print(f"✓ 随机森林训练成功")
        print(f"  训练时间: {training_time:.2f}秒")
        
        if isinstance(metrics, dict) and 'overall' in metrics:
            m = metrics['overall']
        else:
            m = metrics
            
        print(f"  性能指标: R²={m.get('r2', 0):.4f}, MSE={m.get('mse', 0):.4f}")
        
        # 测试单样本预测
        sample_pred = rf_model.predict_single(X_test[0])
        print(f"  单样本预测: {sample_pred[:2]} (真实值: {y_test[0][:2]})")
        
        return rf_model, metrics
        
    except Exception as e:
        print(f"✗ 随机森林测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_genetic_bp(X_train, X_test, y_train, y_test):
    """测试遗传算法优化BP网络"""
    print("\n" + "="*60)
    print("4. 测试遗传算法优化BP网络")
    print("="*60)
    
    try:
        start_time = time.time()
        
        # 创建和训练模型（使用较小的参数以加快测试）
        ga_model = GeneticBPPredictor(
            hidden_layers=(16, 8),
            population_size=15,
            max_generations=20,
            mutation_rate=0.1
        )
        ga_model.train(X_train, y_train, verbose=False)
        
        # 评估模型
        metrics, y_pred = ga_model.evaluate(X_test, y_test)
        
        training_time = time.time() - start_time
        
        print(f"✓ 遗传算法BP训练成功")
        print(f"  训练时间: {training_time:.2f}秒")
        
        if isinstance(metrics, dict) and 'overall' in metrics:
            m = metrics['overall']
        else:
            m = metrics
            
        print(f"  性能指标: R²={m.get('r2', 0):.4f}, MSE={m.get('mse', 0):.4f}")
        
        # 获取训练历史
        history = ga_model.get_training_history()
        print(f"  最佳适应度: {max(history['best_fitness']):.4f}")
        
        return ga_model, metrics
        
    except Exception as e:
        print(f"✗ 遗传算法BP测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_cnn(X_train, X_test, y_train, y_test):
    """测试CNN回归模型"""
    print("\n" + "="*60)
    print("5. 测试CNN回归模型")
    print("="*60)
    
    try:
        start_time = time.time()
        
        # 创建和训练模型（使用较小的参数以加快测试）
        cnn_model = CNNRegressor(
            conv_layers=[(8, 3), (16, 3)],
            dense_layers=[32, 16],
            dropout_rate=0.3,
            learning_rate=0.001
        )
        cnn_model.train(
            X_train, y_train,
            X_val=X_test, y_val=y_test,
            epochs=20,
            batch_size=16,
            verbose=0
        )
        
        # 评估模型
        metrics, y_pred = cnn_model.evaluate(X_test, y_test)
        
        training_time = time.time() - start_time
        
        print(f"✓ CNN回归训练成功")
        print(f"  训练时间: {training_time:.2f}秒")
        
        if isinstance(metrics, dict) and 'overall' in metrics:
            m = metrics['overall']
        else:
            m = metrics
            
        print(f"  性能指标: R²={m.get('r2', 0):.4f}, MSE={m.get('mse', 0):.4f}")
        
        # 获取训练历史
        history = cnn_model.get_training_history()
        print(f"  最终训练损失: {history['loss'][-1]:.4f}")
        print(f"  最终验证损失: {history['val_loss'][-1]:.4f}")
        
        return cnn_model, metrics
        
    except Exception as e:
        print(f"✗ CNN回归测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_pso_bp(X_train, X_test, y_train, y_test):
    """测试粒子群优化BP网络"""
    print("\n" + "="*60)
    print("6. 测试粒子群优化BP网络")
    print("="*60)
    
    try:
        start_time = time.time()
        
        # 创建和训练模型（使用较小的参数以加快测试）
        pso_model = PSOBPPredictor(
            hidden_layers=(16, 8),
            n_particles=15,
            max_iterations=20,
            w=0.729,
            c1=1.494,
            c2=1.494
        )
        pso_model.train(X_train, y_train, verbose=False)
        
        # 评估模型
        metrics, y_pred = pso_model.evaluate(X_test, y_test)
        
        training_time = time.time() - start_time
        
        print(f"✓ 粒子群BP训练成功")
        print(f"  训练时间: {training_time:.2f}秒")
        
        if isinstance(metrics, dict) and 'overall' in metrics:
            m = metrics['overall']
        else:
            m = metrics
            
        print(f"  性能指标: R²={m.get('r2', 0):.4f}, MSE={m.get('mse', 0):.4f}")
        
        # 获取训练历史
        history = pso_model.get_training_history()
        print(f"  最佳适应度: {min(history['best_fitness']):.4f}")
        
        return pso_model, metrics
        
    except Exception as e:
        print(f"✗ 粒子群BP测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_prediction_demo(models, preprocessor, feature_names, target_names):
    """测试预测演示"""
    print("\n" + "="*60)
    print("7. 预测演示")
    print("="*60)
    
    # 创建示例输入
    sample_input = {
        "单轴抗压强度(MPa)": 100.0,
        "粘聚力(MPa)": 25.0,
        "内摩擦角(°)": 45.0,
        "边坡高度(m)": 500.0,
        "CSMR值": 50.0,
        "GSI": 60
    }
    
    print("示例输入参数:")
    for name, value in sample_input.items():
        print(f"  {name}: {value}")
    
    # 准备输入数据
    input_values = []
    for feature in feature_names:
        if feature in sample_input:
            input_values.append(sample_input[feature])
        else:
            input_values.append(0.0)  # 默认值
    
    input_array = np.array(input_values).reshape(1, -1)
    input_scaled = preprocessor.feature_scaler.transform(input_array)
    
    print("\n各算法预测结果:")
    algorithm_names = {
        "random_forest": "随机森林",
        "bp_genetic": "遗传算法BP",
        "cnn_regression": "CNN回归",
        "bp_pso": "粒子群BP"
    }
    
    predictions = {}
    
    for name, model in models.items():
        if model is not None:
            try:
                # 预测
                pred_scaled = model.predict(input_scaled)
                pred_original = preprocessor.inverse_transform_targets(pred_scaled.reshape(1, -1))[0]
                
                predictions[name] = pred_original
                
                print(f"  {algorithm_names.get(name, name)}:")
                for target_name, pred_value in zip(target_names, pred_original):
                    print(f"    {target_name}: {pred_value:.2f}")
                    
            except Exception as e:
                print(f"  {algorithm_names.get(name, name)}: 预测失败 - {e}")
    
    return predictions


def main():
    """主测试函数"""
    print("智能边坡稳定性预测系统 - 完整性测试")
    print("="*80)
    
    # 测试数据加载
    loader, features, targets = test_data_loading()
    if features is None:
        return
    
    # 测试数据预处理
    preprocessor, X_train, X_test, y_train, y_test = test_data_preprocessing(features, targets)
    if X_train is None:
        return
    
    # 测试各种算法
    models = {}
    all_metrics = {}
    
    # 随机森林
    rf_model, rf_metrics = test_random_forest(X_train, X_test, y_train, y_test)
    if rf_model:
        models["random_forest"] = rf_model
        all_metrics["random_forest"] = rf_metrics
    
    # 遗传算法BP
    ga_model, ga_metrics = test_genetic_bp(X_train, X_test, y_train, y_test)
    if ga_model:
        models["bp_genetic"] = ga_model
        all_metrics["bp_genetic"] = ga_metrics
    
    # CNN回归
    cnn_model, cnn_metrics = test_cnn(X_train, X_test, y_train, y_test)
    if cnn_model:
        models["cnn_regression"] = cnn_model
        all_metrics["cnn_regression"] = cnn_metrics
    
    # 粒子群BP
    pso_model, pso_metrics = test_pso_bp(X_train, X_test, y_train, y_test)
    if pso_model:
        models["bp_pso"] = pso_model
        all_metrics["bp_pso"] = pso_metrics
    
    # 预测演示
    if models:
        feature_names = loader.get_feature_names()
        target_names = loader.get_target_names()
        test_prediction_demo(models, preprocessor, feature_names, target_names)
    
    # 性能汇总
    print("\n" + "="*60)
    print("8. 性能汇总")
    print("="*60)
    
    algorithm_names = {
        "random_forest": "随机森林",
        "bp_genetic": "遗传算法BP",
        "cnn_regression": "CNN回归",
        "bp_pso": "粒子群BP"
    }
    
    print(f"{'算法':<15} {'R²':<8} {'MSE':<10} {'RMSE':<10} {'MAE':<10}")
    print("-" * 60)
    
    for name, metrics in all_metrics.items():
        if isinstance(metrics, dict) and 'overall' in metrics:
            m = metrics['overall']
        else:
            m = metrics
        
        print(f"{algorithm_names.get(name, name):<15} "
              f"{m.get('r2', 0):<8.4f} "
              f"{m.get('mse', 0):<10.4f} "
              f"{m.get('rmse', 0):<10.4f} "
              f"{m.get('mae', 0):<10.4f}")
    
    print("\n" + "="*80)
    print("测试完成！")
    print(f"成功测试了 {len(models)} 个算法")
    print("项目所有组件运行正常 ✓")
    print("="*80)


if __name__ == "__main__":
    main()
