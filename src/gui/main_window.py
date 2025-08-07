"""
主窗口GUI实现
基于tkinter和ttkbootstrap的现代化界面
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import ttkbootstrap as ttkb
from ttkbootstrap.constants import *
import numpy as np
import pandas as pd
import threading
import sys
import os
from pathlib import Path

# 添加项目路径到sys.path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.utils.data_loader import SlopeDataLoader
from src.utils.preprocessor import DataPreprocessor
from src.utils.visualizer import ResultVisualizer
from src.algorithms.random_forest import RandomForestPredictor
from src.algorithms.bp_genetic import GeneticBPPredictor
from src.algorithms.cnn_regression import CNNRegressor
from src.algorithms.bp_pso import PSOBPPredictor


class SlopePredictionApp:
    """边坡稳定性预测应用主窗口"""
    
    def __init__(self):
        """初始化应用"""
        # 创建主窗口
        self.root = ttkb.Window(themename="cosmo")
        self.root.title("智能边坡稳定性预测系统")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # 设置窗口图标（如果有的话）
        try:
            # 这里可以设置应用图标
            pass
        except:
            pass
        
        # 初始化数据
        self.data_loader = None
        self.preprocessor = None
        self.visualizer = None
        self.current_algorithm = None
        self.models = {}
        self.results = {}
        
        # 数据存储
        self.raw_data = None
        self.features = None
        self.targets = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # 特征和目标名称
        self.feature_names = []
        self.target_names = []
        
        # 创建界面
        self.setup_ui()
        
        # 初始化状态
        self.update_ui_state()
    
    def setup_ui(self):
        """设置用户界面"""
        # 创建主框架
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # 创建标题
        title_label = ttk.Label(
            self.main_frame,
            text="智能边坡稳定性预测系统",
            font=("Arial", 20, "bold"),
            bootstyle="primary"
        )
        title_label.pack(pady=(0, 20))
        
        # 创建notebook（选项卡）
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=BOTH, expand=True)
        
        # 创建选项卡
        self.create_data_tab()
        self.create_algorithm_tab()
        self.create_prediction_tab()
        self.create_results_tab()
        
        # 创建状态栏
        self.create_status_bar()
    
    def create_data_tab(self):
        """创建数据管理选项卡"""
        data_frame = ttk.Frame(self.notebook)
        self.notebook.add(data_frame, text="数据管理")
        
        # 数据加载区域
        load_frame = ttkb.LabelFrame(data_frame, text="数据加载", bootstyle="primary")
        load_frame.pack(fill=X, padx=10, pady=10)
        
        # 数据文件路径
        path_frame = ttk.Frame(load_frame)
        path_frame.pack(fill=X, padx=10, pady=10)
        
        ttk.Label(path_frame, text="数据文件:").pack(side=LEFT)
        self.data_path_var = tk.StringVar(value="data/slope_data.xlsx")
        self.data_path_entry = ttk.Entry(path_frame, textvariable=self.data_path_var, width=50)
        self.data_path_entry.pack(side=LEFT, padx=(10, 5))
        
        ttk.Button(path_frame, text="浏览", command=self.browse_data_file, bootstyle="outline").pack(side=LEFT, padx=5)
        ttk.Button(path_frame, text="加载数据", command=self.load_data, bootstyle="success").pack(side=LEFT, padx=5)
        
        # 数据预览区域
        preview_frame = ttkb.LabelFrame(data_frame, text="数据预览", bootstyle="info")
        preview_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # 创建表格
        self.data_tree = ttk.Treeview(preview_frame)
        self.data_tree.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # 添加滚动条
        data_scrollbar = ttk.Scrollbar(preview_frame, orient=VERTICAL, command=self.data_tree.yview)
        data_scrollbar.pack(side=RIGHT, fill=Y)
        self.data_tree.configure(yscrollcommand=data_scrollbar.set)
        
        # 数据信息区域
        info_frame = ttkb.LabelFrame(data_frame, text="数据信息", bootstyle="secondary")
        info_frame.pack(fill=X, padx=10, pady=10)
        
        self.data_info_text = tk.Text(info_frame, height=8, wrap=tk.WORD)
        self.data_info_text.pack(fill=X, padx=10, pady=10)
        
        info_scrollbar = ttk.Scrollbar(info_frame, orient=VERTICAL, command=self.data_info_text.yview)
        info_scrollbar.pack(side=RIGHT, fill=Y)
        self.data_info_text.configure(yscrollcommand=info_scrollbar.set)
    
    def create_algorithm_tab(self):
        """创建算法选择选项卡"""
        algo_frame = ttk.Frame(self.notebook)
        self.notebook.add(algo_frame, text="算法选择")
        
        # 算法选择区域
        selection_frame = ttkb.LabelFrame(algo_frame, text="选择算法", bootstyle="primary")
        selection_frame.pack(fill=X, padx=10, pady=10)
        
        # 算法列表
        algorithms = [
            ("random_forest", "随机森林回归"),
            ("bp_genetic", "遗传算法优化BP神经网络"),
            ("cnn_regression", "卷积神经网络回归"),
            ("bp_pso", "粒子群优化BP神经网络")
        ]
        
        self.algorithm_var = tk.StringVar(value="random_forest")
        
        for i, (value, text) in enumerate(algorithms):
            ttk.Radiobutton(
                selection_frame,
                text=text,
                variable=self.algorithm_var,
                value=value,
                command=self.on_algorithm_changed,
                bootstyle="primary"
            ).pack(anchor=W, padx=20, pady=5)
        
        # 参数配置区域
        config_frame = ttkb.LabelFrame(algo_frame, text="参数配置", bootstyle="info")
        config_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # 创建不同算法的参数界面
        self.param_frames = {}
        self.param_vars = {}
        
        self.create_algorithm_params(config_frame)
        
        # 训练按钮
        train_frame = ttk.Frame(algo_frame)
        train_frame.pack(fill=X, padx=10, pady=10)
        
        self.train_button = ttk.Button(
            train_frame,
            text="开始训练",
            command=self.start_training,
            bootstyle="success",
            width=20
        )
        self.train_button.pack(side=LEFT, padx=10)
        
        self.stop_button = ttk.Button(
            train_frame,
            text="停止训练",
            command=self.stop_training,
            bootstyle="danger",
            width=20,
            state=DISABLED
        )
        self.stop_button.pack(side=LEFT, padx=10)
        
        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            train_frame,
            variable=self.progress_var,
            mode='indeterminate',
            bootstyle="success"
        )
        self.progress_bar.pack(side=LEFT, fill=X, expand=True, padx=10)
    
    def create_prediction_tab(self):
        """创建预测选项卡"""
        pred_frame = ttk.Frame(self.notebook)
        self.notebook.add(pred_frame, text="智能预测")
        
        # 输入区域
        input_frame = ttkb.LabelFrame(pred_frame, text="输入参数", bootstyle="primary")
        input_frame.pack(fill=X, padx=10, pady=10)
        
        # 创建输入字段
        self.input_vars = {}
        self.input_entries = {}
        
        # 特征输入网格
        input_grid = ttk.Frame(input_frame)
        input_grid.pack(fill=X, padx=10, pady=10)
        
        # 预定义特征名称
        default_features = [
            "单轴抗压强度(MPa)",
            "岩石粘聚力(MPa)",
            "岩石内摩擦角(°)",
            "边坡高度(m)",
            "CSMR值",
            "GSI"
        ]
        
        for i, feature in enumerate(default_features):
            row = i // 2
            col = (i % 2) * 2
            
            ttk.Label(input_grid, text=f"{feature}:").grid(row=row, column=col, sticky=W, padx=5, pady=5)
            
            var = tk.DoubleVar()
            entry = ttk.Entry(input_grid, textvariable=var, width=15)
            entry.grid(row=row, column=col+1, padx=5, pady=5)
            
            self.input_vars[feature] = var
            self.input_entries[feature] = entry
        
        # 预测按钮
        predict_button_frame = ttk.Frame(input_frame)
        predict_button_frame.pack(fill=X, padx=10, pady=10)
        
        self.predict_button = ttk.Button(
            predict_button_frame,
            text="开始预测",
            command=self.make_prediction,
            bootstyle="primary",
            width=20
        )
        self.predict_button.pack()
        
        # 结果显示区域
        result_frame = ttkb.LabelFrame(pred_frame, text="预测结果", bootstyle="success")
        result_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # 结果表格
        self.result_tree = ttk.Treeview(result_frame, columns=("算法", "岩体粘聚力(KPa)", "岩体内摩擦角(°)"), show="headings")
        self.result_tree.heading("算法", text="算法")
        self.result_tree.heading("岩体粘聚力(KPa)", text="岩体粘聚力(KPa)")
        self.result_tree.heading("岩体内摩擦角(°)", text="岩体内摩擦角(°)")
        
        self.result_tree.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        result_scrollbar = ttk.Scrollbar(result_frame, orient=VERTICAL, command=self.result_tree.yview)
        result_scrollbar.pack(side=RIGHT, fill=Y)
        self.result_tree.configure(yscrollcommand=result_scrollbar.set)
    
    def create_results_tab(self):
        """创建结果分析选项卡"""
        results_frame = ttk.Frame(self.notebook)
        self.notebook.add(results_frame, text="结果分析")
        
        # 模型性能区域
        performance_frame = ttkb.LabelFrame(results_frame, text="模型性能", bootstyle="primary")
        performance_frame.pack(fill=X, padx=10, pady=10)
        
        # 性能表格
        self.performance_tree = ttk.Treeview(
            performance_frame,
            columns=("算法", "R²", "MSE", "RMSE", "MAE"),
            show="headings",
            height=8
        )
        
        for col in ["算法", "R²", "MSE", "RMSE", "MAE"]:
            self.performance_tree.heading(col, text=col)
            self.performance_tree.column(col, width=100)
        
        self.performance_tree.pack(fill=X, padx=10, pady=10)
        
        # 可视化按钮
        viz_frame = ttk.Frame(performance_frame)
        viz_frame.pack(fill=X, padx=10, pady=10)
        
        ttk.Button(viz_frame, text="显示训练历史", command=self.show_training_history, bootstyle="info").pack(side=LEFT, padx=5)
        ttk.Button(viz_frame, text="显示预测对比", command=self.show_prediction_comparison, bootstyle="info").pack(side=LEFT, padx=5)
        ttk.Button(viz_frame, text="显示特征重要性", command=self.show_feature_importance, bootstyle="info").pack(side=LEFT, padx=5)
        ttk.Button(viz_frame, text="模型对比", command=self.show_model_comparison, bootstyle="info").pack(side=LEFT, padx=5)
        
        # 详细结果显示
        detail_frame = ttkb.LabelFrame(results_frame, text="详细结果", bootstyle="secondary")
        detail_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        self.detail_text = tk.Text(detail_frame, wrap=tk.WORD)
        self.detail_text.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        detail_scrollbar = ttk.Scrollbar(detail_frame, orient=VERTICAL, command=self.detail_text.yview)
        detail_scrollbar.pack(side=RIGHT, fill=Y)
        self.detail_text.configure(yscrollcommand=detail_scrollbar.set)
    
    def create_algorithm_params(self, parent):
        """创建算法参数配置界面"""
        # 随机森林参数
        rf_frame = ttk.Frame(parent)
        self.param_frames["random_forest"] = rf_frame
        
        rf_params = {}
        
        # n_estimators
        ttk.Label(rf_frame, text="树的数量:").grid(row=0, column=0, sticky=W, padx=5, pady=5)
        rf_params["n_estimators"] = tk.IntVar(value=100)
        ttk.Entry(rf_frame, textvariable=rf_params["n_estimators"], width=10).grid(row=0, column=1, padx=5, pady=5)
        
        # max_depth
        ttk.Label(rf_frame, text="最大深度:").grid(row=0, column=2, sticky=W, padx=5, pady=5)
        rf_params["max_depth"] = tk.IntVar(value=20)
        ttk.Entry(rf_frame, textvariable=rf_params["max_depth"], width=10).grid(row=0, column=3, padx=5, pady=5)
        
        self.param_vars["random_forest"] = rf_params
        
        # 遗传算法BP参数
        ga_frame = ttk.Frame(parent)
        self.param_frames["bp_genetic"] = ga_frame
        
        ga_params = {}
        
        ttk.Label(ga_frame, text="种群大小:").grid(row=0, column=0, sticky=W, padx=5, pady=5)
        ga_params["population_size"] = tk.IntVar(value=30)
        ttk.Entry(ga_frame, textvariable=ga_params["population_size"], width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(ga_frame, text="最大代数:").grid(row=0, column=2, sticky=W, padx=5, pady=5)
        ga_params["max_generations"] = tk.IntVar(value=50)
        ttk.Entry(ga_frame, textvariable=ga_params["max_generations"], width=10).grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Label(ga_frame, text="变异率:").grid(row=1, column=0, sticky=W, padx=5, pady=5)
        ga_params["mutation_rate"] = tk.DoubleVar(value=0.1)
        ttk.Entry(ga_frame, textvariable=ga_params["mutation_rate"], width=10).grid(row=1, column=1, padx=5, pady=5)
        
        self.param_vars["bp_genetic"] = ga_params
        
        # CNN参数
        cnn_frame = ttk.Frame(parent)
        self.param_frames["cnn_regression"] = cnn_frame
        
        cnn_params = {}
        
        ttk.Label(cnn_frame, text="训练轮数:").grid(row=0, column=0, sticky=W, padx=5, pady=5)
        cnn_params["epochs"] = tk.IntVar(value=50)
        ttk.Entry(cnn_frame, textvariable=cnn_params["epochs"], width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(cnn_frame, text="批大小:").grid(row=0, column=2, sticky=W, padx=5, pady=5)
        cnn_params["batch_size"] = tk.IntVar(value=16)
        ttk.Entry(cnn_frame, textvariable=cnn_params["batch_size"], width=10).grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Label(cnn_frame, text="学习率:").grid(row=1, column=0, sticky=W, padx=5, pady=5)
        cnn_params["learning_rate"] = tk.DoubleVar(value=0.001)
        ttk.Entry(cnn_frame, textvariable=cnn_params["learning_rate"], width=10).grid(row=1, column=1, padx=5, pady=5)
        
        self.param_vars["cnn_regression"] = cnn_params
        
        # 粒子群BP参数
        pso_frame = ttk.Frame(parent)
        self.param_frames["bp_pso"] = pso_frame
        
        pso_params = {}
        
        ttk.Label(pso_frame, text="粒子数量:").grid(row=0, column=0, sticky=W, padx=5, pady=5)
        pso_params["n_particles"] = tk.IntVar(value=30)
        ttk.Entry(pso_frame, textvariable=pso_params["n_particles"], width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(pso_frame, text="最大迭代数:").grid(row=0, column=2, sticky=W, padx=5, pady=5)
        pso_params["max_iterations"] = tk.IntVar(value=50)
        ttk.Entry(pso_frame, textvariable=pso_params["max_iterations"], width=10).grid(row=0, column=3, padx=5, pady=5)
        
        self.param_vars["bp_pso"] = pso_params
        
        # 默认显示随机森林参数
        self.show_algorithm_params("random_forest")
    
    def create_status_bar(self):
        """创建状态栏"""
        self.status_frame = ttk.Frame(self.root)
        self.status_frame.pack(fill=X, side=BOTTOM)
        
        self.status_var = tk.StringVar(value="就绪")
        self.status_label = ttk.Label(
            self.status_frame,
            textvariable=self.status_var,
            relief=SUNKEN,
            anchor=W
        )
        self.status_label.pack(fill=X, padx=5, pady=2)
    
    def browse_data_file(self):
        """浏览数据文件"""
        filename = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.data_path_var.set(filename)
    
    def load_data(self):
        """加载数据"""
        try:
            self.status_var.set("正在加载数据...")
            
            data_path = self.data_path_var.get()
            if not data_path or not os.path.exists(data_path):
                messagebox.showerror("错误", "请选择有效的数据文件")
                return
            
            # 加载数据
            self.data_loader = SlopeDataLoader(data_path)
            self.raw_data = self.data_loader.load_data()
            self.features, self.targets = self.data_loader.extract_features_targets()
            
            # 获取特征和目标名称
            self.feature_names = self.data_loader.get_feature_names()
            self.target_names = self.data_loader.get_target_names()
            
            # 预处理数据
            self.preprocessor = DataPreprocessor(test_size=0.2, scaler_type='standard')
            self.X_train, self.X_test, self.y_train, self.y_test = self.preprocessor.process_data(
                self.features, self.targets, clean=True, split=True, scale=True
            )
            
            # 初始化可视化器
            self.visualizer = ResultVisualizer()
            
            # 更新数据预览
            self.update_data_preview()
            
            # 更新数据信息
            self.update_data_info()
            
            # 更新输入字段
            self.update_input_fields()
            
            # 更新UI状态
            self.update_ui_state()
            
            self.status_var.set("数据加载完成")
            messagebox.showinfo("成功", "数据加载成功！")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载数据失败：{str(e)}")
            self.status_var.set("数据加载失败")
    
    def update_data_preview(self):
        """更新数据预览"""
        # 清空现有数据
        for item in self.data_tree.get_children():
            self.data_tree.delete(item)
        
        if self.raw_data is not None:
            # 设置列
            columns = list(self.raw_data.columns)
            self.data_tree["columns"] = columns
            self.data_tree["show"] = "headings"
            
            # 设置列标题
            for col in columns:
                self.data_tree.heading(col, text=col)
                self.data_tree.column(col, width=100)
            
            # 添加数据行（只显示前50行）
            for i, row in self.raw_data.head(50).iterrows():
                self.data_tree.insert("", "end", values=list(row))
    
    def update_data_info(self):
        """更新数据信息"""
        self.data_info_text.delete(1.0, tk.END)
        
        if self.data_loader:
            summary = self.data_loader.get_data_summary()
            
            info_text = f"""数据摘要信息：
            
总样本数：{summary['total_samples']}
特征数量：{summary['feature_count']}
目标数量：{summary['target_count']}

特征名称：
{', '.join(summary['feature_names'])}

目标名称：
{', '.join(summary['target_names'])}

训练集大小：{len(self.X_train) if self.X_train is not None else 'N/A'}
测试集大小：{len(self.X_test) if self.X_test is not None else 'N/A'}
"""
            
            self.data_info_text.insert(tk.END, info_text)
    
    def update_input_fields(self):
        """更新输入字段"""
        if self.feature_names:
            # 清空现有字段
            for widget in self.input_entries.values():
                widget.destroy()
            
            # 重新创建字段
            self.input_vars.clear()
            self.input_entries.clear()
            
            # 找到输入网格框架
            for child in self.notebook.nametowidget(self.notebook.tabs()[2]).children.values():
                if isinstance(child, ttkb.LabelFrame) and child.cget('text') == '输入参数':
                    input_frame = child
                    break
            
            # 重新创建输入网格
            for widget in input_frame.children.values():
                if isinstance(widget, ttk.Frame):
                    input_grid = widget
                    for child in widget.children.values():
                        child.destroy()
                    break
            
            # 创建新的输入字段
            for i, feature in enumerate(self.feature_names):
                row = i // 2
                col = (i % 2) * 2
                
                ttk.Label(input_grid, text=f"{feature}:").grid(row=row, column=col, sticky=W, padx=5, pady=5)
                
                var = tk.DoubleVar()
                entry = ttk.Entry(input_grid, textvariable=var, width=15)
                entry.grid(row=row, column=col+1, padx=5, pady=5)
                
                self.input_vars[feature] = var
                self.input_entries[feature] = entry
    
    def on_algorithm_changed(self):
        """算法选择改变时的回调"""
        algorithm = self.algorithm_var.get()
        self.show_algorithm_params(algorithm)
    
    def show_algorithm_params(self, algorithm):
        """显示指定算法的参数"""
        # 隐藏所有参数框架
        for frame in self.param_frames.values():
            frame.pack_forget()
        
        # 显示选中算法的参数框架
        if algorithm in self.param_frames:
            self.param_frames[algorithm].pack(fill=X, padx=10, pady=10)
    
    def start_training(self):
        """开始训练"""
        if self.X_train is None:
            messagebox.showerror("错误", "请先加载数据")
            return
        
        algorithm = self.algorithm_var.get()
        
        # 禁用训练按钮，启用停止按钮
        self.train_button.configure(state=DISABLED)
        self.stop_button.configure(state=NORMAL)
        self.progress_bar.start()
        
        # 在后台线程中训练
        training_thread = threading.Thread(target=self._train_model, args=(algorithm,))
        training_thread.daemon = True
        training_thread.start()
    
    def _train_model(self, algorithm):
        """在后台训练模型"""
        try:
            self.status_var.set(f"正在训练{algorithm}模型...")
            
            # 获取参数
            params = {}
            if algorithm in self.param_vars:
                for key, var in self.param_vars[algorithm].items():
                    params[key] = var.get()
            
            # 创建模型
            if algorithm == "random_forest":
                model = RandomForestPredictor(
                    n_estimators=params.get("n_estimators", 100),
                    max_depth=params.get("max_depth", None) if params.get("max_depth", 0) > 0 else None
                )
                model.train(self.X_train, self.y_train, tune_params=True)
                
            elif algorithm == "bp_genetic":
                model = GeneticBPPredictor(
                    population_size=params.get("population_size", 30),
                    max_generations=params.get("max_generations", 50),
                    mutation_rate=params.get("mutation_rate", 0.1)
                )
                model.train(self.X_train, self.y_train)
                
            elif algorithm == "cnn_regression":
                model = CNNRegressor()
                model.train(
                    self.X_train, self.y_train,
                    epochs=params.get("epochs", 50),
                    batch_size=params.get("batch_size", 16),
                    verbose=0
                )
                
            elif algorithm == "bp_pso":
                model = PSOBPPredictor(
                    n_particles=params.get("n_particles", 30),
                    max_iterations=params.get("max_iterations", 50)
                )
                model.train(self.X_train, self.y_train)
            
            # 评估模型
            metrics, y_pred = model.evaluate(self.X_test, self.y_test)
            
            # 保存模型和结果
            self.models[algorithm] = model
            self.results[algorithm] = {
                'metrics': metrics,
                'y_pred': y_pred,
                'y_true': self.y_test
            }
            
            # 更新UI（在主线程中）
            self.root.after(0, self._training_completed, algorithm)
            
        except Exception as e:
            self.root.after(0, self._training_failed, str(e))
    
    def _training_completed(self, algorithm):
        """训练完成后的UI更新"""
        self.train_button.configure(state=NORMAL)
        self.stop_button.configure(state=DISABLED)
        self.progress_bar.stop()
        
        self.status_var.set(f"{algorithm}模型训练完成")
        
        # 更新性能表格
        self.update_performance_table()
        
        messagebox.showinfo("成功", f"{algorithm}模型训练完成！")
    
    def _training_failed(self, error_msg):
        """训练失败后的UI更新"""
        self.train_button.configure(state=NORMAL)
        self.stop_button.configure(state=DISABLED)
        self.progress_bar.stop()
        
        self.status_var.set("训练失败")
        messagebox.showerror("错误", f"模型训练失败：{error_msg}")
    
    def stop_training(self):
        """停止训练"""
        # 这里可以实现停止训练的逻辑
        # 由于我们使用的是后台线程，实际的停止逻辑比较复杂
        messagebox.showinfo("信息", "训练停止功能暂未实现")
    
    def make_prediction(self):
        """进行预测"""
        if not self.models:
            messagebox.showerror("错误", "请先训练模型")
            return
        
        try:
            # 获取输入值
            input_values = []
            for feature in self.feature_names:
                if feature in self.input_vars:
                    value = self.input_vars[feature].get()
                    input_values.append(value)
                else:
                    messagebox.showerror("错误", f"缺少特征值：{feature}")
                    return
            
            # 转换为numpy数组
            input_array = np.array(input_values).reshape(1, -1)
            
            # 标准化输入
            input_scaled = self.preprocessor.feature_scaler.transform(input_array)
            
            # 清空结果表格
            for item in self.result_tree.get_children():
                self.result_tree.delete(item)
            
            # 对每个训练好的模型进行预测
            for algorithm, model in self.models.items():
                try:
                    # 预测
                    prediction_scaled = model.predict(input_scaled)
                    
                    # 反标准化
                    prediction = self.preprocessor.inverse_transform_targets(
                        prediction_scaled.reshape(1, -1)
                    )[0]
                    
                    # 添加到结果表格
                    algorithm_name = {
                        "random_forest": "随机森林",
                        "bp_genetic": "遗传算法BP",
                        "cnn_regression": "CNN回归",
                        "bp_pso": "粒子群BP"
                    }.get(algorithm, algorithm)
                    
                    self.result_tree.insert("", "end", values=(
                        algorithm_name,
                        f"{prediction[0]:.2f}",
                        f"{prediction[1]:.2f}"
                    ))
                    
                except Exception as e:
                    print(f"预测失败 {algorithm}: {e}")
            
            self.status_var.set("预测完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{str(e)}")
    
    def update_performance_table(self):
        """更新性能表格"""
        # 清空现有数据
        for item in self.performance_tree.get_children():
            self.performance_tree.delete(item)
        
        # 添加每个模型的性能
        for algorithm, result in self.results.items():
            metrics = result['metrics']
            
            algorithm_name = {
                "random_forest": "随机森林",
                "bp_genetic": "遗传算法BP",
                "cnn_regression": "CNN回归",
                "bp_pso": "粒子群BP"
            }.get(algorithm, algorithm)
            
            if isinstance(metrics, dict) and 'overall' in metrics:
                m = metrics['overall']
            else:
                m = metrics
            
            self.performance_tree.insert("", "end", values=(
                algorithm_name,
                f"{m.get('r2', 0):.4f}",
                f"{m.get('mse', 0):.4f}",
                f"{m.get('rmse', 0):.4f}",
                f"{m.get('mae', 0):.4f}"
            ))
    
    def show_training_history(self):
        """显示训练历史"""
        if not self.models:
            messagebox.showwarning("警告", "没有训练好的模型")
            return
        
        try:
            for algorithm, model in self.models.items():
                if hasattr(model, 'get_training_history'):
                    history = model.get_training_history()
                    if history:
                        self.visualizer.plot_training_history(history, algorithm, save=False)
        except Exception as e:
            messagebox.showerror("错误", f"显示训练历史失败：{str(e)}")
    
    def show_prediction_comparison(self):
        """显示预测对比"""
        if not self.results:
            messagebox.showwarning("警告", "没有预测结果")
            return
        
        try:
            for algorithm, result in self.results.items():
                y_true = result['y_true']
                y_pred = result['y_pred']
                self.visualizer.plot_prediction_results(
                    y_true, y_pred, self.target_names, algorithm, save=False
                )
        except Exception as e:
            messagebox.showerror("错误", f"显示预测对比失败：{str(e)}")
    
    def show_feature_importance(self):
        """显示特征重要性"""
        if not self.models:
            messagebox.showwarning("警告", "没有训练好的模型")
            return
        
        try:
            for algorithm, model in self.models.items():
                if hasattr(model, 'get_feature_importance'):
                    importance = model.get_feature_importance()
                    if importance is not None:
                        self.visualizer.plot_feature_importance(
                            importance, self.feature_names, algorithm, save=False
                        )
        except Exception as e:
            messagebox.showerror("错误", f"显示特征重要性失败：{str(e)}")
    
    def show_model_comparison(self):
        """显示模型对比"""
        if len(self.results) < 2:
            messagebox.showwarning("警告", "需要至少2个模型进行对比")
            return
        
        try:
            self.visualizer.plot_model_comparison(self.results, self.target_names, save=False)
        except Exception as e:
            messagebox.showerror("错误", f"显示模型对比失败：{str(e)}")
    
    def update_ui_state(self):
        """更新UI状态"""
        data_loaded = self.X_train is not None
        
        # 根据数据加载状态启用/禁用相关控件
        self.train_button.configure(state=NORMAL if data_loaded else DISABLED)
        self.predict_button.configure(state=NORMAL if self.models else DISABLED)
    
    def run(self):
        """运行应用"""
        self.root.mainloop()


if __name__ == "__main__":
    app = SlopePredictionApp()
    app.run()
