# 智能边坡稳定性预测系统

## 项目概述
基于Python开发的智能边坡稳定性预测系统，集成多种机器学习算法，提供友好的GUI界面和命令行模式，支持跨平台运行。

## 功能需求

### 核心功能
1. **多算法支持**：集成4种主流回归预测算法
2. **图形界面**：提供直观易用的GUI操作界面
3. **命令行模式**：提供便捷的命令行交互界面
4. **数据处理**：支持Excel数据导入和结果导出
5. **跨平台**：支持Windows和macOS系统

### 支持算法列表
1. 基于遗传算法优化BP神经网络的数据回归预测
2. 基于随机森林算法的数据回归预测
3. 基于卷积神经网络的数据回归预测
4. 基于粒子群优化BP神经网络的数据回归预测

## 技术栈

### 核心技术
- **编程语言**：Python 3.8+
- **科学计算**：NumPy, Pandas, SciPy
- **机器学习**：Scikit-learn, TensorFlow/Keras
- **优化算法**：DEAP (遗传算法), PySwarm (粒子群优化)
- **GUI框架**：Tkinter + ttkbootstrap (现代化UI风格)
- **数据处理**：openpyxl (Excel文件读写)
- **可视化**：Matplotlib, Seaborn
- **打包工具**：PyInstaller

### 开发工具
- **IDE**：PyCharm / VS Code
- **版本控制**：Git
- **包管理**：pip + requirements.txt
- **虚拟环境**：venv

## 项目架构

```
slope/
├── src/
│   ├── algorithms/           # 算法实现模块
│   │   ├── bp_genetic.py    # 遗传算法优化BP网络
│   │   ├── random_forest.py # 随机森林
│   │   ├── cnn_regression.py# CNN回归,卷积神经网络
│   │   └── bp_pso.py        # 粒子群优化BP网络
│   ├── gui/                 # GUI界面模块
│   │   ├── main_window.py   # 主窗口
│   │   ├── algorithm_selector.py # 算法选择界面
│   │   └── result_display.py# 结果展示界面
│   ├── utils/               # 工具模块
│   │   ├── data_loader.py   # 数据加载
│   │   ├── preprocessor.py  # 数据预处理
│   │   └── visualizer.py    # 可视化工具
│   ├── main.py             # GUI程序入口
│   └── main_cli.py         # 命令行程序入口
├── data/
│   └── slope_data.xlsx     # 示例数据
├── tests/                  # 测试模块
├── docs/                   # 文档
├── build/                  # 构建文件
├── requirements.txt        # 依赖清单
├── run_cli.py             # 命令行启动脚本
└── README.md
```

## 可行性分析

### 技术可行性
✅ **高度可行**
- Python生态完善，相关库成熟稳定
- 机器学习算法有成熟的开源实现
- GUI开发框架简单易用
- 打包工具支持跨平台分发

### 关键技术点
1. **算法优化**：遗传算法和粒子群算法的参数调优
2. **神经网络**：BP网络结构设计和训练策略
3. **GUI响应性**：算法训练时的界面无阻塞处理
4. **内存管理**：大数据集的高效处理
5. **跨平台兼容**：不同操作系统的适配测试

## 风险评估与应对

### 主要风险
1. **算法性能**：复杂优化算法收敛速度可能较慢
   - 应对：实现进度条，提供参数预设
2. **内存占用**：神经网络训练可能占用大量内存
   - 应对：批处理训练，内存监控
3. **GUI冻结**：长时间运算导致界面卡死
   - 应对：多线程处理，异步执行

### 备选方案
- 如果CNN实现困难，可用深度MLP替代
- 如果优化算法效果不佳，提供手动参数调节
- 如果Tkinter功能不足，考虑使用PyQt

## 数据说明
- **数据来源**：slope_data.xlsx
- **数据用途**：训练和验证回归模型
- **预期格式**：特征列 + 目标列

## 安装依赖

### 环境要求
- Python 3.8 或更高版本
- pip 包管理器

### 安装Python包

#### 方法一：使用requirements.txt（推荐）
```bash
# 克隆或下载项目后，在项目根目录执行：
pip install -r requirements.txt
```

#### 方法二：手动安装主要依赖
```bash
# 核心科学计算库
pip install numpy pandas scipy

# 机器学习框架
pip install scikit-learn tensorflow keras

# 优化算法库
pip install deap pyswarms

# GUI界面库
pip install ttkbootstrap

# 数据处理
pip install openpyxl xlrd

# 可视化库
pip install matplotlib seaborn

# 其他工具
pip install tqdm joblib
```

#### 方法三：使用conda（如果使用Anaconda）
```bash
conda install numpy pandas scikit-learn tensorflow matplotlib seaborn
pip install ttkbootstrap openpyxl deap pyswarms
```

### 验证安装
安装完成后，可以运行以下命令验证：
```bash
python -c "import numpy, pandas, sklearn, tensorflow, matplotlib, ttkbootstrap; print('✓ 所有依赖安装成功')"
```

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行程序

#### GUI模式（推荐新手用户）
```bash
python src/main.py
```

#### 命令行模式（推荐高级用户）
```bash
python run_cli.py
```

### 3. 使用示例
1. 选择算法（随机森林、遗传算法BP神经网络、CNN回归、PSO优化BP神经网络）
2. 选择训练数据文件（默认：data/slope_data.xlsx）
3. 等待模型训练完成
4. 输入6个参数进行预测
5. 查看预测结果

## 使用方法

### GUI模式
```bash
python src/main.py
```

### 命令行模式
```bash
python run_cli.py
```

命令行模式功能说明：
1. **第一步**：选择算法模式（1-4种算法可选）
2. **第二步**：选择训练数据文件（默认路径：data/slope_data.xlsx）
3. **第三步**：自动训练模型并显示评估结果
4. **第四步**：输入待预测的参数：
   - 单轴抗压强度(MPa)
   - 粘聚力(MPa)
   - 内摩擦角(°)
   - 边坡高度(m)
   - CSMR值
   - GSI
5. **第五步**：输出预测结果：
   - 粘聚力(KPa)
   - 内摩擦角(°)

### 输入参数说明
- **单轴抗压强度**：岩石的单轴抗压强度，单位为MPa
- **粘聚力**：岩石的粘聚力，单位为MPa
- **内摩擦角**：岩石的内摩擦角，单位为度(°)
- **边坡高度**：边坡的高度，单位为米(m)
- **CSMR值**：连续边坡质量评级值，用于评估边坡稳定性
- **GSI**：地质强度指标，用于岩体强度评估

### 输出结果说明
- **粘聚力(KPa)**：岩体的粘聚力，单位为KPa
- **内摩擦角(°)**：岩体的内摩擦角，单位为度(°)



