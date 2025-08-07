#!/usr/bin/env python3
"""
智能边坡稳定性预测系统 - 命令行启动脚本
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    try:
        from src.main_cli import main
        main()
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保项目结构完整，并安装了所有依赖")
        print("运行: pip install -r requirements.txt")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
