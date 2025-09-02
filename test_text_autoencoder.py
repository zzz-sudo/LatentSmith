"""
测试Text AutoEncoder模块
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from run_all_models import run_text_autoencoder

if __name__ == "__main__":
    print("开始测试Text AutoEncoder模块...")
    try:
        evaluation_report = run_text_autoencoder()
        print("Text AutoEncoder测试完成！")
        print(f"评估报告: {evaluation_report}")
    except Exception as e:
        print(f"Text AutoEncoder测试失败: {e}")
        import traceback
        traceback.print_exc()
