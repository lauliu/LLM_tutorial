"""第 4 章示例 4：对比 GELU、ReLU 与 SwiGLU 三种激活函数。

本脚本在 [-3, 3] 区间上绘制 GELU、ReLU 与 SwiGLU 的曲线，直观展示：
  - ReLU 在 x < 0 时直接置 0，存在不可导的拐点；
  - GELU 在 x < 0 区域平滑过渡（约 -0.17 处取得最小值），更利于梯度传播；
  - SwiGLU 是带门控机制的激活：SwiGLU(x) = Swish(xW) ⊗ (xV)，
    为便于单输入对比，这里取 W = V 的单通道特例：
    SwiGLU(x) = Swish(x) * x = x * x * sigmoid(x)，即 x * GELU(x) 的近邻。
"""

import matplotlib.pyplot as plt  # 导入 matplotlib 的绘图接口，用于绘制函数曲线
import torch  # 导入 PyTorch 主库，用于生成输入数据
import torch.nn as nn  # 导入神经网络模块，用于获取 GELU / ReLU 激活函数
import torch.nn.functional as F  # 导入函数式接口，用于获取 silu(Swish) 激活函数


def swiglu(x):  # 定义 SwiGLU 激活函数（单输入特例：Swish(x) * x）
    """SwiGLU 单输入特例：Swish(x) * x，其中 Swish(x) = x * sigmoid(x)。"""
    return F.silu(x) * x  # silu 即 Swish；写成 Swish(x) * x 表示门控支路与线性支路相乘


def plot_activations(x, activations):  # 定义通用绘图函数，x 为输入张量，activations 为 (激活函数, 名称) 列表
    """在三个子图中分别绘制给定激活函数关于 x 的曲线。"""
    n = len(activations)  # 需要绘制的激活函数数量
    plt.figure(figsize=(4 * n, 3))  # 创建画布，宽度按子图数量自适应，高度 3 英寸
    for idx, (act, label) in enumerate(activations, start=1):  # 遍历激活函数，索引从 1 开始用于子图编号
        y = act(x)  # 对输入 x 应用激活函数，得到对应的输出 y
        plt.subplot(1, n, idx)  # 将画布分为 1 行 n 列，当前绘制第 idx 个子图
        plt.plot(x, y)  # 以 x 为横轴、y 为纵轴绘制曲线
        plt.title(f"{label} activation function")  # 设置子图标题，标明激活函数名称
        plt.xlabel("x")  # 设置横轴标签为 x
        plt.ylabel(f"{label}(x)")  # 设置纵轴标签为 激活函数名(x)
        plt.grid(True)  # 显示网格线，便于对照坐标读数
    plt.tight_layout()  # 自动调整子图间距，避免标签与标题重叠
    plt.show()  # 弹出窗口显示图像


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    gelu = nn.GELU()  # 实例化 GELU 激活函数
    relu = nn.ReLU()  # 实例化 ReLU 激活函数


    x = torch.linspace(-3, 3, 100)  # 在 [-3, 3] 区间内等距生成 100 个平滑样本点作为横轴数据
    plot_activations(x, [(gelu, "GELU"), (relu, "ReLU"), (swiglu, "SwiGLU")])  # 并排绘制三种激活函数曲线
