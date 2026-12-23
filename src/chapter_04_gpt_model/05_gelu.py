"""第 4 章示例 5：自定义 GELU 激活函数的实现与可视化。

GELU 使用 tanh 近似公式：
    GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
本脚本用 nn.Module 封装该公式，并在 [-3, 3] 区间上绘制其函数图像。
"""

import matplotlib.pyplot as plt  # 导入 matplotlib 的绘图接口，用于绘制函数曲线
import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于继承 nn.Module


class GELU(nn.Module):  # 定义自定义 GELU 激活函数，继承 nn.Module 以便当作网络层使用
    def __init__(self):  # 构造方法，GELU 没有可训练参数
        super().__init__()  # 调用父类 nn.Module 的初始化

    def forward(self, x):  # 前向传播，x 为任意形状的张量
        return 0.5 * x * (1 + torch.tanh(  # GELU 近似公式主体：0.5 * x * (1 + tanh(...))
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *  # sqrt(2/π) 系数
            (x + 0.044715 * torch.pow(x, 3))  # x + 0.044715 * x^3
        ))


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    gelu = GELU()  # 实例化自定义的 GELU 层
    x = torch.linspace(-3, 3, 100)  # 在 [-3, 3] 区间内等距生成 100 个平滑样本点作为横轴数据
    y = gelu(x)  # 前向传播，得到 GELU 对应的输出 y

    plt.figure(figsize=(6, 4))  # 创建画布，宽 6 英寸、高 4 英寸
    plt.plot(x, y)  # 以 x 为横轴、y 为纵轴绘制 GELU 曲线
    plt.title("GELU activation function")  # 设置图表标题
    plt.xlabel("x")  # 设置横轴标签为 x
    plt.ylabel("GELU(x)")  # 设置纵轴标签为 GELU(x)
    plt.grid(True)  # 显示网格线，便于对照坐标读数
    plt.tight_layout()  # 自动调整布局，避免标签被裁切
    plt.show()  # 弹出窗口显示图像
