"""第 4 章示例 7：残差捷径（shortcut / residual connection）对梯度的影响。

构建一个 5 层 MLP（每层 Linear + GELU），分别在关闭/开启 shortcut 时比较
各层权重的梯度大小：
  - 关闭 shortcut：深层梯度绝对值显著变小（梯度消失）；
  - 开启 shortcut：残差把梯度直接回传到早期层，缓解梯度消失。
"""

import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于构建 Linear / Sequential / ModuleList
from torch.nn import GELU  # 从 torch.nn 直接导入官方 GELU 激活函数


class ExampleDeepNeuralNetwork(nn.Module):  # 定义一个 5 层示例深层网络，继承 nn.Module
    """5 层 Linear+GELU 的网络，可选择是否使用残差 shortcut。"""

    def __init__(self, layer_sizes, use_shortcut):  # 构造方法，layer_sizes 为各层维度序列，use_shortcut 控制是否加残差
        super().__init__()  # 调用父类 nn.Module 的初始化
        self.use_shortcut = use_shortcut  # 保存是否启用 shortcut 的开关
        self.layers = nn.ModuleList([  # 用 ModuleList 存放各层，确保参数被正确注册
            # 实现 5 层，每层都是一个 Linear + GELU 的 Sequential
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),  # 第 1 层：3 → 3 线性映射 + GELU
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),  # 第 2 层：3 → 3
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),  # 第 3 层：3 → 3
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),  # 第 4 层：3 → 3
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU()),  # 第 5 层：3 → 1
        ])  # 结束 ModuleList

    def forward(self, x):  # 前向传播，x 形状为 (batch, 3)
        for layer in self.layers:  # 依次遍历 5 层
            # 计算当前层的输出
            layer_output = layer(x)  # 当前层的输出张量
            # 检查是否可以应用 shortcut（形状一致且开关打开）
            if self.use_shortcut and x.shape == layer_output.shape:  # 只有输入与输出形状相同时才能相加
                x = x + layer_output  # 残差连接：把当前输出加到输入上，梯度可经此直接回传，传统的神经网络会直接使用当前层的计算结果作为下一层的输入，而残差连接（Residual Connection）则允许当前层在原有输入的基础上进行增量修改。
            else:  # 形状不一致或关闭 shortcut 时
                x = layer_output  # 直接取当前层输出（第 5 层 3→1 维度不同，无法加残差）
        return x  # 返回最终输出


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码

    def print_gradients(model, x):  # 辅助函数：计算一次前向+反向并打印权重梯度的平均绝对值
        # 前向传播
        output = model(x)  # 得到模型预测输出
        target = torch.tensor([[0.]])  # 目标值设为 0（单元素）

        # 基于输出与目标的接近程度计算损失
        loss = nn.MSELoss()  # 实例化均方误差损失
        loss = loss(output, target)  # 计算 output 与 target 的 MSE 损失

        # 反向传播计算梯度
        loss.backward()  # 触发反向传播，填充各参数的 .grad

        for name, param in model.named_parameters():  # 遍历模型所有命名参数
            if 'weight' in name:  # 只打印统计权重参数（跳过 bias）
                # 打印该权重梯度的平均绝对值
                grad_mean = param.grad.abs().mean().item()  # 取梯度绝对值的均值并转成 Python 浮点数
                print(f"  {name:<20} 梯度均值 = {grad_mean:.6f}")  # 格式化输出：左对齐参数名 + 保留 6 位小数的梯度均值

    layer_sizes = [3, 3, 3, 3, 3, 1]  # 5 层的维度序列：前 4 层 3→3，最后 3→1
    sample_input = torch.tensor([[1., 0., -1.]])  # 构造输入样本 (1, 3)
    torch.manual_seed(123)  # 固定随机种子（随机初始化权重时使用，保证可复现）
    model_without_shortcut = ExampleDeepNeuralNetwork(  # 构造关闭 shortcut 的模型
        layer_sizes, use_shortcut=False  # 传入层维度，关闭残差
    )  # 结束构造

    print("\n################ 无 shortcut（use_shortcut=False） ################")  # 用 #### 横幅隔开两组输出
    print_gradients(model_without_shortcut, sample_input)  # 打印无 shortcut 时各层权重梯度均值

    torch.manual_seed(123)  # 再次固定随机种子，保证两次初始权重一致，便于对比
    model_with_shortcut = ExampleDeepNeuralNetwork(  # 构造开启 shortcut 的模型
        layer_sizes, use_shortcut=True  # 传入层维度，开启残差
    )  # 结束构造
    print("\n################ 有 shortcut（use_shortcut=True）   ################")  # 用 #### 横幅隔开两组输出
    print_gradients(model_with_shortcut, sample_input)  # 打印有 shortcut 时各层权重梯度均值
