"""第 4 章示例 3：封装成类的层归一化（LayerNorm）。

LayerNorm 对每个 token 的特征向量独立地做标准化：
    x_norm = (x - mean) / sqrt(var + eps)
再通过两个可学习的参数 scale(缩放) 和 shift(平移) 还原表达能力：
    y = scale * x_norm + shift
本示例把 LayerNorm 封装成一个 nn.Module 类，并验证归一化效果。
"""

import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于继承 nn.Module、声明 Parameter


class LayerNorm(nn.Module):  # 定义 LayerNorm 类，继承 nn.Module 以便被当作网络层使用
    """自定义层归一化：标准化 + 可学习的缩放与平移。"""

    def __init__(self, emb_dim):  # 构造方法，emb_dim 是特征维度(每个 token 的向量长度)
        super().__init__()  # 调用父类 nn.Module 的初始化，注册子模块与参数必需
        self.eps = 1e-5  # 极小常数，防止方差为 0 或过小时除零导致数值不稳定
        self.scale = nn.Parameter(torch.ones(emb_dim))  # 可学习的缩放参数 γ，初始化为全 1
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # 可学习的平移参数 β，初始化为全 0

    def forward(self, x):  # 前向传播，x 的形状为 (batch, emb_dim)
        mean = x.mean(dim=-1, keepdim=True)  # 沿特征维求每个 token 的均值，形状 (batch, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 求每个 token 的方差(除以 N)，形状 (batch, 1)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)  # 标准化：减均值再除以标准差(加 eps 防除零)
        return self.scale * norm_x + self.shift  # 做缩放与平移，保持模型的表达能力


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    emb_dim = 5  # 设定特征维度为 5
    ln = LayerNorm(emb_dim)  # 实例化自定义的 LayerNorm 层
    batch_example = torch.randn(2, emb_dim)  # 构造 (2, 5) 的随机输入张量
    out_ln = ln(batch_example)  # 前向传播，得到归一化后的输出

    # 验证归一化效果：每行均值应约为 0、方差约为 1
    mean = out_ln.mean(dim=-1, keepdim=True)  # 计算输出每行的均值，形状 (2, 1)
    var = out_ln.var(dim=-1, keepdim=True, unbiased=False)  # 计算输出每行的方差，形状 (2, 1)
    torch.set_printoptions(sci_mode=False)  # 关闭科学计数法显示，便于观察接近 0/1 的数值
    print(f"mean (形状 {tuple(mean.shape)}):\n{mean}")  # 打印归一化后的均值
    print(f"var (形状 {tuple(var.shape)}):\n{var}")  # 打印归一化后的方差
