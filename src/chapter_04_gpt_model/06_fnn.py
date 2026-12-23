"""第 4 章示例 6：前馈神经网络（FeedForward / FFN）及各层张量形状。

FeedForward 结构：
    Linear(emb_dim -> 4 * emb_dim)  ->  GELU  ->  Linear(4 * emb_dim -> emb_dim)
本示例构建该网络，并在前向传播过程中打印每一层输出的张量 shape，
直观查看特征维度随层数变化（先 4 倍扩张，再还原）。
"""

import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于构建线性层、Sequential 等组件


class GELU(nn.Module):  # 定义自定义 GELU 激活函数，继承 nn.Module 以便当作网络层使用
    def __init__(self):  # 构造方法，GELU 没有可训练参数
        super().__init__()  # 调用父类 nn.Module 的初始化

    def forward(self, x):  # 前向传播，x 为任意形状的张量
        return 0.5 * x * (1 + torch.tanh(  # GELU 近似公式主体：0.5 * x * (1 + tanh(...))
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *  # sqrt(2/π) 系数
            (x + 0.044715 * torch.pow(x, 3))  # x + 0.044715 * x^3
        ))


class FeedForward(nn.Module):  # 定义前馈网络（FFN），继承 nn.Module
    """先升维到 4 倍，经过 GELU 后再降维回 emb_dim 的两层 MLP。"""

    def __init__(self, cfg):  # 构造方法，cfg 为含模型超参数的字典
        super().__init__()  # 调用父类 nn.Module 的初始化
        emb_dim = cfg["emb_dim"]  # 取出词向量维度(输入/输出的特征维)
        self.layers = nn.Sequential(  # 用 Sequential 顺序串联三层子模块
            nn.Linear(emb_dim, 4 * emb_dim),  # 第一层：线性投影，把维度从 emb_dim 升到 4 * emb_dim
            GELU(),  # 第二层：GELU 非线性激活（逐元素，不改变形状）
            nn.Linear(4 * emb_dim, emb_dim),  # 第三层：线性投影，把维度从 4 * emb_dim 降回 emb_dim
        )  # 结束 Sequential 定义

    def forward(self, x):  # 前向传播，x 形状为 (..., emb_dim)
        return self.layers(x)  # 依次经过 升维 -> GELU -> 降维，输出形状与输入一致


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    GPT_CONFIG_124M = {  # 定义 GPT-2 124M 规模的配置字典
        "vocab_size": 50257,  # 词表大小
        "context_length": 1024,  # 上下文最大长度（token 数量）
        "emb_dim": 768,  # 词向量/隐藏层维度
        "n_heads": 12,  # 注意力头数量
        "n_layers": 12,  # Transformer 层数
        "drop_rate": 0.1,  # Dropout 丢弃率
        "qkv_bias": False,  # Q/K/V 线性层是否使用偏置
    }  # 结束配置字典

    ffn = FeedForward(GPT_CONFIG_124M)  # 实例化前馈网络
    x = torch.rand(2, 3, GPT_CONFIG_124M["emb_dim"])  # 构造输入张量 (batch=2, seq_len=3, emb_dim=768)
    print(f"input  (输入 x,     形状 {tuple(x.shape)}):\n{x}\n")  # 打印输入张量及其形状

    # 逐个模块前向传播，打印每层输出形状，观察维度变化
    out = x  # 用变量承载当前输出，初始为输入
    for idx, layer in enumerate(ffn.layers, start=1):  # 遍历 Sequential 中的每一层，序号从 1 开始
        out = layer(out)  # 把上一步输出送入当前层，得到当前层输出
        print(f"layer {idx} ({layer.__class__.__name__}) 输出形状 {tuple(out.shape)}")  # 打印该层输出形状

    print(f"\noutput (最终输出, 形状 {tuple(out.shape)}):\n{out}")  # 打印最终输出张量及其形状
