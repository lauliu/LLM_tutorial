"""第 3 章示例 7：带 Dropout 的因果注意力演示。

Dropout 是一种正则化技术：训练时随机把一部分注意力权重置为 0，
防止模型过度依赖某些 token 之间的连接。要点：
  - Dropout 只在训练（train）模式下生效，评估（eval）模式下自动关闭
  - 被保留下来的元素会除以 (1 - p)（inverted dropout），以保持期望值不变
  - 标准因果注意力流程中，Dropout 作用在 softmax 之后、加权求和之前
"""

import torch
import torch.nn as nn


class SelfAttention_v2(nn.Module):
    """自注意力机制实现（版本 2），作为演示因果掩码与 Dropout 的基础类。

    参数：
        d_in:     输入嵌入向量的维度
        d_out:    Query、Key、Value 向量以及输出的维度
        qkv_bias: Q/K/V 投影层是否使用偏置项，默认 False
    """

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.d_out = d_out

        # nn.Linear 内部包含权重矩阵和可选偏置项，会自动处理初始化与梯度计算
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)   # Query 投影层
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)     # Key 投影层
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)   # Value 投影层

    def forward(self, x):
        """前向传播：计算普通自注意力（不含因果掩码与 Dropout）。

        参数：
            x: 输入张量，形状 (num_tokens, d_in)
        返回：
            context_vec: 上下文向量，形状 (num_tokens, d_out)
        """
        # 1. 用线性层计算 Query、Key、Value
        keys = self.W_key(x)        # 形状: (num_tokens, d_out)
        queries = self.W_query(x)   # 形状: (num_tokens, d_out)
        values = self.W_value(x)    # 形状: (num_tokens, d_out)

        # 2. 计算注意力分数矩阵：Query 与 Key 的点积衡量 token 间相似度
        attn_scores = queries @ keys.T   # 形状: (num_tokens, num_tokens)

        # 3. 缩放 + softmax 得到注意力权重
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        # 4. 用注意力权重对 Value 向量加权求和，得到上下文向量
        context_vec = attn_weights @ values   # 形状: (num_tokens, d_out)

        return context_vec


if __name__ == '__main__':
    # ------------------------------------------------------------------
    # 1. 准备输入数据
    # inputs 是 6x3 矩阵，每行是一个 token 的 3 维嵌入向量
    # 对应句子 "Your journey starts with one step"
    # ------------------------------------------------------------------
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3)
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )
    print(f"inputs (6 个 token 的嵌入矩阵, 形状 {tuple(inputs.shape)}):\n", inputs)

    # ------------------------------------------------------------------
    # 2. 初始化自注意力模块
    # ------------------------------------------------------------------
    torch.manual_seed(123)         # 固定随机种子，保证结果可复现

    d_in = inputs.shape[1]         # 输入嵌入维度 d_in = 3
    d_out = 3                      # 输出维度 d_out = 3

    sa_v2 = SelfAttention_v2(d_in, d_out, qkv_bias=False)

    # ------------------------------------------------------------------
    # 3. 计算普通自注意力权重（未加掩码）
    # ------------------------------------------------------------------
    queries = sa_v2.W_query(inputs)   # 所有 token 的查询向量，形状 (6, 3)
    keys = sa_v2.W_key(inputs)        # 所有 token 的键向量，形状 (6, 3)
    attn_scores = queries @ keys.T    # 注意力分数矩阵，形状 (6, 6)

    attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=1)
    print(f"attn_weights (普通自注意力权重, 形状 {tuple(attn_weights.shape)}):\n", attn_weights)

    # ------------------------------------------------------------------
    # 4. Dropout 原理演示
    # 创建一个全 1 矩阵，经过 dropout_rate=0.5 的 Dropout 层，
    # 约一半元素被置 0，其余元素被放大为 1/(1-0.5)=2（inverted dropout）。
    # ------------------------------------------------------------------
    dropout = torch.nn.Dropout(0.5)
    example = torch.ones(6, 6)        # 全 1 矩阵，形状 (6, 6)
    print(f"example (Dropout 前的全 1 矩阵, 形状 {tuple(example.shape)}):\n", example)
    print(f"dropout(example) (Dropout 后的矩阵, 形状 {tuple(example.shape)}):\n", dropout(example))

    # ------------------------------------------------------------------
    # 5. 在注意力权重上应用 Dropout
    # Transformer 中通常把 Dropout 加在 softmax 之后的注意力权重上；
    # 此时每行权重之和可能不再为 1，这在训练中是可以接受的。
    # ------------------------------------------------------------------
    dropped_weights = dropout(attn_weights)
    print(f"dropout(attn_weights) (注意力权重经 Dropout 后, 形状 {tuple(dropped_weights.shape)}):\n", dropped_weights)

    # ------------------------------------------------------------------
    # 6. 标准因果注意力中 Dropout 的位置
    #   Q/K/V -> 注意力分数 -> 因果掩码(-inf) -> softmax -> Dropout -> 加权求和
    # ------------------------------------------------------------------
