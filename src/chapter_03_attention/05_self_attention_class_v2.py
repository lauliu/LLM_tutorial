"""第 3 章示例 5：自注意力类的改进实现（SelfAttention_v2）。

相比 v1 的改进：
  1. 用 nn.Linear 层替代直接定义 nn.Parameter，权重初始化更规范
  2. 支持配置 qkv_bias，是否在 Q/K/V 投影中使用偏置项
  3. 更符合 PyTorch 标准写法，便于后续扩展 LayerNorm、Dropout 等
"""

import torch
import torch.nn as nn


class SelfAttention_v2(nn.Module):
    """自注意力机制的改进实现（版本 2）。

    使用 nn.Linear 层实现 Query、Key、Value 的投影。

    参数：
        d_in:     输入嵌入向量的维度
        d_out:    Query、Key、Value 向量以及输出的维度
        qkv_bias: Q/K/V 投影层是否使用偏置项，默认 False
                  （Transformer 的标准实现中通常不使用）
    """

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.d_out = d_out

        # nn.Linear 内部包含权重矩阵和可选偏置项，会自动处理初始化与梯度计算
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)   # Query 投影层
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)     # Key 投影层
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)   # Value 投影层

    def forward(self, x):
        """前向传播：计算自注意力。

        参数：
            x: 输入张量，形状 (num_tokens, d_in)
        返回：
            context_vec: 上下文向量，形状 (num_tokens, d_out)
        """
        # 1. 用线性层计算 Query、Key、Value（等价于 x @ W + bias）
        keys = self.W_key(x)        # 形状: (num_tokens, d_out)
        queries = self.W_query(x)   # 形状: (num_tokens, d_out)
        values = self.W_value(x)    # 形状: (num_tokens, d_out)

        # 2. 计算注意力分数矩阵：Query 与 Key 的点积衡量 token 间相似度
        attn_scores = queries @ keys.T   # 形状: (num_tokens, num_tokens)

        # 3. 缩放 + softmax 得到注意力权重
        # 除以 sqrt(d_k) 避免维度大时点积过大导致 softmax 梯度消失；
        # dim=-1 表示对每一行做 softmax（每个 query 对所有 key 的权重）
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
    # 2. 初始化自注意力模块并计算上下文向量
    # ------------------------------------------------------------------
    torch.manual_seed(123)         # 固定随机种子，保证结果可复现

    d_in = inputs.shape[1]         # 输入嵌入维度 d_in = 3
    d_out = 3                      # 输出维度 d_out = 3（可以与 d_in 不同）

    # 注意：v2 使用 nn.Linear 层，v1 使用直接权重矩阵
    sa_v2 = SelfAttention_v2(d_in, d_out, qkv_bias=False)

    # 输出形状 (6, 3)：6 个 token 各自的 3 维上下文表示
    context_vectors = sa_v2(inputs)
    print(f"context_vectors (所有 token 的上下文向量, 形状 {tuple(context_vectors.shape)}):\n", context_vectors)

    # 单独打印第 2 个 token（journey）的上下文向量作为示例
    print(f"context_vectors[1] (第 2 个 token journey 的上下文向量, 形状 {tuple(context_vectors[1].shape)}):\n", context_vectors[1])
