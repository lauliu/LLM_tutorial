"""第 3 章示例 9：多头注意力包装器（MultiHeadAttentionWrapper）。

思路：创建 num_heads 个独立的 CausalAttention 头，各自对输入计算注意力，
再把每个头的输出沿最后一维拼接：
    (batch, num_tokens, d_out) * num_heads -> (batch, num_tokens, d_out * num_heads)
这种实现直观但不够高效，示例 10 会用一次批次化矩阵乘法替代循环。
"""

import torch
import torch.nn as nn


class CausalAttention(nn.Module):
    """因果注意力模块的完整实现。

    参数：
        d_in:           输入嵌入向量的维度
        d_out:          Query、Key、Value 向量以及输出的维度
        context_length: 支持的最大序列长度（用于预分配因果掩码）
        dropout:        作用在注意力权重上的 Dropout 比例，范围 [0, 1)
        qkv_bias:       Q/K/V 投影层是否使用偏置项，默认 False
    """

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out

        # Query、Key、Value 的线性投影层
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Dropout 层：在注意力权重上做正则化
        self.dropout = nn.Dropout(dropout)

        # 注册因果掩码为 buffer：不参与梯度更新，但随模型移动设备并保存进 state_dict
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """前向传播：计算因果注意力。

        参数：
            x: 输入张量，形状 (batch_size, num_tokens, d_in)
        返回：
            context_vec: 上下文向量，形状 (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        # 序列长度不能超过预分配掩码的最大长度
        if num_tokens > self.mask.size(0):
            raise ValueError(
                f"输入序列长度 {num_tokens} 超过了预设的最大长度 {self.mask.size(0)}。"
                f"请增大 context_length 参数或截断输入序列。"
            )

        # 1. 线性投影得到 Query、Key、Value
        keys = self.W_key(x)        # 形状: (batch_size, num_tokens, d_out)
        queries = self.W_query(x)   # 形状: (batch_size, num_tokens, d_out)
        values = self.W_value(x)    # 形状: (batch_size, num_tokens, d_out)

        # 2. 计算注意力分数
        attn_scores = queries @ keys.transpose(1, 2)   # 形状: (b, num_tokens, num_tokens)

        # 3. 应用因果掩码：切片到当前序列长度，mask 为 True 的位置置为 -inf
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)

        # 4. 缩放 + softmax 得到注意力权重
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        # 5. 在注意力权重上应用 Dropout
        attn_weights = self.dropout(attn_weights)

        # 6. 用注意力权重对 Value 加权求和
        context_vec = attn_weights @ values   # 形状: (batch_size, num_tokens, d_out)

        return context_vec


class MultiHeadAttentionWrapper(nn.Module):
    """多头注意力包装器：组合 num_heads 个独立的因果注意力头。

    参数：
        d_in:           输入嵌入向量的维度
        d_out:          每个注意力头的输出维度
        context_length: 最大序列长度（用于因果掩码）
        dropout:        作用在注意力权重上的 Dropout 比例
        num_heads:      注意力头的数量
        qkv_bias:       Q/K/V 投影层是否使用偏置项，默认 False

    注意：
        最终输出维度为 d_out * num_heads；
        每个头有独立参数，实现简单但不是最高效的做法。
    """

    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        # nn.ModuleList 会正确注册这些子模块，使其参数被纳入模型
        self.heads = nn.ModuleList(
            [CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
             for _ in range(num_heads)]
        )

    def forward(self, x):
        """前向传播：各头独立计算注意力，再沿最后一维拼接。

        参数：
            x: 输入张量，形状 (batch_size, num_tokens, d_in)
        返回：
            context_vecs: 形状 (batch_size, num_tokens, d_out * num_heads)
        """
        # torch.cat 在最后一维 (dim=-1) 上拼接所有头的输出
        return torch.cat([head(x) for head in self.heads], dim=-1)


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

    d_in = inputs.shape[1]   # 输入嵌入维度 d_in = 3
    # 每个头的输出维度设为 2，这样 2 个头的总输出维度 = 2 * 2 = 4
    d_out = 2
    num_heads = 2
    print(f"d_in (输入维度): {d_in}")
    print(f"d_out (每个头的输出维度): {d_out}")
    print(f"num_heads (头数量): {num_heads}")
    print(f"总输出维度 d_out * num_heads: {d_out * num_heads}")

    # ------------------------------------------------------------------
    # 2. 构造批处理输入
    # ------------------------------------------------------------------
    batch = torch.stack((inputs, inputs), dim=0)
    print(f"batch (2 个序列的批次, 形状 {tuple(batch.shape)}):\n", batch)

    # ------------------------------------------------------------------
    # 3. 创建多头注意力包装器并计算输出
    # ------------------------------------------------------------------
    torch.manual_seed(123)                 # 固定随机种子，保证结果可复现
    context_length = batch.shape[1]        # 最大序列长度 = 6
    print(f"context_length (每个序列的 token 数): {context_length}")

    # dropout=0.0：演示时不使用 dropout
    mha = MultiHeadAttentionWrapper(
        d_in, d_out, context_length, dropout=0.0, num_heads=num_heads)

    context_vecs = mha(batch)
    print(f"context_vecs (多头注意力输出, 形状 {tuple(context_vecs.shape)}):\n", context_vecs)
    print(f"形状解析: (batch_size={context_vecs.shape[0]}, "
          f"num_tokens={context_vecs.shape[1]}, "
          f"d_out*num_heads={context_vecs.shape[2]})")

    # ------------------------------------------------------------------
    # 4. 小结
    # 单头注意力输出维度: (batch_size, num_tokens, d_out)
    # 多头注意力输出维度: (batch_size, num_tokens, d_out * num_heads)
    # 多个头可以学习不同的注意力模式，提升表达能力
    # ------------------------------------------------------------------
