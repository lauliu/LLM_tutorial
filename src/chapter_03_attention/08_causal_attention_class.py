"""第 3 章示例 8：完整的因果注意力类（CausalAttention）。

把因果掩码、缩放点积和 Dropout 封装成可复用模块，特点：
  1. 支持批处理：输入形状 (batch_size, num_tokens, d_in)
  2. 因果掩码用 register_buffer 注册，随模型迁移设备、保存到 state_dict
  3. 通过切片 mask 支持不超过 context_length 的任意序列长度
  4. 输入序列超长时抛出 ValueError，便于尽早发现配置错误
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

        # Dropout 层：在注意力权重上做正则化，训练时生效、评估时自动关闭
        self.dropout = nn.Dropout(dropout)

        # 注册因果掩码为 buffer：不参与梯度更新，但会随 .to() 移动设备、
        # 也会被保存进 state_dict。
        # torch.triu(..., diagonal=1) 生成上三角矩阵，1 的位置（未来 token）将被屏蔽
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
                         每个 token 只包含自己和之前 token 的信息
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

        # 2. 计算注意力分数：(b, num_tokens, d_out) @ (b, d_out, num_tokens)
        attn_scores = queries @ keys.transpose(1, 2)   # 形状: (b, num_tokens, num_tokens)

        # 3. 应用因果掩码：切片到当前序列长度，mask 为 True 的位置置为 -inf
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)

        # 4. 缩放 + softmax 得到注意力权重（exp(-inf)=0，未来位置权重为 0）
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        # 5. 在注意力权重上应用 Dropout
        attn_weights = self.dropout(attn_weights)

        # 6. 用注意力权重对 Value 加权求和
        context_vec = attn_weights @ values   # 形状: (batch_size, num_tokens, d_out)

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

    d_in = inputs.shape[1]   # 输入嵌入维度 d_in = 3
    d_out = 3                # 输出维度 d_out = 3

    # ------------------------------------------------------------------
    # 2. 构造批处理输入
    # 将两个相同的序列堆叠成一个 batch，演示批处理能力
    # ------------------------------------------------------------------
    batch = torch.stack((inputs, inputs), dim=0)
    print(f"batch (2 个序列的批次, 形状 {tuple(batch.shape)}):\n", batch)

    # ------------------------------------------------------------------
    # 3. 实例化因果注意力模块并计算上下文向量
    # ------------------------------------------------------------------
    torch.manual_seed(123)                 # 固定随机种子，保证结果可复现
    context_length = batch.shape[1]        # 最大序列长度 = 6
    print(f"context_length (每个序列的 token 数): {context_length}")

    # dropout=0.8 仅用于演示随机丢弃效果；实际训练常用 0.1 左右
    ca = CausalAttention(d_in, d_out, context_length, dropout=0.8)

    context_vecs = ca(batch)
    print(f"context_vecs (因果注意力的上下文向量, 形状 {tuple(context_vecs.shape)}):\n", context_vecs)

    # ------------------------------------------------------------------
    # 4. 可变序列长度：长度 4 < 6，掩码会自动切片，正常通过
    # ------------------------------------------------------------------
    short_seq = torch.randn(1, 4, d_in)   # 形状 (1, 4, 3)
    short_out = ca(short_seq)
    print(f"short_out (长度 4 的短序列输出, 形状 {tuple(short_out.shape)}):\n", short_out)

    # ------------------------------------------------------------------
    # 5. 长度检查：长度 8 > context_length=6，应抛出 ValueError
    # ------------------------------------------------------------------
    long_sequence = torch.randn(1, 8, d_in)   # 形状 (1, 8, 3)
    try:
        ca(long_sequence)
        print("长度检查失败：超长序列未抛出异常")
    except ValueError as e:
        print(f"长度检查正常，捕获到预期异常: {e}")

    # ------------------------------------------------------------------
    # 6. 实际应用：超长序列先截断再送入模型
    # ------------------------------------------------------------------
    def safe_process_sequence(model, sequence, max_length):
        """截断超过 max_length 的序列，再送入模型处理。"""
        if sequence.shape[1] > max_length:
            print(f"输入长度 {sequence.shape[1]} 超过最大值 {max_length}，自动截断")
            sequence = sequence[:, :max_length, :]
        return model(sequence)

    long_input = torch.randn(1, 10, d_in)     # 形状 (1, 10, 3)
    result = safe_process_sequence(ca, long_input, context_length)
    print(f"result (截断后送入模型的输出, 形状 {tuple(result.shape)}):\n", result)
