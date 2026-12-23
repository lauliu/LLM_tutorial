"""第 3 章示例 10：高效的多头注意力（MultiHeadAttention）。

与示例 9 的包装器实现不同，这里只用一组 Q/K/V 投影层（d_in -> d_out），
再把 d_out 维拆成 num_heads 个头，通过 reshape + transpose 让所有头
在一次批次化矩阵乘法中并行计算，无需循环，最后拼接并经输出投影融合。
"""

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """多头注意力机制（Multi-Head Attention）。

    参数:
        d_in:           输入嵌入维度
        d_out:          输出嵌入维度（需能被 num_heads 整除）
        context_length: 支持的最大序列长度（用于构建因果掩码）
        dropout:        作用在注意力权重上的 Dropout 比例
        num_heads:      注意力头数
        qkv_bias:       Q/K/V 投影层是否带偏置，默认 False
    """

    def __init__(self, d_in, d_out,
                 context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        # d_out 必须能被头数整除，否则无法均分给每个头
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        # 每个头的维度：d_out 均分给 num_heads 个头
        self.head_dim = d_out // num_heads
        # Q、K、V 投影层：d_in -> d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        # 输出投影层：融合拼接后各头的信息
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # 因果掩码：上三角（对角线以上）为 1，阻止 token 关注未来的 token
        # register_buffer：随模型保存/加载、随 .to() 移动设备，但不参与梯度更新
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """前向传播：计算多头因果注意力。

        输入 x: (batch_size, num_tokens, d_in)
        返回:   (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        # 1. 线性投影: (b, num_tokens, d_in) -> (b, num_tokens, d_out)
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # 2. 拆分多头: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # 3. 交换维度: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        #    把头维度提前，使后续矩阵乘法在每个头内部独立进行（批次化并行）
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # 4. 注意力分数（点积）: (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)
        # 掩码截取到当前序列长度并转为布尔型
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # 5. 应用因果掩码: 未来位置的分数置为 -inf，softmax 后权重为 0
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # 6. 缩放 + softmax：除以 sqrt(head_dim) 防止点积过大导致 softmax 梯度消失
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 对注意力权重应用 Dropout（训练时随机丢弃部分注意力连接）
        attn_weights = self.dropout(attn_weights)

        # 7. 加权求和: (b, num_heads, num_tokens, head_dim)
        #    再转置回 (b, num_tokens, num_heads, head_dim)，为拼接做准备
        context_vec = (attn_weights @ values).transpose(1, 2)

        # 8. 拼接所有头: (b, num_tokens, num_heads, head_dim) -> (b, num_tokens, d_out)
        #    transpose 后内存不连续，需先 contiguous() 才能 view
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        # 9. 输出投影：融合各头信息
        context_vec = self.out_proj(context_vec)
        return context_vec


if __name__ == '__main__':
    # ------------------------------------------------------------------
    # 演示 1：验证批次化矩阵乘法与逐头计算的等价性
    # a 形状 (1, 2, 3, 4) = (batch, num_heads, num_tokens, head_dim)
    # 即 1 个批次、2 个头、每个头 3 个 token、每个 token 4 维
    # ------------------------------------------------------------------
    a = torch.tensor([[[[0.2745, 0.6584, 0.2775, 0.8573],
                        [0.8993, 0.0390, 0.9268, 0.7388],
                        [0.7179, 0.7058, 0.9156, 0.4340]],
                       [[0.0772, 0.3565, 0.1479, 0.5331],
                        [0.4066, 0.2318, 0.4545, 0.9737],
                        [0.4606, 0.5159, 0.4220, 0.5786]]]])
    print(f"a (批次化的注意力输入, 形状 {tuple(a.shape)}):\n", a)

    # 批次化点积: (1, 2, 3, 4) @ (1, 2, 4, 3) -> (1, 2, 3, 3)
    # 一次算出所有头的注意力分数矩阵
    batch_res = a @ a.transpose(2, 3)
    print(f"batch_res (批次化计算的所有头分数矩阵, 形状 {tuple(batch_res.shape)}):\n", batch_res)

    # 手动计算第一个头: (3, 4) @ (4, 3) -> (3, 3)
    first_head = a[0, 0, :, :]
    first_res = first_head @ first_head.T
    print(f"first_res (第 1 个头的分数矩阵, 形状 {tuple(first_res.shape)}):\n", first_res)

    # 手动计算第二个头，结果与 batch_res[0, 1] 一一对应
    second_head = a[0, 1, :, :]
    second_res = second_head @ second_head.T
    print(f"second_res (第 2 个头的分数矩阵, 形状 {tuple(second_res.shape)}):\n", second_res)

    # ------------------------------------------------------------------
    # 演示 2：使用 MultiHeadAttention 模块
    # ------------------------------------------------------------------
    # 6 个 token，每个 token 3 维嵌入
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3)
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )
    print(f"inputs (6 个 token 的嵌入矩阵, 形状 {tuple(inputs.shape)}):\n", inputs)

    # 堆叠成批次: (6, 3) -> (2, 6, 3)，即 batch_size=2
    batch = torch.stack((inputs, inputs), dim=0)
    print(f"batch (2 个序列的批次, 形状 {tuple(batch.shape)}):\n", batch)

    torch.manual_seed(123)                 # 固定随机种子，保证结果可复现
    batch_size, context_length, d_in = batch.shape
    d_out = 2                              # 总输出维度
    # 2 个头，每个头维度 head_dim = d_out / num_heads = 1（仅演示用）
    mha = MultiHeadAttention(
        d_in, d_out, context_length, dropout=0.0, num_heads=2)
    context_vecs = mha(batch)

    print(f"context_vecs (多头注意力的上下文向量, 形状 {tuple(context_vecs.shape)}):\n", context_vecs)
    print(f"context_vecs.shape (batch_size, num_tokens, d_out): {tuple(context_vecs.shape)}")
