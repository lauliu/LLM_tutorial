"""第 3 章示例 6：因果注意力（Causal Attention）掩码。

因果注意力让每个 token 只能关注自己和之前的 token，不能看到未来信息，
这是 GPT 等自回归语言模型的核心约束。本文件对比两种掩码做法：
  方法一（后归一化）：权重矩阵乘下三角掩码置零，再手动重新归一化
  方法二（前归一化，推荐）：把未来位置的分数置为 -inf，再 softmax
"""

import torch
import torch.nn as nn


class SelfAttention_v2(nn.Module):
    """自注意力机制实现（版本 2），作为演示因果掩码的基础类。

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
        """前向传播：计算普通自注意力（不含因果掩码）。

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
    # 3. 先计算普通自注意力权重（未加掩码）作为对照
    # ------------------------------------------------------------------
    queries = sa_v2.W_query(inputs)   # 所有 token 的查询向量，形状 (6, 3)
    keys = sa_v2.W_key(inputs)        # 所有 token 的键向量，形状 (6, 3)
    attn_scores = queries @ keys.T    # 注意力分数矩阵，形状 (6, 6)

    # dim=1 表示对每一行做 softmax，与 dim=-1 效果相同
    attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=1)
    print(f"attn_weights (普通自注意力权重, 形状 {tuple(attn_weights.shape)}):\n", attn_weights)

    # ------------------------------------------------------------------
    # 4. 方法一：简单掩码（后归一化）
    # 用下三角矩阵（1=允许关注，0=禁止关注）乘到注意力权重上，
    # 再把被置零后剩下的权重重新归一化，使每行之和为 1。
    # ------------------------------------------------------------------
    context_length = attn_scores.shape[0]   # 序列长度 = 6
    mask_simple = torch.tril(torch.ones(context_length, context_length))
    print(f"mask_simple (下三角掩码, 形状 {tuple(mask_simple.shape)}):\n", mask_simple)

    # 乘掩码：未来位置的权重被置 0，此时每行权重之和不再为 1
    masked_simple = attn_weights * mask_simple
    print(f"masked_simple (简单掩码后未归一化的权重, 形状 {tuple(masked_simple.shape)}):\n", masked_simple)

    # 重新归一化：keepdim=True 保持 (6, 1) 形状，便于按行广播相除
    row_sums = masked_simple.sum(dim=1, keepdim=True)
    masked_simple_norm = masked_simple / row_sums
    print(f"masked_simple_norm (重新归一化后的因果注意力权重, 形状 {tuple(masked_simple_norm.shape)}):\n", masked_simple_norm)

    # ------------------------------------------------------------------
    # 5. 方法二：标准掩码（前归一化，推荐）
    # 构造上三角掩码（对角线右上方为 1），把对应位置的分数设为 -inf，
    # softmax 时 exp(-inf) = 0，未来位置权重自动为 0，且每行和仍为 1。
    # ------------------------------------------------------------------
    mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
    print(f"mask (上三角掩码, 1=需屏蔽的位置, 形状 {tuple(mask.shape)}):\n", mask)

    # 只把 mask 为 True 的位置替换为 -inf，其余分数保持不变
    masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
    print(f"masked (屏蔽位置设为 -inf 后的注意力分数, 形状 {tuple(masked.shape)}):\n", masked)

    # 先缩放再 softmax，自动完成归一化
    attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=1)
    print(f"attn_weights (因果注意力权重, 每行只关注自己和之前的 token, 形状 {tuple(attn_weights.shape)}):\n", attn_weights)

    # ------------------------------------------------------------------
    # 6. 两种方法对比
    # 方法一：直观，但需手动归一化，数值稳定性较差
    # 方法二：数值稳定、自动归一化，是 PyTorch / Transformer 的标准做法
    # ------------------------------------------------------------------
