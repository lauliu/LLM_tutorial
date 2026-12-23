"""第 3 章示例 3：带可训练权重的缩放点积自注意力。

前面的示例直接用输入嵌入做点积；真实注意力会先用三个可学习矩阵
W_query / W_key / W_value 把输入投影到查询、键、值空间：
  1. 先以第 2 个 token 为例，走一遍 Q/K/V -> 注意力分数 -> softmax -> 上下文向量
  2. 再对全部 token 批量计算，得到 6x6 注意力权重矩阵和 6 个上下文向量
缩放因子 sqrt(d_k) 用于抵消维度增大时点积方差变大的问题（Scaled Dot-Product Attention）。
"""

import torch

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
    # 2. 准备单个 token 的示例
    # 先以第 2 个 token（"journey"）为例，演示完整的注意力计算流程
    # ------------------------------------------------------------------
    x_2 = inputs[1]          # 第 2 个 token 的嵌入向量，形状 (3,)
    d_in = inputs.shape[1]   # 输入嵌入维度 d_in = 3
    d_out = 3                # 输出维度（通常与 d_in 相同，也可以不同）

    # ------------------------------------------------------------------
    # 3. 初始化可训练的权重矩阵
    # 真实注意力中这三个矩阵通过训练学习得到：
    #   W_query: 将输入投影到查询空间
    #   W_key:   将输入投影到键空间
    #   W_value: 将输入投影到值空间
    # ------------------------------------------------------------------
    torch.manual_seed(123)
    W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
    W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
    W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
    print(f"W_query (查询投影矩阵, 形状 {tuple(W_query.shape)}):\n", W_query)
    print(f"W_key (键投影矩阵, 形状 {tuple(W_key.shape)}):\n", W_key)
    print(f"W_value (值投影矩阵, 形状 {tuple(W_value.shape)}):\n", W_value)

    # ------------------------------------------------------------------
    # 4. 为单个 token 计算 Query、Key、Value
    # - query: 当前 token 想要查询的内容
    # - key:   每个 token 的"标签"或"特征"
    # - value: 每个 token 的实际内容
    # ------------------------------------------------------------------
    query_2 = x_2 @ W_query   # 第 2 个 token 的查询向量，形状 (3,)
    key_2 = x_2 @ W_key       # 第 2 个 token 的键向量，形状 (3,)
    value_2 = x_2 @ W_value   # 第 2 个 token 的值向量，形状 (3,)
    print(f"query_2 (第 2 个 token 的查询向量, 形状 {tuple(query_2.shape)}):\n", query_2)
    print(f"key_2 (第 2 个 token 的键向量, 形状 {tuple(key_2.shape)}):\n", key_2)
    print(f"value_2 (第 2 个 token 的值向量, 形状 {tuple(value_2.shape)}):\n", value_2)

    # ------------------------------------------------------------------
    # 5. 为所有 token 计算 Keys 和 Values
    # 后续计算第 2 个 token 的上下文向量时，需要所有 token 的 K 和 V
    # ------------------------------------------------------------------
    keys = inputs @ W_key      # 所有 token 的键向量，形状 (6, 3)
    values = inputs @ W_value  # 所有 token 的值向量，形状 (6, 3)
    print(f"keys (所有 token 的键向量, 形状 {tuple(keys.shape)}):\n", keys)
    print(f"values (所有 token 的值向量, 形状 {tuple(values.shape)}):\n", values)

    # ------------------------------------------------------------------
    # 6. 计算第 2 个 token 的注意力分数
    # 用它的 query 与所有 token 的 key 做点积，衡量相似度
    # ------------------------------------------------------------------
    keys_2 = keys[1]                     # 第 2 个 token 的键向量
    attn_score_22 = query_2.dot(keys_2)  # 第 2 个 token 与自己的注意力分数（标量）
    print(f"attn_score_22 (第 2 个 token 与自己的注意力分数, 标量): {attn_score_22.item():.6f}")

    # query_2 @ keys.T: (1x3) @ (3x6) = (1x6)，与所有 token 的分数
    attn_scores_2 = query_2 @ keys.T
    print(f"attn_scores_2 (第 2 个 token 与所有 token 的注意力分数, 形状 {tuple(attn_scores_2.shape)}):\n", attn_scores_2)

    # ------------------------------------------------------------------
    # 7. 缩放 + softmax 归一化
    # 点积的大小随维度 d_k 按 sqrt(d_k) 增长，维度较大时分数过大会使
    # softmax 进入饱和区、梯度消失，因此先除以 sqrt(d_k) 再 softmax。
    # 这就是 Transformer 论文中的"缩放点积注意力"（Scaled Dot-Product Attention）。
    # ------------------------------------------------------------------
    d_k = keys.shape[-1]  # 键向量维度 d_k = 3
    attn_weights_2 = torch.softmax(attn_scores_2 / d_k ** 0.5, dim=-1)
    print(f"attn_weights_2 (第 2 个 token 的注意力权重, 形状 {tuple(attn_weights_2.shape)}):\n", attn_weights_2)

    # ------------------------------------------------------------------
    # 8. 计算第 2 个 token 的上下文向量（Context Vector）
    # 用注意力权重对所有 token 的 value 向量加权求和
    # ------------------------------------------------------------------
    context_vec_2 = attn_weights_2 @ values
    print(f"context_vec_2 (第 2 个 token 的上下文向量, 形状 {tuple(context_vec_2.shape)}):\n", context_vec_2)

    # ------------------------------------------------------------------
    # 9. 批量计算：为所有 token 计算上下文向量
    # 上面以第 2 个 token 为例，现在对整个序列一次性计算
    # ------------------------------------------------------------------
    queries = inputs @ W_query                 # 所有 token 的查询向量，形状 (6, 3)
    attn_scores = queries @ keys.T             # 注意力分数矩阵，(6x3) @ (3x6) = (6x6)
    attn_weights = torch.softmax(attn_scores / d_k ** 0.5, dim=-1)  # 逐行 softmax
    context_vectors = attn_weights @ values    # 所有 token 的上下文向量，形状 (6, 3)

    print(f"queries (所有 token 的查询向量, 形状 {tuple(queries.shape)}):\n", queries)
    print(f"attn_scores (所有 token 两两之间的注意力分数, 形状 {tuple(attn_scores.shape)}):\n", attn_scores)
    print(f"attn_weights (缩放 softmax 后的注意力权重, 形状 {tuple(attn_weights.shape)}):\n", attn_weights)
    print(f"context_vectors (所有 token 的上下文向量, 形状 {tuple(context_vectors.shape)}):\n", context_vectors)
