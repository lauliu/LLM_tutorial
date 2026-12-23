"""第 3 章示例 2：一次计算所有 token 之间的注意力，并得到全部上下文向量。

相比示例 1（只算 1 个 query），这里把 6 个 token 两两之间的点积组成 6x6 矩阵：
  1. 用双重循环 / 矩阵乘法两种方式计算注意力分数矩阵
  2. 按行做 softmax 得到注意力权重矩阵（每行和为 1）
  3. 注意力权重矩阵 @ inputs，一次性算出所有 token 的上下文向量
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
    # 2. 计算注意力分数矩阵（attention scores）
    # attn_scores[i, j] 表示第 i 个 token 与第 j 个 token 的点积（相似度）。
    # 方法 1：双重循环逐个计算
    # ------------------------------------------------------------------
    attn_scores = torch.empty(6, 6)
    for i, x_i in enumerate(inputs):
        for j, x_j in enumerate(inputs):
            attn_scores[i, j] = torch.dot(x_i, x_j)
    print(f"attn_scores (方法 1：双重循环得到的注意力分数矩阵, 形状 {tuple(attn_scores.shape)}):\n", attn_scores)

    # 方法 2：矩阵乘法一次性算出所有 token 对的点积
    # inputs @ inputs.T 等价于每个 token 与所有 token 做点积
    attn_scores = inputs @ inputs.T
    print(f"attn_scores (方法 2：矩阵乘法得到的注意力分数矩阵, 形状 {tuple(attn_scores.shape)}):\n", attn_scores)

    # ------------------------------------------------------------------
    # 3. 归一化得到注意力权重（attention weights）
    # 对每一行做 softmax，使每行权重之和为 1：
    #   - 放大较大分数的差异，最相关的 token 获得更高权重
    #   - 每个权重可理解为"该 token 对当前 token 的贡献占比"
    # dim=-1 表示在最后一个维度（行方向）上做 softmax
    # ------------------------------------------------------------------
    attn_weights = torch.softmax(attn_scores, dim=-1)
    print(f"attn_weights (逐行 softmax 后的注意力权重矩阵, 形状 {tuple(attn_weights.shape)}):\n", attn_weights)

    # ------------------------------------------------------------------
    # 4. 验证注意力权重
    # 每行权重之和都应为 1（浮点误差范围内）
    # ------------------------------------------------------------------
    row_2_sum = attn_weights[1].sum()
    print(f"attn_weights[1].sum() (第 2 行注意力权重之和, 应约等于 1): {row_2_sum.item():.6f}")
    print(f"attn_weights.sum(dim=-1) (每一行的权重之和, 形状 {tuple(attn_weights.sum(dim=-1).shape)}):\n", attn_weights.sum(dim=-1))

    # ------------------------------------------------------------------
    # 5. 计算上下文向量（context vectors）
    # 对每个 token，按注意力权重对所有输入嵌入做加权求和：
    #   context_vecs[i] = sum_j (attn_weights[i, j] * inputs[j])
    # 写成矩阵乘法就是 attn_weights @ inputs。
    # ------------------------------------------------------------------
    all_context_vecs = attn_weights @ inputs
    print(f"all_context_vecs (6 个 token 的上下文向量, 形状 {tuple(all_context_vecs.shape)}):\n", all_context_vecs)
