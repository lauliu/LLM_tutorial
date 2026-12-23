"""第 3 章示例 1：用点积计算单个 token 的简单注意力。

以句子 "Your journey starts with one step" 为例（6 个 token，每个 3 维嵌入），
演示以第 2 个 token "journey" 为 query 的完整流程：
  1. 计算 query 与所有 token 的点积，得到注意力分数
  2. 用简单归一化 / 朴素 softmax / torch.softmax 三种方式得到注意力权重
  3. 用注意力权重对全部 token 向量加权求和，得到上下文向量
"""

import torch

if __name__ == '__main__':

    # ------------------------------------------------------------------
    # 1. 准备输入数据
    # inputs 是 6x3 矩阵，每行是一个 token 的 3 维嵌入向量（embedding）
    # 对应句子 "Your journey starts with one step"
    # 真实场景中词向量由 embedding 层学习得到，维度通常为 768、4096 等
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
    # 2. 计算单个 token 的注意力分数（attention scores）
    # 以第 2 个 token "journey"（inputs[1]）作为 query（查询向量），
    # 计算它和所有 token（包括自己）之间的点积作为注意力分数。
    # 点积衡量两个向量的相似度：点积越大，两个向量越"相关"。
    # attn_scores_2 是长度为 6 的一维张量，存放 query 与每个 x_i 的点积。
    # ------------------------------------------------------------------
    query = inputs[1]                                # 第 2 个 token 的嵌入向量
    attn_scores_2 = torch.empty(inputs.shape[0])     # 预分配长度为 6 的空张量
    for i, x_i in enumerate(inputs):
        attn_scores_2[i] = torch.dot(x_i, query)     # x_i 与 query 的点积
    print(f"attn_scores_2 (query 与 6 个 token 的点积分数, 形状 {tuple(attn_scores_2.shape)}):\n", attn_scores_2)

    # ------------------------------------------------------------------
    # 3. 方式一：用简单归一化（除以总和）得到注意力权重
    # 将注意力分数除以它们的总和，使所有权重相加等于 1。
    # 缺点：当分数中有负数时，归一化结果可能为负，不利于解释为概率分布。
    # ------------------------------------------------------------------
    attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
    print(f"attn_weights_2_tmp (简单归一化后的注意力权重, 形状 {tuple(attn_weights_2_tmp.shape)}):\n", attn_weights_2_tmp)
    print(f"attn_weights_2_tmp.sum() (权重之和): {attn_weights_2_tmp.sum().item():.6f}")

    # ------------------------------------------------------------------
    # 4. 方式二：用 softmax 函数归一化（推荐做法）
    # softmax 将任意实数向量映射为概率分布：所有元素为正且总和为 1。
    # 公式：softmax(x_i) = exp(x_i) / sum(exp(x_j))
    # 相比简单归一化，softmax 能放大较大分数的差异，并保证输出非负。
    # 这里先实现一个朴素版本（未做数值稳定性优化）。
    # ------------------------------------------------------------------
    def softmax_naive(x):
        """朴素的 softmax：先对每个元素取 exp，再除以 exp 之和。"""
        return torch.exp(x) / torch.exp(x).sum(dim=0)

    attn_weights_2_naive = softmax_naive(attn_scores_2)
    print(f"attn_weights_2_naive (朴素 softmax 得到的注意力权重, 形状 {tuple(attn_weights_2_naive.shape)}):\n", attn_weights_2_naive)
    print(f"attn_weights_2_naive.sum() (权重之和): {attn_weights_2_naive.sum().item():.6f}")

    # ------------------------------------------------------------------
    # 5. 方式三：使用 PyTorch 内置的 torch.softmax
    # 与朴素实现等价，但内部做了数值稳定性处理（减去最大值避免 exp 溢出），
    # 实际使用中应优先采用。
    # dim=0 表示沿第 0 维（即 6 个 token 的方向）做归一化。
    # ------------------------------------------------------------------
    attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
    print(f"attn_weights_2 (torch.softmax 得到的注意力权重, 形状 {tuple(attn_weights_2.shape)}):\n", attn_weights_2)
    print(f"attn_weights_2.sum() (权重之和): {attn_weights_2.sum().item():.6f}")

    # ------------------------------------------------------------------
    # 6. 计算上下文向量（context vector）
    # 上下文向量是所有 token 向量的加权和，权重就是注意力权重。
    # 直观理解：对 "journey" 这个词，综合整句话中与它相关的信息，
    # 得到一个融合了上下文语义的新表示。
    # ------------------------------------------------------------------
    context_vec_2 = torch.zeros(query.shape)         # 初始化为零向量，用于累加
    for i, x_i in enumerate(inputs):
        context_vec_2 += attn_weights_2[i] * x_i     # 按注意力权重加权求和
    print(f"context_vec_2 (第 2 个 token 的上下文向量, 形状 {tuple(context_vec_2.shape)}):\n", context_vec_2)
