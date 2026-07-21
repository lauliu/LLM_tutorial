import torch

# 本文件演示 PyTorch 的 nn.Embedding 层——将离散的 token ID 映射为连续的稠密向量。
# 这是 LLM 的第一步：把上一节得到的 token ID 序列，转换为模型能处理的浮点数向量。

if __name__ == '__main__':
    # 假设一份已编码好的 token ID 序列（来自 BPE 编码器的输出）
    input_ids = torch.tensor([2, 3, 5, 1])

    # 词表大小：模型能识别的不同 token 总数
    vocab_size = 6
    # 输出维度：每个 token 会被映射到多少维的向量空间
    # 实际 GPT-2 的嵌入维度是 768，GPT-3 是 12288
    output_dim = 3

    # 固定随机种子，保证每次运行得到的嵌入矩阵相同
    torch.manual_seed(123)
    # 创建一个嵌入层：本质是一个 vocab_size × output_dim 的权重矩阵（查找表）
    # 每一行对应一个 token ID 的向量表示
    embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    # 打印这个权重矩阵，6 行 3 列，行号 = token ID
    print(embedding_layer.weight)

    # 查单个 token：取出 ID=3 那一行的向量
    print(embedding_layer(torch.tensor([3])))

    # 批量查询：传入整个 input_ids 序列，一次取出所有 token 对应的嵌入向量
    # 输出形状: (4, 3) → 4 个 token，每个 token 一个 3 维向量
    print(embedding_layer(input_ids))


