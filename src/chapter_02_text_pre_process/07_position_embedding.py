import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tiktoken._educational import *


# 本文件演示 LLM 中“位置嵌入”的概念和实现：
#   Transformer 的 Self-Attention 本质上是位置无关的——它看到的只是一堆 token，
#   不知道谁在前谁在后。Position Embedding 的作用就是给每个 token 注入它在序列中的
#   位置信息。
#
#   流程：
#     1. Token Embedding：把 token ID 映射为稠密向量
#     2. Position Embedding：为每个位置索引生成一个位置向量
#     3. 逐元素相加：token 向量 + position 向量 = 带有位置信息的最终输入


class GPTDatasetV1(Dataset):
    """滑动窗口数据集：将文本按 stride 步长滑动，切分为 (input_chunk, target_chunk) 训练对。

    target_chunk 是 input_chunk 整体后移一位的 token 序列，
    模型在每个位置上都要预测“下一个 token”，这正是 GPT 类模型的训练目标。
    """

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # 将整篇文本用 BPE 编码成 token ID 序列
        token_ids = tokenizer.encode(txt)

        # 滑动窗口切分：
        #   - max_length: 每个样本包含的 token 数（窗口大小）
        #   - stride:     窗口每次滑动的步长（stride < max_length 时窗口重叠）
        #   - 结束条件: i + max_length 不能越界，末尾不足一个窗口的数据丢弃
        for i in range(0, len(token_ids) - max_length, stride):
            # input_chunk:  [t_i, t_{i+1}, ..., t_{i+max_length-1}]
            input_chunk = token_ids[i:i + max_length]
            # target_chunk: [t_{i+1}, t_{i+2}, ..., t_{i+max_length}]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        """返回数据集中样本的总数"""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """返回第 idx 个样本的 (input_ids, target_ids) 对"""
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, num_workers=0):
    """创建 DataLoader 的工厂函数。

    参数说明：
        max_length: 每个训练样本的 token 数（上下文窗口大小），GPT-2 常用 1024
        stride:     滑动窗口步长；设为 max_length 则不重叠，小于 max_length 则重叠
        drop_last:  丢弃不足 batch_size 的最后一个 batch，防止训练时 loss 异常波动
    """
    # 使用 GPT-2 的 BPE 编码器（vocab_size=50257）
    tokenizer = tiktoken.get_encoding("gpt2")
    # 构造滑动窗口数据集
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    # 包装为 PyTorch DataLoader，支持批量加载、随机打乱等
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,  # 每个 epoch 随机打乱数据顺序
        drop_last=drop_last,  # 丢弃最后不足一个 batch 的残余数据
        num_workers=num_workers  # 并行加载数据的 worker 进程数
    )
    return dataloader


if __name__ == '__main__':
    # 词表大小和嵌入维度（与 GPT-2 Small 一致）
    vocab_size = 50257
    output_dim = 256
    torch.manual_seed(0)

    # Token Embedding：将 token ID 映射为稠密向量
    # 权重矩阵形状: (50257, 256)，每一行是一个 token 的向量表示
    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

    # 加载文本并构造 DataLoader
    current_dir = Path(__file__).parent
    text_file = current_dir.parent.parent / "text" / "the-verdict.txt"
    with open(text_file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # max_length=4, stride=4：每个样本恰好 4 个 token，窗口无重叠
    dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4)
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print(f"Inputs shape (batch_size, max_length): {inputs.shape}")
    print("Token IDs (前 8 个样本):\n", inputs)
    print(f"Targets shape (batch_size, max_length): {targets.shape}")
    print("Target Token IDs:\n", targets)

    # 查询 Token Embedding，得到 (8, 4, 256) 的张量
    # 含义：8 个样本 × 每个样本 4 个 token × 每个 token 256 维向量
    token_embeddings = token_embedding_layer(inputs)
    print(f"\nToken Embeddings 形状 (batch, seq_len, embed_dim): {token_embeddings.shape}")
    print("Token Embeddings（第 1 个样本）:\n", token_embeddings[0])

    # --- Position Embedding：为每个位置索引注入位置信息 ---
    #
    # 问题：Transformer 的 Self-Attention 计算是置换不变的——
    #       对输入序列 ["我","爱","你"] 和 ["你","爱","我"]，
    #       Self-Attention 无法区分顺序，输出的加权和结果会被“平均化”。
    # 解决：给每个位置学习一个独立的位置向量，加到 token 向量上。
    #
    # context_length=4：最大序列长度，即最多支持 4 个位置 (0,1,2,3)
    # 实际 GPT-2 的 max_position=1024，GPT-3 是 2048
    context_length = 4
    pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)

    # torch.arange(context_length) → tensor([0, 1, 2, 3])，即 4 个位置索引
    # 查询后得到 (4, 256)：位置 0 的向量、位置 1 的向量、...
    pos_embeddings = pos_embedding_layer(torch.arange(context_length))
    print(f"\nPosition Embeddings 形状 (context_length, embed_dim): {pos_embeddings.shape}")
    print("Position Embeddings（4 个位置各自 256 维向量）:\n", pos_embeddings)

    # 关键一步：Token Embedding + Position Embedding（逐元素相加）
    # token_embeddings: (8, 4, 256)
    # pos_embeddings:        (4, 256) —— PyTorch 自动广播到 (8, 4, 256)
    # 加法后，同一个位置上的不同样本共享同一个位置向量
    input_embeddings = token_embeddings + pos_embeddings
    print(f"\n最终输入嵌入形状 (batch, seq_len, embed_dim): {input_embeddings.shape}")
    print("最终输入嵌入（第 1 个样本） = Token + Position:\n", input_embeddings[0])







