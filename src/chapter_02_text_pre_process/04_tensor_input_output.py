import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tiktoken._educational import *

# 本文件演示 LLM 训练数据的构造流程：
#   1. 将文本用 BPE 编码为 token ID 序列
#   2. 用滑动窗口切分为 (input, target) 训练对（target 是 input 后移一位）
#   3. 封装为 PyTorch Dataset → DataLoader，实现批量加载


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
      	shuffle=shuffle,        # 每个 epoch 随机打乱数据顺序
      	drop_last=drop_last,    # 丢弃最后不足一个 batch 的残余数据
      	num_workers=num_workers # 并行加载数据的 worker 进程数
    )
    return dataloader


if __name__ == '__main__':
    # 加载文本
    current_dir = Path(__file__).parent
    text_file = current_dir.parent.parent / "text" / "the-verdict.txt"
    with open(text_file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 示例 1：batch_size=1, stride=1 —— 窗口每次只滑动 1 个 token，高度重叠
    # 适合观察滑动窗口的逐 token 滑动的效果
    dataloader = create_dataloader_v1(
        raw_text, batch_size=1, max_length=4, stride=1, shuffle=False)
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    print(first_batch)

    second_batch = next(data_iter)
    print(second_batch)

    # 示例 2：batch_size=8, stride=4 —— stride 等于 max_length，窗口无重叠
    # 每个 token 只出现在一个样本中，适合实际训练
    dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4)
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Inputs:\n", inputs)
    print("\nTargets:\n", targets)






