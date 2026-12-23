"""第 4 章示例 1：GPT-2 骨架模型（DummyGPTModel）。

仅搭出整体数据流，验证端到端维度变换是否正确：
    token ID -> token 嵌入 + 位置嵌入 -> Dropout
    -> n_layers 个 Transformer 块 -> 最终 LayerNorm -> 输出层 logits

其中 TransformerBlock 和 LayerNorm 用恒等映射占位（forward 原样返回输入），
后续再用真实实现替换。
"""

import torch
import torch.nn as nn
import tiktoken


class DummyGPTModel(nn.Module):
    """GPT-2 模型的"骨架"占位实现。

    参数 cfg 为模型配置字典，包含 vocab_size、context_length、emb_dim、
    n_layers、drop_rate 等键。
    """

    def __init__(self, cfg):
        super().__init__()
        # token 嵌入层：本质是 (vocab_size, emb_dim) 的可学习查找表，
        # 将 token ID 映射为 emb_dim 维向量
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        # 位置嵌入层：为 0 ~ context_length-1 的每个位置学习一个 emb_dim 维向量，
        # 向模型注入"这个 token 出现在第几个位置"的信息
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        # Dropout：训练时以 drop_rate 概率随机将部分嵌入置零，防止过拟合
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # 由 n_layers 个 Transformer 块顺序堆叠（此处为占位实现，不做任何事）
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        # 最后一层 LayerNorm：稳定输出分布（此处同为占位实现）
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        # 输出头：把每个位置的 emb_dim 维向量投影回 vocab_size 维 logits，
        # 即对词表中每个 token 作为下一个词的打分，不使用 bias
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        """前向传播。

        参数：
            in_idx: token ID 矩阵，形状 (batch_size, seq_len)
        返回：
            logits: 形状 (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = in_idx.shape

        # 1. 查 token 嵌入表: (batch, seq_len) -> (batch, seq_len, emb_dim)
        tok_embeds = self.tok_emb(in_idx)

        # 2. 查位置嵌入表: 位置索引 [0, 1, ..., seq_len-1] -> (seq_len, emb_dim)，
        #    与 tok_embeds 相加时自动广播到 batch 维
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        # 3. token 嵌入 + 位置嵌入逐元素相加：
        #    每个向量同时携带"是什么词"（语义）和"在第几位"（位置）两种信息
        x = tok_embeds + pos_embeds

        # 4. 对融合后的嵌入做 Dropout（训练时随机置零，推理时原样通过）
        x = self.drop_emb(x)

        # 5. 依次通过 n_layers 个 Transformer 块（占位实现，原样返回）
        x = self.trf_blocks(x)

        # 6. 最终 LayerNorm（占位实现，原样返回）
        x = self.final_norm(x)

        # 7. 投影到词表空间得到 logits: (batch, seq_len, emb_dim) -> (batch, seq_len, vocab_size)
        logits = self.out_head(x)
        return logits


class DummyTransformerBlock(nn.Module):
    """Transformer 块的占位类：接口与真实实现一致，但内部不做任何操作。

    真实实现（多头因果注意力 + 前馈网络 + 残差连接）将在后续补充。
    """

    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        # 恒等映射：原样返回输入，仅用于跑通数据流、验证维度
        return x


class DummyLayerNorm(nn.Module):
    """LayerNorm 的占位类：接口与真实实现一致，但内部不做任何操作。

    真实 LayerNorm 会对每个 token 的 emb_dim 维向量做标准化，
    此处仅模拟接口签名，原样返回输入。
    """

    def __init__(self, normalized_shape, eps=1e-5):
        # 参数仅用于模拟 nn.LayerNorm 的接口签名，内部并不会使用
        super().__init__()

    def forward(self, x):
        # 恒等映射：原样返回输入
        return x


if __name__ == '__main__':
    # ------------------------------------------------------------------
    # 第 1 步：用 tiktoken 将两条文本编码为 token ID 批次
    # ------------------------------------------------------------------
    tokenizer = tiktoken.get_encoding("gpt2")   # GPT-2 使用的 BPE 分词器
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"

    # 逐条编码为 token ID 一维张量，再堆叠成批次
    batch = torch.stack([
        torch.tensor(tokenizer.encode(txt1)),
        torch.tensor(tokenizer.encode(txt2)),
    ], dim=0)
    print(f"batch (token ID 矩阵, 形状 {tuple(batch.shape)} = (batch_size, num_tokens)):\n", batch)

    # ------------------------------------------------------------------
    # 第 2 步：定义 GPT-2 124M 的模型配置
    # ------------------------------------------------------------------
    GPT_CONFIG_124M = {
        "vocab_size": 50257,     # 词表大小（GPT-2 的 BPE 词表共 50257 个 token）
        "context_length": 1024,  # 最大上下文长度（一次最多处理 1024 个 token）
        "emb_dim": 768,          # 嵌入维度（每个 token 用 768 维向量表示）
        "n_heads": 12,           # 注意力头数（768 维拆成 12 个 64 维的头）
        "n_layers": 12,          # Transformer 块的堆叠层数
        "drop_rate": 0.1,        # Dropout 比例
        "qkv_bias": False        # Q/K/V 投影层不使用偏置（GPT-2 原始设定）
    }

    # ------------------------------------------------------------------
    # 第 3 步：构建骨架模型并做一次前向传播
    # ------------------------------------------------------------------
    torch.manual_seed(123)     # 固定随机种子，保证嵌入层初始化可复现
    model = DummyGPTModel(GPT_CONFIG_124M)
    logits = model(batch)

    # 期望输出形状 (2, num_tokens, 50257)：
    # 批次中每条文本的每个 token 位置，都给出对全词表的下一词打分
    print(f"logits.shape (输出张量形状, (batch_size, seq_len, vocab_size)): {tuple(logits.shape)}")
    print(f"logits (每个 token 位置对全词表 {GPT_CONFIG_124M['vocab_size']} 个 token 的下一词打分):\n", logits)
