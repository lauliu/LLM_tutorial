"""第 4 章示例 9：GPT-2 124M 模型结构及参数量统计。

GPTModel 结构：
    Token Embedding + Position Embedding -> Dropout
    -> 多个 TransformerBlock -> LayerNorm -> 输出头(Linear: emb_dim -> vocab_size)
本脚本构建模型，用 tiktoken 对两句话做 token 编码后前向传播，
打印输入/输出张量形状、输出 logits 以及模型总参数量。
"""

import importlib  # 用于动态导入模块名以数字开头的文件
import sys  # 用于把项目根目录加入 sys.path
from pathlib import Path  # 用于以跨平台方式定位项目根目录

import tiktoken  # 导入 OpenAI 的分词库 tiktoken，用于把文本编码为 token id
import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于构建 Embedding / Dropout / Linear 等

# 模块名以数字开头，无法直接写 `from ... import 08_transformer_block`
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # __file__ 是当前脚本路径；resolve() 取绝对路径；parents[2] 向上两级到仓库根目录（含 src/ 的那层）
if str(PROJECT_ROOT) not in sys.path:  # 若根目录尚未在 sys.path 中（直接运行脚本时常见）
    sys.path.insert(0, str(PROJECT_ROOT))  # 插入到最前面，使后续可按 src.xxx 的形式导入
_tb = importlib.import_module("src.chapter_04_gpt_model.08_transformer_block")  # 动态导入该模块并赋值给临时变量 _tb
TransformerBlock = _tb.TransformerBlock  # 从模块中取出 TransformerBlock 类
LayerNorm = _tb.LayerNorm  # 从模块中取出 LayerNorm 类


class GPTModel(nn.Module):  # 定义 GPT 模型，继承 nn.Module
    """GPT-2 风格的解码器模型（仅组装结构与输出头）。"""

    def __init__(self, cfg):  # 构造方法，cfg 为含模型超参数的字典
        super().__init__()  # 调用父类 nn.Module 的初始化
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])  # 词元嵌入：token id -> emb_dim 向量
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])  # 位置嵌入：位置索引 -> emb_dim 向量
        self.drop_emb = nn.Dropout(cfg["drop_rate"])  # 对嵌入之和做 Dropout

        self.trf_blocks = nn.Sequential(  # 堆叠 n_layers 个 Transformer 块
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])  # 用列表推导生成各块并解包进 Sequential

        self.final_norm = LayerNorm(cfg["emb_dim"])  # 输出前的最终 LayerNorm
        self.out_head = nn.Linear(  # 输出头：把隐藏向量映射为词表上的 logits
            cfg["emb_dim"], cfg["vocab_size"], bias=False  # 从 emb_dim 映射到 vocab_size，不用偏置
        )  # 结束输出头构造

    def forward(self, in_idx):  # 前向传播，in_idx 形状为 (batch, seq_len) 的 token id
        batch_size, seq_len = in_idx.shape  # 解包输入形状：批大小与序列长度
        tok_embeds = self.tok_emb(in_idx)  # 词元嵌入，形状 (batch, seq_len, emb_dim)

        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))  # 生成 0..seq_len-1 的位置嵌入
        x = tok_embeds + pos_embeds  # 词元嵌入与位置嵌入相加
        x = self.drop_emb(x)  # 对嵌入做 Dropout
        x = self.trf_blocks(x)  # 依次通过所有 Transformer 块
        x = self.final_norm(x)  # 输出前做最终 LayerNorm
        logits = self.out_head(x)  # 投影到词表维度，得到 logits
        return logits  # 返回 logits，形状 (batch, seq_len, vocab_size)


if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    GPT_CONFIG_124M = {  # 定义 GPT-2 124M 规模的配置字典
        "vocab_size": 50257,  # 词表大小
        "context_length": 1024,  # 上下文最大长度（token 数量）
        "emb_dim": 768,  # 词向量/隐藏层维度
        "n_heads": 12,  # 注意力头数量
        "n_layers": 12,  # Transformer 层数
        "drop_rate": 0.1,  # Dropout 丢弃率
        "qkv_bias": False,  # Q/K/V 线性层是否使用偏置
    }  # 结束配置字典

    torch.manual_seed(123)  # 固定随机种子，保证每次运行结果可复现
    model = GPTModel(GPT_CONFIG_124M)  # 用配置实例化 GPT 模型
    tokenizer = tiktoken.get_encoding("gpt2")  # 加载 GPT-2 分词器
    batch = []  # 存放样本 token 张量的列表
    txt1 = "Every effort moves you"  # 第一句待编码文本
    txt2 = "Every day holds a"  # 第二句待编码文本

    batch.append(torch.tensor(tokenizer.encode(txt1)))  # 把第一句编码为 token id 张量并加入列表
    batch.append(torch.tensor(tokenizer.encode(txt2)))  # 把第二句编码为 token id 张量并加入列表
    batch = torch.stack(batch, dim=0)  # 沿第 0 维堆叠成 (batch=2, seq_len) 的批次张量

    out = model(batch)  # 前向传播得到 logits
    print("Input batch:\n", batch)  # 打印输入的 token id 批次
    print(f"\nOutput shape: {tuple(out.shape)}")  # 打印输出张量形状
    print(out)  # 打印输出 logits

    total_params = sum(p.numel() for p in model.parameters())  # 统计所有参数元素的总数
    print(f"Total number of parameters: {total_params:,}")  # 以千分位格式打印模型总参数量

    total_params_gpt2 = total_params - sum(p.numel() for p in model.out_head.parameters())  # 权重绑定(weight tying)时输出头与词嵌入共享，减去 out_head 参数即为去重后的参数量
    print(f"Number of trainable parameters considering weight tying: {total_params_gpt2:,}")  # 打印考虑权重绑定后的参数量（千分位格式）

    total_size_bytes = total_params * 4  # 每个参数按 4 字节(float32)估算，得到模型占用的总字节数
    total_size_mb = total_size_bytes / (1024 * 1024)  # 把字节数换算成 MB（1 MB = 1024 * 1024 字节）
    print(f"Total size of the model: {total_size_mb:.2f} MB")  # 打印模型大小，保留 2 位小数