"""第 4 章示例 10：用简单的贪心解码生成文本。

流程：
    把起始文本用 tiktoken 编码为 token id -> 送入 GPTModel ->
    在上下文窗口内反复预测下一个 token，追加到序列末尾 ->
    把最终 token id 序列解码回文本。
本示例用 generate_text_simple 实现贪心生成（每次取概率最大的 token，无采样/温度）。
"""

import importlib  # 用于动态导入模块名以数字开头的文件
import sys  # 用于把项目根目录加入 sys.path
from pathlib import Path  # 用于以跨平台方式定位项目根目录

import tiktoken  # 导入 OpenAI 的分词库 tiktoken，用于文本与 token id 互转
import torch  # 导入 PyTorch 主库，用于张量运算

# 模块名以数字开头，无法直接写 `from ... import 09_gpt_model`
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # __file__ 为当前脚本路径；resolve() 取绝对路径；parents[2] 向上两级到仓库根目录
if str(PROJECT_ROOT) not in sys.path:  # 若根目录尚未在 sys.path 中（直接运行脚本时常见）
    sys.path.insert(0, str(PROJECT_ROOT))  # 插入到最前面，使后续可按 src.xxx 的形式导入
_gpt_mod = importlib.import_module("src.chapter_04_gpt_model.09_gpt_model")  # 动态导入 GPTModel 所在模块
GPTModel = _gpt_mod.GPTModel  # 从模块中取出 GPTModel 类


def generate_text_simple(model, idx, max_new_tokens, context_size):  # 最简贪心解码：逐 token 生成
    """在上下文窗口内循环生成 max_new_tokens 个新 token。

    参数:
        model:          语言模型，输入 (batch, seq_len)，输出 (batch, seq_len, vocab_size)
        idx:            起始 token id 张量，形状 (batch, initial_len)
        max_new_tokens: 需要生成的新 token 数量
        context_size:   模型支持的最大上下文长度
    返回:
        追加了新 token 后的 id 张量，形状 (batch, initial_len + max_new_tokens)
    """
    for _ in range(max_new_tokens):  # 循环 generation 步数：每步生成一个新 token
        idx_cond = idx[:, -context_size:]  # 只截取最后 context_size 个 token，避免超出模型窗口
        with torch.no_grad():  # 推理阶段不需要计算梯度，关闭梯度追踪可省显存/内存
            logits = model(idx_cond)  # 前向传播，得到每个位置的 logits，形状 (batch, seq_len, vocab_size)

        logits = logits[:, -1, :]  # 只取序列最后一个位置的 logits，用于预测下一个 token
        probas = torch.softmax(logits, dim=-1)  # 对最后一维做 softmax，得到概率分布
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # 贪心选择概率最大的 token 作为下一个 id
        idx = torch.cat((idx, idx_next), dim=1)  # 把新 token 拼到序列末尾，沿 seq 维扩展

    return idx  # 返回拼接后的完整 id 序列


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

    start_context = "Hello, I am"  # 起始文本（提示词）
    tokenizer = tiktoken.get_encoding("gpt2")  # 加载 GPT-2 分词器

    encoded = tokenizer.encode(start_context)  # 把起始文本编码为 token id 列表
    print("encoded:", encoded)  # 打印编码后的 token id
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # 转为张量并在第 0 维加 batch 维度
    print("encoded_tensor.shape:", encoded_tensor.shape)  # 打印形状：应为 (1, n_tokens)

    torch.manual_seed(123)  # 固定随机种子，保证每次运行结果可复现
    model = GPTModel(GPT_CONFIG_124M)  # 用配置实例化 GPT 模型

    model.eval()  # 切换到评估模式，关闭 Dropout 等训练期行为
    out = generate_text_simple(  # 调用最简单的贪心生成函数
        model=model,  # 传入模型
        idx=encoded_tensor,  # 起始 token id 张量
        max_new_tokens=10,  # 生成 10 个新 token
        context_size=GPT_CONFIG_124M["context_length"]  # 上下文窗口大小
    )
    print("Output:", out)  # 打印生成的 token id 序列
    print("Output length:", len(out[0]))  # 打印输出序列长度：输入长度 + 6

    decoded_text = tokenizer.decode(out.squeeze(0).tolist())  # 去掉 batch 维后解码为文本
    print(decoded_text)  # 打印最终生成的文本
