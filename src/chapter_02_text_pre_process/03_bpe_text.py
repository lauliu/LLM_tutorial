from importlib.metadata import version
from tiktoken._educational import *

# 本文件演示 BPE（Byte Pair Encoding）分词器：
#   1. 用 educational 版 SimpleBytePairEncoding 可视化 BPE 合并过程
#   2. 基于 cl100k_base 扩展自定义特殊 token，构建一个 GPT-4 风格的编码器
#   3. 输出 token ID -> token 文本的词表映射
#   4. 对样例文本做 encode / decode 验证
#   5. 加载 GPT-4o 官方编码器（仅用于对比）

if __name__ == '__main__':
    print("tiktoken version:", version("tiktoken"))


    # 用 educational 版 BPE 包装 cl100k_base，可视化 GPT-4 的编码过程
    # SimpleBytePairEncoding.encode 默认 visualise="colour"，会在终端打印彩色输出：
    #   - 每一行代表 BPE 的一次合并步骤的快照
    #   - 每个颜色块 = 一个当前 token，颜色仅用于区分相邻 token 边界，无语义
    #   - 随着合并推进，颜色块从多变少，最终无法再合并时停止
    # 关闭可视化可传 visualise=None 或 visualise="simple"
    enc1 = SimpleBytePairEncoding.from_tiktoken("cl100k_base")

    print("\n=== cl100k_base 编码过程可视化 ===")
    print(enc1.encode("hello world aaaaaaaaaaaa"))
    print("\n=== GPT-4 编码对比 ===")
    # 加载 GPT-4o 官方编码器（仅用于对比生成的tokenID，本质其实类似）
    tokenizer = tiktoken.encoding_for_model("gpt-4o")
    print(tokenizer.encode("hello world aaaaaaaaaaaa"))

    # 基于 cl100k_base 扩展自定义特殊 token：
    # <|im_start|> / <|im_end|> 是 ChatML 格式用于标记对话轮次起止的特殊 token
    # 修改特殊 token 集合时，name 必须改名以避免与官方编码器混淆
    cl100k_base = tiktoken.get_encoding("cl100k_base")
    enc = tiktoken.Encoding(
        name="cl100k_im",
        pat_str=cl100k_base._pat_str,
        mergeable_ranks=cl100k_base._mergeable_ranks,
        special_tokens={
            **cl100k_base._special_tokens,
            "<|im_start|>": 100264,
            "<|im_end|>": 100265
        }
    )

    # 输出 BPE 词表中的 token ID -> token 文本键值对
    print("\n=== BPE 词表：Token ID -> Token 键值对 ===")

    # 词表由两部分组成：
    #   - _mergeable_ranks: dict[bytes, int]，BPE 学到的可合并 token（普通子词）
    #   - _special_tokens:  dict[str, int]，  人为定义的特殊标记（如 <|endoftext|>）
    id_to_text = {}
    for token_bytes, token_id in enc._mergeable_ranks.items():
        # bytes 解码为字符串，无效 UTF-8 用替换字符代替
        id_to_text[token_id] = token_bytes.decode("utf-8", errors="replace")
    for token_str, token_id in enc._special_tokens.items():
        id_to_text[token_id] = token_str

    sorted_ids = sorted(id_to_text.keys())
    print(f"词表总大小: {len(sorted_ids)} 个 token\n")

    # 低 ID 区（前 30 个）：BPE 词表的基础层，主要是单字节字符（ASCII 标点、数字、字母）
    # BPE 训练时先为每个字节值（0-255）分配 ID，再按合并优先级递增分配后续 ID
    print("--- 低 ID 区（前 30 个）---")
    for tid in sorted_ids[:30]:
        print(f"  {tid}: {repr(id_to_text[tid])}")

    # 高 ID 区（后 10 个）：训练后期才合并出的长 token，以及人为追加的特殊 token
    print("\n--- 高 ID 区（后 10 个）---")
    for tid in sorted_ids[-10:]:
        print(f"  {tid}: {repr(id_to_text[tid])}")


    # 编码-解码验证：
    # allowed_special="all" 表示允许文本中的 <|endoftext|> 等特殊 token 被识别为单个 token
    # 否则默认会把特殊 token 当普通文本拆成多个子词
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
    integers = enc.encode(text, allowed_special="all")
    print(integers)
    print(enc.decode(integers))

    # 编码-解码验证：中文文本
    text = "你好，你喜欢茶吗？ <|endoftext|> 在某个不知名地方的阳光照耀下的梯田上。"
    integers = enc.encode(text, allowed_special="all")
    print(integers)
    print(enc.decode(integers))

