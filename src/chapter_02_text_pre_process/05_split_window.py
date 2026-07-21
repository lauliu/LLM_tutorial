from pathlib import Path
from tiktoken._educational import *

# 本文件演示 LLM 训练中“滑动窗口”数据构造方式：
#   - 给定一段 token 序列，把前 N 个 token 作为输入 x，后移一位的 N 个 token 作为目标 y
#   - 这样模型学到的是“根据上下文预测下一个 token”的任务（next-token prediction）
#   - 同一个 context_size 窗口内会拆出多个 (context, target) 训练对，最大化数据利用率


if __name__ == '__main__':
    # 定位到项目根目录下的 text/the-verdict.txt，避免受运行时工作目录影响
    current_dir = Path(__file__).parent
    text_file = current_dir.parent.parent / "text" / "the-verdict.txt"
    with open(text_file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 用 GPT-4o 的 BPE 编码器把整篇文本编码为 token ID 序列
    tokenizer = tiktoken.encoding_for_model("gpt-4o")
    enc_text = tokenizer.encode(raw_text)
    # print(len(enc_text))

    # 丢掉前 50 个 token（通常是开头的版权/标题等噪声），让训练样本更干净
    enc_sample = enc_text[50:]
    print(len(enc_sample))
    # 解码回文本前 99 个字符，验证切片后内容是否符合预期
    dec_text = tokenizer.decode(enc_sample)
    print(dec_text[:99])

    # 构造一个 context_size=4 的训练样本：
    #   x = 前 4 个 token（模型输入）
    #   y = 后移一位的 4 个 token（预测目标）
    # 例如 enc_sample = [a, b, c, d, e, ...]
    #      x = [a, b, c, d]
    #      y = [b, c, d, e]   ← 每个位置上的目标就是 x 同位置的下一个 token
    context_size = 4
    x = enc_sample[:context_size]
    y = enc_sample[1:context_size + 1]
    print(f"x: {x}")
    print(f"y:    {y}")

    # 把上面的 (x, y) 拆成“逐步增长”的子样本，更直观地看到 next-token 预测任务：
    #   [a]            -> b
    #   [a, b]         -> c
    #   [a, b, c]      -> d
    #   [a, b, c, d]   -> e
    # 每一行就是一次“给定 context 预测下一个 token”的训练实例
    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(context, "---->", desired)

    # 同上，但把 token ID 解码回文本，便于人眼直观验证滑动窗口的语义对应关系
    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))