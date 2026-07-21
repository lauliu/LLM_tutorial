from pathlib import Path
import re

class SimpleTokenizerV2:
    def __init__(self, vocab):
        # str_to_int: token -> token ID 的正向映射
        self.str_to_int = vocab
        # int_to_str: token ID -> token 的反向映射，用于解码
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        # 按标点符号、双连字符、空白字符切分，保留分隔符
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        # 清理空白项
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        # 将词表中不存在的 token 替换为 <|unk|>
        preprocessed = [item if item in self.str_to_int
                        else "<|unk|>" for item in preprocessed]

        # 将每个 token 映射为对应的整数 ID
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        # 将整数 ID 序列还原为 token 文本，用空格拼接
        text = " ".join([self.int_to_str[i] for i in ids])
        # 去除标点符号前的多余空格，还原自然语言格式
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

if __name__ == '__main__':
    # 定位到项目根目录下的 text/the-verdict.txt，避免受运行时工作目录影响
    current_dir = Path(__file__).parent
    text_file = current_dir.parent.parent / "text" / "the-verdict.txt"
    with open(text_file, "r", encoding="utf-8") as f:
        raw_text = f.read()
    # 打印原始文本的字符总数及前 99 个字符，用于快速检查读取是否正确
    print("Total number of character:", len(raw_text))
    print(raw_text[:99])

    # 用正则切分原文：保留标点和双连字符作为独立 token
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    # 清理空白项，得到最终的 token 列表
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    # 查看 token 总数及前 30 个 token
    print(len(preprocessed))
    print(preprocessed[:30])

    # 对所有 token 去重并排序，构建词表的基础集合
    all_words = sorted(set(preprocessed))
    # 添加特殊未知词 token 到词表中
    all_words.extend(["<|endoftext|>", "<|unk|>"])
    vocab_size = len(all_words)
    print(vocab_size)

    # 构建词表：token -> 整数 ID（从 0 开始递增）
    vocab = {token: integer for integer, token in enumerate(all_words)}
    # 预览词表最后5项，检查新增的 <|endoftext|> 和 <|unk|> 特殊 token 是否映射正确
    for i, item in enumerate(list(vocab.items())[-5:]):
        print(item)


    # 用构建好的词表实例化 tokenizer，测试编码-解码流程
    tokenizer = SimpleTokenizerV2(vocab)
    text = """"It's the last he painted, you know," Mrs. Gisburn said with pardonable pride."""
    ids = tokenizer.encode(text)
    print(ids)

    # 解码回文本，验证 encode / decode 是否互为逆操作
    print(tokenizer.decode(ids))

    # 拼接两段文本，中间用 <|endoftext|> 分隔，模拟多段文本输入场景
    # <|unk|> 会替换 Hello、palace 等不在词表中的词，<|endoftext|> 视为普通 token
    text1 = "Hello, do you like tea?"
    text2 = "In the sunlit terraces of the palace."
    text = " <|endoftext|> ".join((text1, text2))
    print(tokenizer.encode(text))
    print(tokenizer.decode(tokenizer.encode(text)))
