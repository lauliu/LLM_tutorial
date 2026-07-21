from pathlib import Path
import re

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab                                                   #A
        self.int_to_str = {i:s for s,i in vocab.items()}                          #B

    def encode(self, text):                                                       #C
        # 按标点、双连字符或空白符切分文本，括号中的分组会保留分隔符本身
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        # 去除每个片段两端空白，并过滤掉空字符串
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        # 将每个 token 通过词汇表映射为对应的整数 ID
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):                                                        #D
        # 将 ID 序列先还原为 token 字符串，再用空格拼接成文本
        text = " ".join([self.int_to_str[i] for i in ids])

        # 去掉标点符号前面多余的空格，使输出更接近自然书写形式
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)                           #E
        return text


#A 将词汇表作为类属性存储，以方便在 encode 和 decode 方法中访问
#B 创建一个反向词汇表，将token ID 映射回原始的文本token
#C 将输入文本转换为token ID
#D 将token ID 还原为文本
#E 在指定的标点符号前去掉空格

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
    vocab_size = len(all_words)
    print(vocab_size)

    # 构建词表：token -> 整数 ID（从 0 开始递增）
    vocab = {token: integer for integer, token in enumerate(all_words)}
    # 预览词表前 50 项，检查映射是否正确
    for i, item in enumerate(vocab.items()):
        print(item)
        if i > 50:
            break

    # 用构建好的词表实例化 tokenizer，并进行编码-解码测试
    tokenizer = SimpleTokenizerV1(vocab)
    text = """"It's the last he painted, you know," Mrs. Gisburn said with pardonable pride."""
    ids = tokenizer.encode(text)
    print(ids)

    # 解码回文本，验证 encode/decode 是否互逆
    print(tokenizer.decode(ids))

    # 用一句新文本测试：会因 "Hello" 不在词表中而抛出 KeyError，提示需要 <|unk|> 等未知词处理
    text = "Hello, do you like tea?"
    print(tokenizer.encode(text))
