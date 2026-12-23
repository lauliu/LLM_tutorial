# 从零手搓 LLM：用 PyTorch 搭建 GPT

输入 `Hello, I am`，GPT 怎么决定下一个 token？这套教程用 27 个 Python 脚本拆解这个过程：先把文本变成模型能处理的向量，再用注意力机制汇集上下文，最后搭建 GPT，逐个生成新 token。

目前已实现第 2～4 章，覆盖数据准备、模型前向传播和贪心解码。**生成示例使用随机初始化的权重**，没有经过预训练，也没有加载 GPT-2 权重。即使输出不连贯，你仍然可以从中观察模型如何预测并追加下一个 token。

## 快速开始

准备 Python 3.12 或更高版本和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在仓库根目录执行：

```bash
uv sync
uv run python src/chapter_02_text_pre_process/02_text_split_v2.py
```

这个脚本读取仓库自带的 [《The Verdict》](text/the-verdict.txt)，用正则表达式切分文本并构建词表。对比 [第一版分词器](src/chapter_02_text_pre_process/01_text_split.py)：第一版遇到词表外的 `Hello` 会报 `KeyError`，第二版则用 `<|unk|>` 代替未知词，继续编码。

后续使用 `tiktoken` 的示例首次运行时可能需要联网下载分词器数据。

如果想先看模型如何续写，可以直接运行：

```bash
uv run python src/chapter_04_gpt_model/10_gen_text.py
```

脚本会打印提示词的 token ID、输入张量形状、生成后的 ID 序列和解码文本。对照 `encoded` 和 `Output`：`Hello, I am` 的 4 个 token 保留在开头，末尾多出 10 个新 token，因此会看到 `Output length: 14`。

## 按章节学习

每章的脚本按编号递进。下面三个实验可以单独运行，使用的样本和维度各不相同。

### [第 2 章 · 从文本到输入向量](src/chapter_02_text_pre_process/)

先实现简单的分词器，处理未知词和特殊标记，再观察 BPE 如何切分文本。接着用滑动窗口构造样本，通过 PyTorch 的 `Dataset` 和 `DataLoader` 组成批次。

```bash
uv run python src/chapter_02_text_pre_process/07_position_embedding.py
```

重点看两处输出：

- **输入与目标**：如果输入是 `[a, b, c, d]`，目标就是 `[b, c, d, e]`。目标向后错开一位，让每个位置都有一个要预测的 token。
- **嵌入形状**：输入的 `(8, 4)` 表示每批 8 条序列、每条 4 个 token。查表后得到 `(8, 4, 256)`，再加上形状为 `(4, 256)` 的位置向量。每条序列共享同一组位置向量，输出形状不变。

### [第 3 章 · 从点积到多头注意力](src/chapter_03_attention/)

先用点积计算注意力分数，再用归一化后的权重对向量求加权和。接下来引入可训练的 Query、Key、Value 投影，加入因果掩码和 Dropout，最后把单头计算扩展到多头。

```bash
uv run python src/chapter_03_attention/10_multi_head_attention.py
```

示例把 `(2, 6, 3)` 的输入送入两个注意力头，得到 `(2, 6, 2)` 的上下文向量。这里的最后一维是两个头合并后的总宽度。想看模型如何避免偷看答案，可以回到 [因果注意力示例](src/chapter_03_attention/06_causal_attention.py)，观察掩码如何让每个位置只关注自己和之前的 token。

### [第 4 章 · 从 Transformer Block 到文本生成](src/chapter_04_gpt_model/)

从 GPT 骨架开始，分别实现层归一化、GELU、前馈网络和残差连接，再把它们与多头注意力组装成 [Transformer Block](src/chapter_04_gpt_model/08_transformer_block.py)。

```bash
uv run python src/chapter_04_gpt_model/09_gpt_model.py
```

示例使用 12 层 Transformer、12 个注意力头和 768 维嵌入，上下文窗口为 1,024 个 token。输入两条各含 4 个 token 的序列后，输出形状为 `(2, 4, 50257)`：每个位置都为词表中的 50,257 个候选 token 给出一个分数（logit）。

[文本生成脚本](src/chapter_04_gpt_model/10_gen_text.py) 只取最后一个位置的分数 `logits[:, -1, :]`，用 `softmax` 转成概率，再用 `argmax` 选出概率最高的 token。把它追加到输入末尾，重复这个过程，就是贪心解码。

## 可选：绘制激活函数曲线

第 4 章的两个绘图脚本需要 `matplotlib`。它不在默认依赖中，可以用 `uv run --with` 临时加载，无需修改项目配置：

```bash
uv run --with matplotlib python src/chapter_04_gpt_model/04_gelu_relu_show.py
uv run --with matplotlib python src/chapter_04_gpt_model/05_gelu.py
```
