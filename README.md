# 从零手搓 LLM 教程

这是一个记录“从 0 到 1 搭建大语言模型”的学习型代码仓库。项目会按照 LLM 的核心构建流程逐步展开：从文本预处理、分词、训练样本构造开始，逐步走到嵌入层、注意力机制、Transformer Block、预训练、微调与推理。

当前仓库只有一个章节，但代码会持续补充。每个脚本都尽量保持小而清晰，重点不是一次性搭出完整框架，而是把 LLM 中容易抽象化的概念拆成可运行、可观察、可验证的小实验。

## 项目目标

- 用 Python 和 PyTorch 复现 LLM 的关键组件。
- 用渐进式代码理解 token、embedding、context window、next-token prediction 等基础概念。
- 保留足够多的注释和中间输出，方便把代码过程整理成博客或学习笔记。
- 后续逐章扩展，最终形成一个完整的小型 GPT 类模型实现。

## 当前进度

### Chapter 02: 文本预处理

当前章节聚焦 LLM 训练前的数据准备流程：

- 文本读取与正则切分
- 简单词表构建与 tokenizer 实现
- 未知 token 与特殊 token 处理
- BPE 分词过程观察
- token 序列到训练样本的滑动窗口构造
- PyTorch `Dataset` / `DataLoader` 封装
- token embedding 与 position embedding

对应代码位于：

```text
src/chapter_02_text_pre_process/
├── 01_text_split.py
├── 02_text_split_v2.py
├── 03_bpe_text.py
├── 04_tensor_input_output.py
├── 05_split_window.py
├── 06_embedding_token.py
└── 07_position_embedding.py
```

## 目录结构

```text
.
├── pyproject.toml
├── src/
│   └── chapter_02_text_pre_process/
│       ├── 01_text_split.py
│       ├── 02_text_split_v2.py
│       ├── 03_bpe_text.py
│       ├── 04_tensor_input_output.py
│       ├── 05_split_window.py
│       ├── 06_embedding_token.py
│       └── 07_position_embedding.py
└── text/
    └── the-verdict.txt
```

## 环境要求

项目使用 Python 3.12，并通过 `pyproject.toml` 管理依赖。

主要依赖：

- `torch`: 张量计算、Dataset、DataLoader、Embedding 层
- `tiktoken`: BPE tokenizer 与 GPT 系列编码器示例
- `numpy`: 后续数值实验预留

## 快速开始

推荐使用 `uv` 安装依赖并运行示例：

```bash
uv sync
```

运行某个章节脚本：

```bash
uv run python src/chapter_02_text_pre_process/01_text_split.py
```

也可以直接运行后续示例：

```bash
uv run python src/chapter_02_text_pre_process/03_bpe_text.py
uv run python src/chapter_02_text_pre_process/07_position_embedding.py
```

## 学习路线

后续计划按照一个 GPT 类模型的构建顺序继续补充：

1. 文本预处理与 tokenizer
2. token embedding 与 position embedding
3. attention 机制
4. multi-head attention
5. Transformer Block
6. GPT 模型主体
7. 预训练循环与 loss 计算
8. 文本生成与采样策略
9. 权重加载、评估与微调

## 说明

这个仓库更偏向学习和教学，不追求工程框架的一次性完整封装。代码中会保留大量打印、注释和中间变量，用来展示每一步数据形状、token ID、输入输出样本和嵌入向量是如何变化的。

随着章节增加，README 会继续补充每一章的知识点索引和运行说明。