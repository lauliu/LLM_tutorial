"""第 4 章示例 8：Transformer 块（TransformerBlock）整合示例。

TransformerBlock 由两个 Pre-LayerNorm 子层组成，每个子层都带残差连接：
    1) LayerNorm -> 多头因果注意力(MultiHeadAttention) -> Dropout -> 加残差
    2) LayerNorm -> 前馈网络(FeedForward)               -> Dropout -> 加残差
本脚本组装该模块并打印输入、输出张量的形状，验证信息流维度不变。
"""

import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于构建 Linear / Dropout / Module 等组件
from torch.nn import GELU  # 从 torch.nn 直接导入官方 GELU 激活函数


class MultiHeadAttention(nn.Module):  # 定义多头注意力模块，继承 nn.Module
    """多头注意力机制（Multi-Head Attention）。

    参数:
        d_in:           输入嵌入维度
        d_out:          输出嵌入维度（需能被 num_heads 整除）
        context_length: 支持的最大序列长度（用于构建因果掩码）
        dropout:        作用在注意力权重上的 Dropout 比例
        num_heads:      注意力头数
        qkv_bias:       Q/K/V 投影层是否带偏置，默认 False
    """

    def __init__(self, d_in, d_out,  # 构造方法，接收输入维度、输出维度等超参数
                 context_length, dropout, num_heads, qkv_bias=False):  # 其余超参数：上下文长度、dropout、头数、是否带偏置
        super().__init__()  # 调用父类 nn.Module 的初始化
        # d_out 必须能被头数整除，否则无法均分给每个头
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"  # 断言整除关系，不满足直接报错
        self.d_out = d_out  # 保存输出维度，拼接后 view 时要用
        self.num_heads = num_heads  # 保存注意力头数
        # 每个头的维度：d_out 均分给 num_heads 个头
        self.head_dim = d_out // num_heads  # 计算每个头的向量维度
        # Q、K、V 投影层：d_in -> d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)  # Query 线性投影层
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)  # Key 线性投影层
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)  # Value 线性投影层
        # 输出投影层：融合拼接后各头的信息
        self.out_proj = nn.Linear(d_out, d_out)  # 拼接所有头后再做一次线性变换
        self.dropout = nn.Dropout(dropout)  # 作用在注意力权重上的 Dropout
        # 因果掩码：上三角（对角线以上）为 1，阻止 token 关注未来的 token
        # register_buffer：随模型保存/加载、随 .to() 移动设备，但不参与梯度更新
        self.register_buffer(  # 注册一个不参与训练的 buffer
            'mask',  # buffer 名称
            torch.triu(torch.ones(context_length, context_length), diagonal=1)  # 生成上三角(对角线以上为1)掩码
        )  # 结束 register_buffer 调用

    def forward(self, x):  # 前向传播：计算多头因果注意力
        """前向传播：计算多头因果注意力。

        输入 x: (batch_size, num_tokens, d_in)
        返回:   (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape  # 解包输入形状：批大小、序列长度、输入维度

        # 1. 线性投影: (b, num_tokens, d_in) -> (b, num_tokens, d_out)
        keys = self.W_key(x)  # 计算 Key 投影
        queries = self.W_query(x)  # 计算 Query 投影
        values = self.W_value(x)  # 计算 Value 投影

        # 2. 拆分多头: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)  # 把 Key 拆成多头形状
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)  # 把 Value 拆成多头形状
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)  # 把 Query 拆成多头形状

        # 3. 交换维度: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        #    把头维度提前，使后续矩阵乘法在每个头内部独立进行（批次化并行）
        keys = keys.transpose(1, 2)  # 交换序列维与头维，让头维在前
        queries = queries.transpose(1, 2)  # 交换序列维与头维
        values = values.transpose(1, 2)  # 交换序列维与头维

        # 4. 注意力分数（点积）: (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)  # Q 与 K^T 矩阵乘得注意力分数
        # 掩码截取到当前序列长度并转为布尔型
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]  # 取当前序列长度对应的掩码并转布尔

        # 5. 应用因果掩码: 未来位置的分数置为 -inf，softmax 后权重为 0
        attn_scores.masked_fill_(mask_bool, -torch.inf)  # 就地填充：掩码为 True 的位置置为 -inf

        # 6. 缩放 + softmax：除以 sqrt(head_dim) 防止点积过大导致 softmax 梯度消失
        attn_weights = torch.softmax(  # 在最后一维(被关注的 token 维)做 softmax 归一化
            attn_scores / keys.shape[-1] ** 0.5, dim=-1)  # 先除以 sqrt(head_dim) 缩放，再 softmax
        # 对注意力权重应用 Dropout（训练时随机丢弃部分注意力连接）
        attn_weights = self.dropout(attn_weights)  # 对注意力权重做 Dropout

        # 7. 加权求和: (b, num_heads, num_tokens, head_dim)
        #    再转置回 (b, num_tokens, num_heads, head_dim)，为拼接做准备
        context_vec = (attn_weights @ values).transpose(1, 2)  # 权重加权 V，再转置回原头序

        # 8. 拼接所有头: (b, num_tokens, num_heads, head_dim) -> (b, num_tokens, d_out)
        #    transpose 后内存不连续，需先 contiguous() 才能 view
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)  # 先连续化再拼回 d_out
        # 9. 输出投影：融合各头信息
        context_vec = self.out_proj(context_vec)  # 通过输出投影层融合各头表示
        return context_vec  # 返回注意力输出


class FeedForward(nn.Module):  # 定义前馈网络（FFN），继承 nn.Module
    """先升维到 4 倍，经过 GELU 后再降维回 emb_dim 的两层 MLP。"""

    def __init__(self, cfg):  # 构造方法，cfg 为含模型超参数的字典
        super().__init__()  # 调用父类 nn.Module 的初始化
        emb_dim = cfg["emb_dim"]  # 取出词向量维度(输入/输出的特征维)
        self.layers = nn.Sequential(  # 用 Sequential 顺序串联三层子模块
            nn.Linear(emb_dim, 4 * emb_dim),  # 第一层：线性投影，把维度从 emb_dim 升到 4 * emb_dim
            GELU(),  # 第二层：GELU 非线性激活（逐元素，不改变形状）
            nn.Linear(4 * emb_dim, emb_dim),  # 第三层：线性投影，把维度从 4 * emb_dim 降回 emb_dim
        )  # 结束 Sequential 定义

    def forward(self, x):  # 前向传播，x 形状为 (..., emb_dim)
        return self.layers(x)  # 依次经过 升维 -> GELU -> 降维，输出形状与输入一致


class LayerNorm(nn.Module):  # 定义 LayerNorm 类，继承 nn.Module 以便被当作网络层使用
    """自定义层归一化：标准化 + 可学习的缩放与平移。"""

    def __init__(self, emb_dim):  # 构造方法，emb_dim 是特征维度(每个 token 的向量长度)
        super().__init__()  # 调用父类 nn.Module 的初始化，注册子模块与参数必需
        self.eps = 1e-5  # 极小常数，防止方差为 0 或过小时除零导致数值不稳定
        self.scale = nn.Parameter(torch.ones(emb_dim))  # 可学习的缩放参数 γ，初始化为全 1
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # 可学习的平移参数 β，初始化为全 0

    def forward(self, x):  # 前向传播，x 的形状为 (..., emb_dim)
        mean = x.mean(dim=-1, keepdim=True)  # 沿特征维求每个 token 的均值，形状 (..., 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 求每个 token 的方差(除以 N)，形状 (..., 1)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)  # 标准化：减均值再除以标准差(加 eps 防除零)
        return self.scale * norm_x + self.shift  # 做缩放与平移，保持模型的表达能力


class TransformerBlock(nn.Module):  # 定义 Transformer 块，整合注意力与前馈网络
    """一个 Transformer Block：两个 Pre-LayerNorm 子层 + 残差连接。"""

    def __init__(self, cfg):  # 构造方法，cfg 为含模型超参数的字典
        super().__init__()  # 调用父类 nn.Module 的初始化
        self.att = MultiHeadAttention(  # 创建多头因果注意力子模块
            d_in=cfg["emb_dim"],  # 输入维度 = 词向量维度
            d_out=cfg["emb_dim"],  # 输出维度 = 词向量维度
            context_length=cfg["context_length"],  # 上下文最大长度
            num_heads=cfg["n_heads"],  # 注意力头数
            dropout=cfg["drop_rate"],  # 注意力权重上的 Dropout 比例
            qkv_bias=cfg["qkv_bias"],  # Q/K/V 投影层是否带偏置
        )  # 结束注意力模块构造
        self.ff = FeedForward(cfg)  # 创建前馈网络子模块
        self.norm1 = LayerNorm(cfg["emb_dim"])  # 第一个子层之前的 LayerNorm
        self.norm2 = LayerNorm(cfg["emb_dim"])  # 第二个子层之前的 LayerNorm
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])  # 残差相加前的 Dropout

    def forward(self, x):  # 前向传播，x 形状为 (b, num_tokens, emb_dim)
        # 第一个子层：Pre-LayerNorm + 多头因果注意力 + 残差连接
        shortcut = x  # 保存输入，供残差短路使用
        x = self.norm1(x)  # Pre-LayerNorm：先归一化
        x = self.att(x)  # 多头因果注意力
        x = self.drop_shortcut(x)  # Dropout
        x = x + shortcut  # 残差连接：把原始输入加回来
        # 第二个子层：Pre-LayerNorm + 前馈网络 + 残差连接
        shortcut = x  # 保存当前输出，供第二个残差短路使用
        x = self.norm2(x)  # Pre-LayerNorm：先归一化
        x = self.ff(x)  # 前馈网络
        x = self.drop_shortcut(x)  # Dropout
        x = x + shortcut  # 残差连接：把本子层输入加回来
        return x  # 返回 Transformer 块输出，形状与输入一致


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
    x = torch.rand(2, 4, 768)  # 构造输入张量 (batch=2, seq_len=4, emb_dim=768)
    block = TransformerBlock(GPT_CONFIG_124M)  # 使用配置实例化一个 Transformer 块
    output = block(x)  # 前向传播，得到块输出

    print(f"Input  shape (输入形状):  {tuple(x.shape)}")  # 打印输入张量形状
    print(f"Output shape (输出形状): {tuple(output.shape)}")  # 打印输出张量形状（应与输入一致）
