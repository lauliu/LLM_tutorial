"""第 4 章示例 2：层归一化（Layer Normalization）。

LayerNorm 对每个 token 的特征向量独立做标准化：
    x_norm = (x - mean) / sqrt(var + eps)
使每个 token 的表示均值为 0、方差为 1，从而稳定训练、加快收敛。
本示例先用一个小网络产生输出，再手动实现 LayerNorm 并验证归一化效果。
"""

import torch  # 导入 PyTorch 主库，用于张量运算
import torch.nn as nn  # 导入神经网络模块，用于构建线性层等组件

if __name__ == '__main__':  # 仅当本文件作为脚本直接运行时才执行下面的代码
    # ------------------------------------------------------------------
    # 1. 构造一个小网络，得到待归一化的张量
    # ------------------------------------------------------------------
    torch.manual_seed(123)  # 固定随机种子，保证每次运行结果可复现
    # batch_example: 2 个样本，每个样本 5 维特征
    batch_example = torch.randn(2, 5)  # 生成形状为 (2, 5) 的随机输入张量（标准正态分布）
    # Linear(5 -> 6) + ReLU：把特征映射到 6 维并做非线性
    layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())  # 线性层(5→6) + ReLU 激活函数组成的小网络
    out = layer(batch_example)  # 把输入喂给网络，得到形状为 (2, 6) 的输出张量
    print(f"out (线性层 + ReLU 的输出, 形状 {tuple(out.shape)}):\n", out)  # 打印网络输出及其形状

    # ------------------------------------------------------------------
    # 2. 计算每个样本（每一行）的均值和方差
    # dim=-1 表示沿特征维度统计，keepdim=True 保持 (2, 1) 形状便于广播
    # ------------------------------------------------------------------
    mean = out.mean(dim=-1, keepdim=True)  # 沿最后一个维度(特征维)求每行均值，并保留维度便于广播
    # 求每行方差：unbiased=False 表示使用有偏方差（除以 N 而不是 N-1）；
    # 这里 N 是该 token 的特征维度数。LayerNorm 采用总体方差(除以 N)，因为
    # 归一化针对的就是这组特征本身，而不是从更大总体中抽样估计，
    # 所以不需要贝塞尔校正(N-1)，这样计算出的方差与网络实际输入分布一致。
    var = out.var(dim=-1, keepdim=True, unbiased=False)  # 求每行方差，unbiased=False 表示使用有偏方差
    print(f"mean (每行的均值, 形状 {tuple(mean.shape)}):\n", mean)  # 打印每行均值
    print(f"var (每行的方差, 形状 {tuple(var.shape)}):\n", var)  # 打印每行方差

    # ------------------------------------------------------------------
    # 3. 手动做 LayerNorm：减去均值、除以标准差
    # eps 防止方差为 0 时除零；这里先略去 eps 观察基本效果
    # ------------------------------------------------------------------
    out_norm = (out - mean) / torch.sqrt(var)  # 减去均值再除以标准差(方差开方)，完成归一化
    print(f"out_norm (LayerNorm 后的输出, 形状 {tuple(out_norm.shape)}):\n", out_norm)  # 打印归一化后的输出

    # ------------------------------------------------------------------
    # 4. 验证归一化效果：每行均值约为 0，方差约为 1
    # ------------------------------------------------------------------
    norm_mean = out_norm.mean(dim=-1, keepdim=True)  # 重新计算归一化后每行的均值，用于验证
    norm_var = out_norm.var(dim=-1, keepdim=True, unbiased=False)  # 重新计算归一化后每行的方差，用于验证
    torch.set_printoptions(sci_mode=False)  # 关闭科学计数法显示，便于肉眼观察接近 0/1 的数值
    print(f"norm_mean (归一化后每行的均值, 形状 {tuple(norm_mean.shape)}):\n", norm_mean)  # 打印归一化后的均值
    print(f"norm_var (归一化后每行的方差, 形状 {tuple(norm_var.shape)}):\n", norm_var)  # 打印归一化后的方差
