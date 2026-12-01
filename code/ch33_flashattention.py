"""第 33 章 FlashAttention：瓶颈是 HBM 读写；Algorithm 1 把 Q、K、V 切块搬进 SRAM，块内算完、按 online softmax 合并，
S、P 从不写回 HBM；反向只存 O 和 logsumexp，重算 P。这里用 NumPy 写出循环结构，并按公式数 HBM 读写量。

讲义：beyond-transformer/notes/lessons/33-flashattention.md
运行：uv run python ch33_flashattention.py
真正的速度来自 CUDA kernel（见《从 CUDA 到 Tensor Core》第 22 章）；这里只核对“结果一样、搬运少多少”。
"""

import math

import numpy as np


def standard_attention(q, k, v):
    s = q @ k.T
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p @ v, s, p


def flash_forward(q, k, v, br, bc):
    """Algorithm 1（外层循环 K、V 块，内层循环 Q 块）。返回 O 和每行的 logsumexp L = m + log ℓ（FA2 只存它）。"""
    n, d = q.shape
    o, l, m = np.zeros((n, d)), np.zeros(n), np.full(n, -np.inf)
    for j in range(0, n, bc):
        kj, vj = k[j:j + bc], v[j:j + bc]                                  # 第 6 行：K_j、V_j 搬进 SRAM
        for i in range(0, n, br):
            qi, oi, li, mi = q[i:i + br], o[i:i + br], l[i:i + br], m[i:i + br]   # 第 8 行
            s = qi @ kj.T                                                   # 第 9 行：只在片上
            mt = s.max(-1)
            pt = np.exp(s - mt[:, None])
            lt = pt.sum(-1)                                                 # 第 10 行
            mn = np.maximum(mi, mt)
            ln = np.exp(mi - mn) * li + np.exp(mt - mn) * lt                 # 第 11 行
            o[i:i + br] = ((li * np.exp(mi - mn))[:, None] * oi + np.exp(mt - mn)[:, None] * (pt @ vj)) / ln[:, None]  # 第 12 行
            l[i:i + br], m[i:i + br] = ln, mn                               # 第 13 行
    return o, m + np.log(l)


def recompute_p(q, k, lse, rows, cols):
    """反向时重算：P_ij = exp(S_ij − L_i)，只要 Q、K 和每行一个 L。"""
    return np.exp(q[rows] @ k[cols].T - lse[rows][:, None])


def hbm_standard(n, d):
    """Algorithm 0 的元素读写：读 Q、K 写 S；读 S 写 P；读 P、V 写 O。= 4Nd + 4N²（这里 Q、K 各 Nd，O 写 Nd，V 读 Nd）。"""
    return 2 * n * d + n * n + n * n + n * n + n * n + n * d + n * d


def hbm_flash(n, d, m_sram):
    """Algorithm 1：B_c = ⌈M/4d⌉，B_r = min(B_c, d)。K、V 各读一遍（2Nd）；外层每一块 K_j 都要把 Q、O 读一遍、O 写一遍（3Nd），
    外加 ℓ、m 的读写（4N）。共 2Nd + T_c·(3Nd + 4N)，T_c = ⌈N/B_c⌉。"""
    bc = math.ceil(m_sram / (4 * d))
    tc = math.ceil(n / bc)
    return 2 * n * d + tc * (3 * n * d + 4 * n), bc, min(bc, d), tc


def hbm_flash2(n, d, br):
    """FlashAttention-2 的循环顺序（外层 Q 块、内层 K、V 块）：Q 读一遍、O 写一遍、K 和 V 每个 Q 块读一遍。"""
    tr = math.ceil(n / br)
    return 2 * n * d + tr * 2 * n * d


def main():
    rng = np.random.default_rng(0)
    n, d = 256, 32
    q, k, v = (rng.normal(size=(n, d)) / d**0.25 for _ in range(3))
    ref, s, p = standard_attention(q, k, v)

    print("第一步 标准实现：S、P 都要写回 HBM")
    print(f"  N = {n}：S、P 各 {n * n:,} 个数；Q、K、V、O 各 {n * d:,} 个数")

    print("\n第二步 Algorithm 1：分块 + online softmax")
    o, lse = flash_forward(q, k, v, br=32, bc=64)
    print(f"  B_r = 32、B_c = 64：和标准实现的最大误差 {np.abs(o - ref).max():.1e}")
    pr = recompute_p(q, k, lse, slice(0, 32), slice(64, 128))
    print(f"  反向重算一块 P（只用 Q、K 和每行的 logsumexp）：和存下来的 P 误差 {np.abs(pr - p[0:32, 64:128]).max():.1e}")

    print("\n第三步 数 HBM 读写（元素个数；d = 64，SRAM M = 49,152 个数 ≈ 96 KiB 的 fp16）")
    for nn in (1024, 4096, 16384):
        st = hbm_standard(nn, 64)
        fl, bc, br, tc = hbm_flash(nn, 64, 49152)
        f2 = hbm_flash2(nn, 64, 128)
        print(f"  N = {nn:>5}：标准 {st / 1e6:7.1f} M；FA1 {fl / 1e6:6.1f} M（B_c = {bc}、T_c = {tc}）；FA2 顺序 {f2 / 1e6:6.1f} M；"
              f"标准 / FA2 = {st / f2:.1f}×")
    print("  论文 Fig. 2（GPT-2 medium，前向 + 反向）：HBM 读写 40.3 GB → 4.4 GB，GFLOPs 66.6 → 75.2，时间 41.7 → 7.3 ms")


if __name__ == "__main__":
    main()
