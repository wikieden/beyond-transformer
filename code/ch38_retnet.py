"""第 38 章 RetNet：同一个 retention 有三种算法——并行 (QKᵀ ⊙ D)V、循环 S_n = γS_{n−1} + K_nᵀV_n、
分块（块内并行、块间循环）。D_nm = γ^{n−m}（n ≥ m），把因果 mask 和按距离衰减合成一张表。

讲义：beyond-transformer/notes/lessons/38-retnet.md
运行：uv run python ch38_retnet.py
这里去掉了 xPos 旋转（e^{inθ}）和 GroupNorm，只看三种形式是否相等。
"""

import numpy as np


def decay_mask(n, g):
    i, j = np.indices((n, n))
    return np.where(i >= j, g ** (i - j).astype(float), 0.0)


def parallel(q, k, v, g):
    """式 (5)。"""
    return (q @ k.T * decay_mask(len(q), g)) @ v


def recurrent(q, k, v, g):
    """式 (6)。"""
    s = np.zeros((q.shape[1], v.shape[1]))
    out = []
    for qn, kn, vn in zip(q, k, v):
        s = g * s + np.outer(kn, vn)
        out.append(qn @ s)
    return np.array(out)


def chunkwise(q, k, v, g, b):
    """式 (7)：块内 (Q K ᵀ⊙ D)V；块间用上一块留下的 R，乘 ξ_j = γ^{j+1}（块内第 j 个位置离上一块末尾的距离）。"""
    n = len(q)
    r = np.zeros((q.shape[1], v.shape[1]))
    out = []
    xi = g ** (np.arange(b) + 1.0)
    for i in range(0, n, b):
        qi, ki, vi = q[i:i + b], k[i:i + b], v[i:i + b]
        inner = (qi @ ki.T * decay_mask(len(qi), g)) @ vi
        cross = (qi @ r) * xi[:len(qi), None]
        out.append(inner + cross)
        zeta = g ** (len(qi) - np.arange(len(qi)) - 1.0)                 # ζ_j = γ^{B−j−1}：到块末尾还要衰减几步
        r = ki.T @ (vi * zeta[:, None]) + g ** len(qi) * r
    return np.concatenate(out)


def head_gammas(h):
    """式 (8)：γ = 1 − 2^{−5−arange(0, h)}。有效记忆长度 ≈ 1/(1 − γ)。"""
    g = 1 - 2.0 ** (-5 - np.arange(h))
    return g, 1 / (1 - g)


def costs(n, d, b):
    """乘加次数（一个头）：并行 ∝ N²d；循环 ∝ N d²（每步更新 d×d 状态）；分块 ∝ N b d + N d²。"""
    return 2 * n * n * d, 2 * n * d * d, 2 * n * b * d + 2 * n * d * d


def main():
    rng = np.random.default_rng(0)
    n, d, g = 16, 4, 0.9
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))

    print("第一步 并行 = 循环 = 分块")
    p, r, c = parallel(q, k, v, g), recurrent(q, k, v, g), chunkwise(q, k, v, g, 4)
    print(f"  N = {n}、γ = {g}：并行 vs 循环 {np.abs(p - r).max():.1e}；并行 vs 分块（B = 4） {np.abs(p - c).max():.1e}")
    print(f"  D 的第 4 行（γ^{{n−m}}）：{np.round(decay_mask(6, g)[4], 3).tolist()}")

    print("\n第二步 多尺度：每个头一个 γ（h = 8）")
    gs, mem = head_gammas(8)
    for i, (gi, mi) in enumerate(zip(gs, mem)):
        print(f"  头 {i}：γ = {gi:.6f}，有效记忆 ≈ {mi:.0f} 个 token")

    print("\n第三步 三种形式的计算量（d = 64，B = 64）")
    for nn in (2048, 8192):
        a, b_, c_ = costs(nn, 64, 64)
        print(f"  N = {nn}：并行 {a / 1e9:.2f} G，循环 {b_ / 1e9:.2f} G（但要一步步走），分块 {c_ / 1e9:.2f} G（块内能用矩阵乘）")


if __name__ == "__main__":
    main()
