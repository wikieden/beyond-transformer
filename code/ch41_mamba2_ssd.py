"""第 41 章 Mamba-2（SSD）：A 简化成“标量 × 单位阵”以后，SSM 的输出 y = Mx，M = L ∘ (CBᵀ)，
L_ji = a_j·…·a_{i+1}（下三角的衰减 mask，1-半可分）。这正是“带衰减 mask 的线性注意力”：C ↔ Q，B ↔ K，x ↔ V。
同一个 M 可以按递推（线性）、按整张矩阵（二次）、或分块（块内矩阵、块间传状态）来乘。

讲义：beyond-transformer/notes/lessons/41-mamba2-ssd.md
运行：uv run python ch41_mamba2_ssd.py
"""

import numpy as np


def make(t=16, n=2, p=3, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.6, 1.0, t)                 # 每步一个标量衰减 a_t ∈ (0, 1]
    b = rng.normal(size=(t, n))                  # B_t：写入（像 K）
    c = rng.normal(size=(t, n))                  # C_t：读出（像 Q）
    x = rng.normal(size=(t, p))                  # x_t：P 维（像 V，一个头）
    return a, b, c, x


def recurrent(a, b, c, x):
    """线性形式：h_t = a_t h_{t−1} + B_t x_tᵀ（N × P 的状态），y_t = C_tᵀ h_t。"""
    h = np.zeros((b.shape[1], x.shape[1]))
    ys = []
    for at, bt, ct, xt in zip(a, b, c, x):
        h = at * h + np.outer(bt, xt)
        ys.append(ct @ h)
    return np.array(ys)


def mask_l(a):
    """L_ji = a_j · … · a_{i+1}（j ≥ i），对角线是 1，上三角是 0。用 log 累加算（Listing 1 的 segsum）。"""
    cs = np.cumsum(np.log(a))
    seg = cs[:, None] - cs[None, :]
    return np.where(np.tril(np.ones((len(a), len(a)), bool)), np.exp(seg), 0.0)


def quadratic(a, b, c, x):
    """对偶（二次）形式：M = L ∘ (C Bᵀ)，Y = M X。去掉 softmax、乘一个衰减 mask 的注意力。"""
    return (mask_l(a) * (c @ b.T)) @ x


def chunked(a, b, c, x, q=4):
    """SSD 分块算法（§6）：对角块用二次形式；块间用每块末尾的状态（低秩部分）递推传下去。"""
    t = len(a)
    h = np.zeros((b.shape[1], x.shape[1]))
    out = []
    for s in range(0, t, q):
        aa, bb, cc, xx = a[s:s + q], b[s:s + q], c[s:s + q], x[s:s + q]
        decay_in = np.cumprod(aa)                                   # 从块起点前一刻到块内第 j 步的衰减
        y_diag = (mask_l(aa) * (cc @ bb.T)) @ xx                   # 对角块
        y_off = (cc @ h) * decay_in[:, None]                        # 上一块留下的状态
        out.append(y_diag + y_off)
        tail = decay_in[-1] / decay_in                              # 块内第 i 步写入的，到块末还要衰减多少
        h = decay_in[-1] * h + (bb * tail[:, None]).T @ xx
    return np.concatenate(out)


def offdiag_rank(a, b, c, j0, i1):
    """半可分：下三角里任意一块（行 ≥ j0、列 < i1，j0 ≥ i1）的秩 ≤ N。"""
    m = mask_l(a) * (c @ b.T)
    return int(np.linalg.matrix_rank(m[j0:, :i1], tol=1e-9))


def special_cases(t=6):
    """a ≡ 1：L 就是因果 mask（线性注意力）；a ≡ γ：L_ji = γ^{j−i}（RetNet 的 D）。"""
    return mask_l(np.ones(t)), mask_l(np.full(t, 0.9))


def costs(t, n, p, q):
    """乘加次数（一个头）：二次形式 ∝ T²(N + P)；递推 ∝ T·N·P；SSD 分块 ∝ T·Q·(N + P) + T·N·P。"""
    return t * t * (n + p), t * n * p, t * q * (n + p) + 2 * t * n * p


def main():
    a, b, c, x = make()
    print("第一步 递推 = 整张矩阵")
    r, m = recurrent(a, b, c, x), quadratic(a, b, c, x)
    print(f"  T = 16、N = 2、P = 3：递推 vs M = L ∘ (CBᵀ) 最大误差 {np.abs(r - m).max():.1e}")
    print(f"  L 的第 3 行前 4 个：{np.round(mask_l(a)[3, :4], 3).tolist()}（= a₃a₂a₁、a₃a₂、a₃、1）")

    print("\n第二步 M 是半可分矩阵")
    for j0, i1 in [(8, 8), (4, 4), (12, 6)]:
        print(f"  下三角里行 ≥ {j0}、列 < {i1} 的一块（{16 - j0}×{i1}）：秩 = {offdiag_rank(a, b, c, j0, i1)}（N = 2）")
    l1, lg = special_cases()
    print(f"  a ≡ 1 时 L 的第 3 行：{l1[3].tolist()}（因果 mask：线性注意力）")
    print(f"  a ≡ 0.9 时 L 的第 3 行：{np.round(lg[3], 3).tolist()}（RetNet 的 D）")

    print("\n第三步 分块（SSD 算法）")
    for q in (4, 8, 5):
        print(f"  块长 {q}：和递推的最大误差 {np.abs(chunked(a, b, c, x, q) - r).max():.1e}")
    for tt in (2048, 8192):
        qd, rc, ck = costs(tt, 64, 64, 64)
        print(f"  T = {tt}、N = P = 64、块 64：二次 {qd / 1e9:.2f} G，递推 {rc / 1e9:.3f} G（一步步走），分块 {ck / 1e9:.3f} G（大部分是矩阵乘）")


if __name__ == "__main__":
    main()
