"""第 40 章 Mamba：选择性状态空间模型。h_t = Ā_t h_{t−1} + B̄_t x_t，y_t = C_t h_t；
Ā = exp(ΔA)，B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB（ZOH，式 4；mamba-minimal 用简化的 B̄ ≈ ΔB）；Δ、B、C 都由输入算出，所以能按内容决定“记多少、忘多少”。

讲义：beyond-transformer/notes/lessons/40-mamba.md
运行：uv run python ch40_mamba.py
"""

import numpy as np


def softplus(x):
    return np.log1p(np.exp(x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def selective_scan(u, delta, a, b, c, zoh=False):
    """mamba-minimal model.py L309–L318：deltaA = exp(Δ·A)，deltaB_u = Δ·B·u，逐步 h = deltaA·h + deltaB_u，y = h·C。
    zoh=True 时 B̄ 用式 (4) 的 ZOH：(exp(ΔA) − 1)/A · B（A 是对角的，逐元素除）。u、delta：(L, D)；a：(D, N)；b、c：(L, N)。"""
    length, dd = u.shape
    h = np.zeros((dd, a.shape[1]))
    ys = []
    for t in range(length):
        da = np.exp(delta[t][:, None] * a)
        if zoh:
            dbu = (da - 1) / a * b[t][None, :] * u[t][:, None]
        else:
            dbu = delta[t][:, None] * b[t][None, :] * u[t][:, None]
        h = da * h + dbu
        ys.append(h @ c[t])
    return np.array(ys)


def theorem1(z, x):
    """N = 1、A = −1、B = 1、Δ = softplus(z)，用 ZOH：Ā = e^{−Δ}，B̄ = 1 − e^{−Δ}。
    1 − e^{−softplus(z)} = σ(z)，所以 h_t = (1 − g_t)h_{t−1} + g_t x_t，g_t = σ(z_t)：就是 RNN 的门。"""
    h_ssm, h_gate, rows = 0.0, 0.0, []
    for zt, xt in zip(z, x):
        d = softplus(zt)
        h_ssm = np.exp(-d) * h_ssm + (1 - np.exp(-d)) * xt
        g = sigmoid(zt)
        h_gate = (1 - g) * h_gate + g * xt
        rows.append((float(zt), float(d), float(g), h_ssm, h_gate))
    return rows


def selective_copy(seed=0):
    """一串输入里只有 3 个“重要”的 token（值 5、−3、2），其余是噪声。
    选择性：重要 token 处 Δ 大（写进状态并冲掉旧的），噪声处 Δ ≈ 0（Ā ≈ 1，状态原样保留）。LTI：Δ 固定。"""
    rng = np.random.default_rng(seed)
    length = 24
    x = rng.normal(0, 0.3, length)
    keep = {3: 5.0, 11: -3.0, 18: 2.0}
    for t, val in keep.items():
        x[t] = val
    a = -np.ones((1, 1))
    b = np.ones((length, 1))
    c = np.ones((length, 1))
    imp = np.array([t in keep for t in range(length)])
    delta_sel = np.where(imp, 5.0, 1e-3)[:, None]
    delta_lti = np.full((length, 1), 0.5)
    y_sel = selective_scan(x[:, None], delta_sel, a, b, c, zoh=True)[:, 0]
    y_lti = selective_scan(x[:, None], delta_lti, a, b, c, zoh=True)[:, 0]
    return x, y_sel, y_lti, keep


def scan_op(e1, e2):
    """h_t = a_t h_{t−1} + b_t 的结合律算子：(a1, b1) ⊕ (a2, b2) = (a1·a2, a2·b1 + b2)。"""
    a1, b1 = e1
    a2, b2 = e2
    return a1 * a2, a2 * b1 + b2


def parallel_scan(a, b):
    """Hillis–Steele 式的并行前缀扫描：log₂L 轮，每轮所有位置同时和左边第 2^r 个合并。"""
    a, b = a.copy(), b.copy()
    step = 1
    rounds = 0
    while step < len(a):
        a_new, b_new = a.copy(), b.copy()
        for i in range(step, len(a)):
            a_new[i], b_new[i] = scan_op((a[i - step], b[i - step]), (a[i], b[i]))
        a, b = a_new, b_new
        step *= 2
        rounds += 1
    return b, rounds


def block_params(d, e=2):
    """§3.4：一个 Mamba 块的投影参数 ≈ 3ED²（输入 2ED²，输出 ED²）。E = 2 时两块 = 12D²，和 Transformer 一层（attention 4D² + MLP 8D²）相同。"""
    return 3 * e * d * d


def main():
    print("第一步 Theorem 1：SSM 的离散化就是 RNN 的门")
    for zt, d, g, hs, hg in theorem1(np.array([-3.0, 0.0, 3.0]), np.array([1.0, 1.0, 1.0])):
        print(f"  z = {zt:+.0f}：Δ = softplus(z) = {d:.3f}，门 g = σ(z) = {g:.3f}；SSM 的 h = {hs:.4f}，门控 RNN 的 h = {hg:.4f}")

    print("\n第二步 选择性复制")
    x, ys, yl, keep = selective_copy()
    for t in (3, 10, 11, 17, 18, 23):
        print(f"  t = {t:>2}，输入 {x[t]:+.2f}：选择性 y = {ys[t]:+.2f}；固定 Δ y = {yl[t]:+.2f}")

    print("\n第三步 并行扫描（L = 16）")
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0.5, 1, 16), rng.normal(size=16)
    h, seq = 0.0, []
    for at, bt in zip(a, b):
        h = at * h + bt
        seq.append(h)
    par, rounds = parallel_scan(a, b)
    print(f"  逐步递推 vs 并行扫描最大误差 {np.abs(np.array(seq) - par).max():.1e}；并行只要 {rounds} 轮（log₂16）")
    print(f"  D = 1024：一个 Mamba 块 {block_params(1024) / 1e6:.1f}M 参数，两块 {2 * block_params(1024) / 1e6:.1f}M = Transformer 一层 12D² = {12 * 1024**2 / 1e6:.1f}M")


if __name__ == "__main__":
    main()
