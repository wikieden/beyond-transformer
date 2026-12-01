"""第 39 章 GLA（门控线性注意力）：S_t = (α_tᵀ1) ⊙ S_{t−1} + k_tᵀv_t，α_t ∈ (0, 1)^{d_k} 由输入算出，
每一维每一步都能决定“忘多少”。并行形式要用累积乘积 b_t = Π α_j，直接相除会下溢，要在 log 空间算；分块形式块内并行、块间循环。

讲义：beyond-transformer/notes/lessons/39-gla.md
运行：uv run python ch39_gla.py
"""

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gates(x, w1, w2, tau=16):
    """Table 1 的 GLA：α_t = σ(x_t W_α1 W_α2)^{1/τ}，τ = 16 让门大多贴近 1（忘得慢）。"""
    return sigmoid(x @ w1 @ w2) ** (1 / tau)


def recurrent(q, k, v, a):
    s = np.zeros((q.shape[1], v.shape[1]))
    out = []
    for qt, kt, vt, at in zip(q, k, v, a):
        s = at[:, None] * s + np.outer(kt, vt)          # 第 i 行（第 i 个 key 维度）乘 α_t[i]
        out.append(qt @ s)
    return np.array(out)


def parallel_naive(q, k, v, a):
    """O = ((Q⊙B)(K/B)ᵀ ⊙ M)V，B 是 α 的累积乘积。"""
    b = np.cumprod(a, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        p = (q * b) @ (k / b).T
    return np.tril(p) @ v


def parallel_log(q, k, v, a):
    """式 (4)：P_ij = Σ_k Q_ik K_jk exp(log B_ik − log B_jk)，i ≥ j，指数里永远 ≤ 0，不会溢出。"""
    lb = np.cumsum(np.log(a), 0)
    n = len(q)
    p = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            p[i, j] = np.sum(q[i] * k[j] * np.exp(lb[i] - lb[j]))
    return p @ v


def chunkwise(q, k, v, a, c):
    """块间：S 按整块的累积门衰减后传下去；块内：用块内相对的 log 累积门算并行形式。"""
    s = np.zeros((q.shape[1], v.shape[1]))
    out = []
    for i in range(0, len(q), c):
        qi, ki, vi, ai = q[i:i + c], k[i:i + c], v[i:i + c], a[i:i + c]
        lb = np.cumsum(np.log(ai), 0)                    # 块内从头累积
        cross = (qi * np.exp(lb)) @ s                    # 上一块留下的状态，衰减到块内第 t 个位置
        inner = parallel_log(qi, ki, vi, ai)
        out.append(cross + inner)
        last = lb[-1]
        s = np.exp(last)[:, None] * s + (ki * np.exp(last - lb)).T @ vi
    return np.concatenate(out)


def underflow_demo(alpha=0.9, n=2000):
    """α = 0.9 时 b_t = 0.9^t 越乘越小；并行形式要算 K/B，float32 里 1/b_t 在 t ≈ 840 就超过最大值变成 inf。"""
    b = np.cumprod(np.full(n, alpha, dtype=np.float32))
    with np.errstate(divide="ignore", over="ignore"):
        inv = np.float32(1) / b
    first_inf = int(np.argmax(np.isinf(inv))) if np.isinf(inv).any() else None
    return b[[9, 99, 499]], first_inf


def memory_decay(alpha, steps):
    """一个旧记忆过了 steps 步还剩多少：α^steps。"""
    return alpha ** steps


def main():
    rng = np.random.default_rng(0)
    n, d = 16, 4
    x = rng.normal(size=(n, 8))
    w1, w2 = rng.normal(size=(8, 2)), rng.normal(size=(2, d))
    a = gates(x, w1, w2)
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))

    print("第一步 门是按输入算的")
    print(f"  τ = 16 时 α 的范围 [{a.min():.3f}, {a.max():.3f}]；前 3 步第 0 维的门 {np.round(a[:3, 0], 3).tolist()}")

    print("\n第二步 循环 = 并行（log 空间）= 分块")
    r = recurrent(q, k, v, a)
    print(f"  循环 vs log 并行 {np.abs(r - parallel_log(q, k, v, a)).max():.1e}；循环 vs 分块（C = 4） {np.abs(r - chunkwise(q, k, v, a, 4)).max():.1e}")
    print(f"  短序列上直接相除也行：{np.abs(r - parallel_naive(q, k, v, a)).max():.1e}")
    vals, z = underflow_demo()
    print(f"  但 α = 0.9 时 float32 的 b_t：t = 10、100、500 → {[float(f'{x:.2e}') for x in vals]}；从第 {z + 1} 步起 1/b_t = inf，直接相除就坏了")

    print("\n第三步 旧记忆衰减多少")
    for al in (0.9, 0.99, 0.999):
        print(f"  α = {al}：100 步后剩 {memory_decay(al, 100):.3g}，1000 步后剩 {memory_decay(al, 1000):.3g}")


if __name__ == "__main__":
    main()
