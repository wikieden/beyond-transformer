"""第 37 章 线性注意力：把 exp(q·k) 换成 φ(q)·φ(k)，乘法结合律让 (φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV)；
因果版本就是一个 RNN：状态 S_i = S_{i−1} + φ(k_i) v_iᵀ、z_i = z_{i−1} + φ(k_i)。
Performer 用正随机特征 φ(x) = exp(ωᵀx − ‖x‖²/2)/√m 无偏地近似 exp(xᵀy)。

讲义：beyond-transformer/notes/lessons/37-linear-attention.md
运行：uv run python ch37_linear_attention.py
"""

import numpy as np


def elu1(x):
    """式 (7)：φ(x) = elu(x) + 1，永远为正。"""
    return np.where(x > 0, x + 1, np.exp(x))


def parallel_linear(q, k, v, phi=elu1):
    """式 (8)–(9) 的并行写法：先算 N × N 的 φ(Q)φ(K)ᵀ，乘因果 mask，再归一化。"""
    a = phi(q) @ phi(k).T
    a = np.tril(a)
    return (a @ v) / a.sum(-1, keepdims=True)


def recurrent_linear(q, k, v, phi=elu1):
    """式 (16)–(20)：只留 S（d × d_v）和 z（d），每步常数时间。"""
    s = np.zeros((q.shape[1], v.shape[1]))
    z = np.zeros(q.shape[1])
    out = []
    for qi, ki, vi in zip(phi(q), phi(k), v):
        s += np.outer(ki, vi)
        z += ki
        out.append(qi @ s / (qi @ z))
    return np.array(out)


def cost(n, d):
    """乘加次数：softmax 注意力 ∝ N²d；线性注意力 ∝ N d²。"""
    return 2 * n * n * d, 2 * n * d * d


def prf(x, w):
    """Lemma 1 的正随机特征：φ(x) = exp(Wx − ‖x‖²/2) / √m。"""
    return np.exp(x @ w.T - (x**2).sum(-1, keepdims=True) / 2) / np.sqrt(w.shape[0])


def trig(x, w):
    """三角随机特征：exp(‖x‖²/2)·[sin(Wx), cos(Wx)]/√m，会出现负数。"""
    h = np.exp((x**2).sum(-1, keepdims=True) / 2) / np.sqrt(w.shape[0])
    return h * np.concatenate([np.sin(x @ w.T), np.cos(x @ w.T)], -1)


def kernel_error(m, trials=200, seed=0):
    """估计 exp(xᵀy)：x、y 夹角大（真值小）时，正随机特征和三角特征的相对误差。"""
    rng = np.random.default_rng(seed)
    d = 4
    x = np.array([1.0, 0.0, 0.0, 0.0])
    y = np.array([-0.9, 0.3, 0.0, 0.0])
    true = np.exp(x @ y)
    ep, et, neg = [], [], 0
    for _ in range(trials):
        w = rng.normal(size=(m, d))
        a = (prf(x[None], w) @ prf(y[None], w).T)[0, 0]
        b = (trig(x[None], w) @ trig(y[None], w).T)[0, 0]
        ep.append(abs(a - true) / true); et.append(abs(b - true) / true); neg += b < 0
    return float(true), float(np.mean(ep)), float(np.mean(et)), neg / trials


def main():
    rng = np.random.default_rng(0)
    n, d = 12, 4
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))

    print("第一步 并行形式 = 循环形式")
    a, b = parallel_linear(q, k, v), recurrent_linear(q, k, v)
    print(f"  N = {n}：两种算法最大误差 {np.abs(a - b).max():.1e}；循环形式的状态只有 S（{d}×{d}）和 z（{d}）")

    print("\n第二步 计算量（d = 64）")
    for nn in (512, 4096, 32768):
        s, l = cost(nn, 64)
        print(f"  N = {nn:>5}：softmax {s / 1e9:8.2f} G，线性 {l / 1e9:6.2f} G，差 {s / l:.0f} 倍（= N/d）")

    print("\n第三步 Performer：随机特征近似 exp(xᵀy)（x、y 几乎反向，真值很小）")
    for m in (16, 64, 256):
        t, ep, et, neg = kernel_error(m)
        print(f"  m = {m:>3}：真值 {t:.3f}；正随机特征相对误差 {ep:.2f}；三角特征 {et:.2f}（{neg:.0%} 的次数估成负数）")


if __name__ == "__main__":
    main()
