"""第 42 章 DeltaNet 与 Gated DeltaNet：线性注意力只会往记忆里“加”，同一个 key 写两次就混在一起；
delta rule 先用 key 读出旧值，再按 β 把它换成新值：S_t = S_{t−1}(I − β k kᵀ) + β v kᵀ。
Gated DeltaNet 再乘一个门 α：S_t = S_{t−1} α (I − β k kᵀ) + β v kᵀ，既能整体遗忘，又能精确覆写。

讲义：beyond-transformer/notes/lessons/42-deltanet.md
运行：uv run python ch42_deltanet.py
约定：S 是 d_v × d_k，读出 o = S q（论文的写法）；key 都归一化成单位向量。
"""

import numpy as np


def unit(v):
    return v / np.linalg.norm(v)


def step(s, k, v, kind, beta=1.0, alpha=1.0):
    """四种更新：linear S + v kᵀ；gated αS + v kᵀ（Mamba-2）；delta；gated delta。"""
    if kind == "linear":
        return s + np.outer(v, k)
    if kind == "gated":
        return alpha * s + np.outer(v, k)
    if kind == "delta":
        return s - beta * np.outer(s @ k - v, k)                 # S − β(Sk − v)kᵀ
    if kind == "gated_delta":
        s = alpha * s
        return s - beta * np.outer(s @ k - v, k)
    raise ValueError(kind)


def overwrite_demo():
    """同一个 key 先写 v1 再写 v2，然后用这个 key 去读。"""
    k = unit(np.array([1.0, 1.0, 0.0, 0.0]))
    v1, v2 = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])
    out = {}
    for kind in ("linear", "delta"):
        s = np.zeros((4, 4))
        s = step(s, k, v1, kind)
        s = step(s, k, v2, kind)
        out[kind] = s @ k
    return out


def delta_as_regression(seed=0):
    """delta rule = 在 L(S) = ½‖Sk − v‖² 上走一步 SGD，学习率 β：更新后 Sk 离 v 更近（β = 1、‖k‖ = 1 时正好等于 v）。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(4, 4))
    k, v = unit(rng.normal(size=4)), rng.normal(size=4)
    rows = []
    for beta in (0.0, 0.5, 1.0):
        s2 = step(s, k, v, "delta", beta)
        rows.append((beta, float(np.linalg.norm(s @ k - v)), float(np.linalg.norm(s2 @ k - v))))
    return rows


def pseudo_values(k, v, beta):
    """§3.1：S_t 可以写成纯加法 Σ u_i k_iᵀ，u_t = β_t (v_t − Σ_{i<t} u_i (k_iᵀ k_t))，不用存每一步的 S。"""
    u = []
    for t in range(len(k)):
        old = sum((u[i] * (k[i] @ k[t]) for i in range(t)), np.zeros(v.shape[1]))
        u.append(beta[t] * (v[t] - old))
    return np.array(u)


def recall(n_keys, writes_per_key=3, d=16, n_vals=32, kind="linear", alpha=1.0, seed=0, trials=30):
    """联想回忆的玩具（会改写的版本）：n_keys 个 key，每个被写 writes_per_key 次、每次配一个新的 value，顺序打乱；
    最后用每个 key 去读，答案是它最后一次写的 value。读出来离哪个 value 最近就算答哪个。返回准确率。"""
    rng = np.random.default_rng(seed)
    hit = tot = 0
    for _ in range(trials):
        vals = np.array([unit(x) for x in rng.normal(size=(n_vals, d))])
        keys = np.array([unit(x) for x in rng.normal(size=(n_keys, d))])
        latest = {}
        s = np.zeros((d, d))
        for j in rng.permutation(np.repeat(np.arange(n_keys), writes_per_key)):
            i = rng.integers(0, n_vals)
            latest[j] = i
            s = step(s, keys[j], vals[i], kind, beta=1.0, alpha=alpha)
        for j in range(n_keys):
            hit += int(np.argmax(vals @ (s @ keys[j])) == latest[j])
            tot += 1
    return hit / tot


def main():
    print("第一步 同一个 key 写两次")
    o = overwrite_demo()
    print(f"  先写 v1 = [1, 0, 0, 0]，再写 v2 = [0, 1, 0, 0]，用同一个 key 读：")
    print(f"  线性注意力（只加）：{np.round(o['linear'], 3).tolist()}（v1 + v2 混在一起）")
    print(f"  delta rule（β = 1）：{np.round(o['delta'], 3).tolist()}（旧值被换掉）")

    print("\n第二步 delta rule = 一步在线回归")
    for beta, before, after in delta_as_regression():
        print(f"  β = {beta}：更新前 ‖Sk − v‖ = {before:.3f}，更新后 {after:.3f}")
    rng = np.random.default_rng(1)
    k = np.array([unit(x) for x in rng.normal(size=(6, 4))])
    v, beta = rng.normal(size=(6, 4)), rng.uniform(0.2, 1, 6)
    s = np.zeros((4, 4))
    for kt, vt, bt in zip(k, v, beta):
        s = step(s, kt, vt, "delta", bt)
    u = pseudo_values(k, v, beta)
    print(f"  伪 value 写法 Σ u_i k_iᵀ 和逐步更新的 S 最大误差 {np.abs(u.T @ k - s).max():.1e}")

    print("\n第三步 联想回忆：每个 key 改写 3 次，问最后一次的 value（d = 16，每格 30 次平均）")
    print("  key 个数   线性    门控 α=0.9   delta   门控 delta α=0.9")
    for n in (2, 4, 8, 12, 16):
        r = [recall(n, kind="linear"), recall(n, kind="gated", alpha=0.9), recall(n, kind="delta"), recall(n, kind="gated_delta", alpha=0.9)]
        print(f"  {n:>6}    " + "   ".join(f"{x:>6.2f}" for x in r))


if __name__ == "__main__":
    main()
