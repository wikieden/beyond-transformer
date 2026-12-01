"""第 31 章 online softmax：边读边维护 running max m 和 running sum d，读一遍就得到 softmax 的分母；
两块的 (m, d) 可以用 ⊕ 合并，所以能并行、能分块。

讲义：beyond-transformer/notes/lessons/31-online-softmax.md
运行：uv run python ch31_online_softmax.py
"""

import numpy as np


def naive_softmax(x):
    """Algorithm 1：直接 e^x 求和。x 很大时 e^x 溢出成 inf。"""
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(np.asarray(x, dtype=np.float32))
        return e / e.sum()


def safe_softmax(x):
    """Algorithm 2：先扫一遍求 max，再扫一遍求分母，第三遍出结果。"""
    x = np.asarray(x, dtype=np.float64)
    m = x.max()
    e = np.exp(x - m)
    return e / e.sum()


def online_normalizer(x):
    """Algorithm 3 第 1–6 行：一遍扫完，同时得到 m 和 d。返回每一步的 (x_j, m_j, d_j)。"""
    m, d, trace = -np.inf, 0.0, []
    for xj in x:
        m_new = max(m, xj)
        d = d * np.exp(m - m_new) + np.exp(xj - m_new)   # 旧的分母按新 max 缩一下，再加上新的一项
        m = m_new
        trace.append((float(xj), float(m), float(d)))
    return m, d, trace


def online_softmax(x):
    m, d, _ = online_normalizer(x)
    return np.exp(np.asarray(x, dtype=np.float64) - m) / d


def merge(a, b):
    """式 (4)：两段的 (m, d) 合并。满足结合律和交换律，所以可以任意分块、任意顺序合并。"""
    (ma, da), (mb, db) = a, b
    m = max(ma, mb)
    return m, da * np.exp(ma - m) + db * np.exp(mb - m)


def blockwise_normalizer(x, block):
    stats = []
    for i in range(0, len(x), block):
        c = np.asarray(x[i:i + block], dtype=np.float64)
        stats.append((c.max(), np.exp(c - c.max()).sum()))
    acc = (-np.inf, 0.0)
    for s in stats:
        acc = merge(acc, s)
    return acc, stats


def memory_accesses(V):
    """每个元素的读写次数：naive 2 读 1 写 = 3；safe 3 读 1 写 = 4；online 2 读 1 写 = 3。"""
    return {"naive": 3 * V, "safe": 4 * V, "online": 3 * V}


def main():
    x = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    print("第一步 为什么要减 max")
    big = [1000.0, 999.0, 998.0]
    print(f"  naive softmax({big}) = {naive_softmax(big).tolist()}（float32 e^1000 溢出）")
    print(f"  safe  softmax({big}) = {np.round(safe_softmax(big), 4).tolist()}")

    print("\n第二步 边走边更新 m 和 d")
    m, d, tr = online_normalizer(x)
    for xj, mj, dj in tr:
        print(f"  读到 {xj:>3.0f}：m = {mj:.0f}，d = {dj:.4f}")
    print(f"  online 与 safe 一致：{np.allclose(online_softmax(x), safe_softmax(x))}")
    print(f"  每个元素的访存次数（V = 1）：{memory_accesses(1)}")

    print("\n第三步 分块合并（每块 3 个）")
    (mb, db), stats = blockwise_normalizer(x, 3)
    for i, (ms, ds) in enumerate(stats):
        print(f"  块 {i}：m = {ms:.0f}，d = {ds:.4f}")
    print(f"  合并后 m = {mb:.0f}，d = {db:.4f}；和一遍扫的 d = {d:.4f} 相同")
    a, b, c = stats
    print(f"  换个合并顺序 (块2 ⊕ 块0) ⊕ 块1：d = {merge(merge(c, a), b)[1]:.4f}")


if __name__ == "__main__":
    main()
