"""第 35 章 Ring Attention：序列切成 N_h 块放到 N_h 张卡上，每张卡留自己的 Q 块，K、V 块沿着环一站一站传；
每张卡用 online softmax 把收到的块合并进去。块的顺序每张卡都不同，但结果一样（合并满足交换律）。

讲义：beyond-transformer/notes/lessons/35-ring-attention.md
运行：uv run python ch35_ring_attention.py
"""

import numpy as np


def full_attention(q, k, v, causal=False):
    s = q @ k.T / np.sqrt(q.shape[-1])
    if causal:
        s = np.where(np.tril(np.ones_like(s, bool)), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True)) @ v


def ring_attention(q, k, v, hosts, causal=False):
    """模拟 Algorithm 1。返回输出、每一轮每张卡手里的 K、V 块编号、每张卡实际算了多少块。"""
    n, d = q.shape
    c = n // hosts
    qb = [q[h * c:(h + 1) * c] for h in range(hosts)]
    kv = [(k[h * c:(h + 1) * c], v[h * c:(h + 1) * c], h) for h in range(hosts)]   # 每张卡一开始拿自己的块
    acc = [(np.zeros((c, d)), np.zeros(c), np.full(c, -np.inf)) for _ in range(hosts)]
    schedule, work = [], [0] * hosts
    for step in range(hosts):
        schedule.append([blk[2] for blk in kv])
        for h in range(hosts):
            kj, vj, j = kv[h]
            if causal and j > h:
                continue                                                # 整块都在未来，跳过
            s = qb[h] @ kj.T / np.sqrt(d)
            if causal and j == h:
                s = np.where(np.tril(np.ones_like(s, bool)), s, -np.inf)
            o, l, m = acc[h]
            mt = s.max(-1)
            pt = np.exp(s - mt[:, None])
            mn = np.maximum(m, mt)
            a, b = np.exp(m - mn), np.exp(mt - mn)
            acc[h] = (o * a[:, None] + (pt @ vj) * b[:, None], l * a + pt.sum(-1) * b, mn)
            work[h] += 1
        kv = [kv[(h - 1) % hosts] for h in range(hosts)]               # 发给下一张、收上一张
    out = np.concatenate([o / l[:, None] for o, l, _ in acc])
    return out, schedule, work


def min_block(flops, bandwidth):
    """§3：一块的计算 4dc² / F ≥ 传输 4cd / B → c ≥ F / B。每张卡至少要 s = 6c 个 token（6 块：Q、K、V、收 K、收 V、输出）。"""
    c = flops / bandwidth
    return c, 6 * c


def main():
    rng = np.random.default_rng(0)
    n, d, hosts = 32, 8, 4
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))

    print("第一步 K、V 沿环转一圈")
    out, sch, _ = ring_attention(q, k, v, hosts)
    for t, row in enumerate(sch):
        print(f"  第 {t} 轮：卡 0–3 手里的 K、V 块 = {row}")
    print(f"  和整段注意力的最大误差 {np.abs(out - full_attention(q, k, v)).max():.1e}")

    print("\n第二步 加因果 mask：活不均")
    out, _, work = ring_attention(q, k, v, hosts, causal=True)
    print(f"  误差 {np.abs(out - full_attention(q, k, v, True)).max():.1e}；每张卡算了几块：{work}（卡 0 大部分时间在等）")

    print("\n第三步 块要多大才能把通信藏在计算后面（论文 Table 2）")
    for name, f, b in [("A100 NVLink", 312e12, 300e9), ("A100 InfiniBand", 312e12, 12.5e9), ("TPU v4", 275e12, 268e9)]:
        c, s = min_block(f, b)
        print(f"  {name:<16} c ≥ F/B = {c / 1e3:5.1f}K，每卡序列 ≥ 6c = {s / 1e3:6.1f}K")


if __name__ == "__main__":
    main()
