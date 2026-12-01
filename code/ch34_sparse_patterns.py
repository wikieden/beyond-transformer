"""第 34 章 固定稀疏模式：Sparse Transformer 的 strided / fixed，Longformer 的滑窗 + 膨胀 + 全局；
StreamingLLM：滑窗推理把开头几个 token 挤掉，softmax 的分母少了一大块，分布整个变形；留住 4 个 sink 就好了。

讲义：beyond-transformer/notes/lessons/34-sparse-sink.md
运行：uv run python ch34_sparse_patterns.py
"""

import numpy as np


def causal(n):
    return np.tril(np.ones((n, n), bool))


def window(n, w):
    i, j = np.indices((n, n))
    return (j <= i) & (i - j < w)


def strided(n, l):
    """§4.3：A1 = 前 l 个位置；A2 = 和自己相差 l 的整数倍的位置。"""
    i, j = np.indices((n, n))
    return (j <= i) & ((i - j < l) | ((i - j) % l == 0))


def fixed(n, l, c):
    """§4.3：A1 = 同一个长度 l 的块；A2 = 每块最后 c 个“汇总位”。"""
    i, j = np.indices((n, n))
    return (j <= i) & ((i // l == j // l) | (j % l >= l - c))


def dilated(n, w, dil):
    """Longformer §3.1：窗口里每隔 dil 取一个，看得更远。"""
    i, j = np.indices((n, n))
    return (j <= i) & ((i - j) % dil == 0) & ((i - j) // dil < w)


def with_global(mask, idx):
    """Longformer 全局注意力：被选中的位置看所有人，所有人也看它（这里保持因果）。"""
    m = mask.copy()
    n = m.shape[0]
    for g in idx:
        m[:, g] = True
        m[g, :] = True
    return m & causal(n)


def reach_two_layers(mask):
    """两层之后谁能把信息传给谁：(M·M) > 0。"""
    m = mask.astype(int)
    return (m @ m) > 0


def density(mask):
    return mask.sum() / causal(mask.shape[0]).sum()


def sink_softmax(n=1024, sink_logit=6.0, other=0.0, seed=0):
    """开头 token 的分数特别高（attention sink）。把它从 cache 里挤掉以后，剩下每个 token 分到的权重都被抬高。"""
    rng = np.random.default_rng(seed)
    x = other + rng.normal(0, 0.5, n)
    x[0] = sink_logit
    p = np.exp(x - x.max()); p /= p.sum()
    y = x[1:]
    q = np.exp(y - y.max()); q /= q.sum()
    return p, q


def main():
    n = 64
    print("第一步 几种稀疏图案（N = 64，和因果全注意力比非零格的占比）")
    pats = {"滑窗 w=8": window(n, 8), "strided l=8": strided(n, 8), "fixed l=8 c=2": fixed(n, 8, 2),
            "膨胀窗 w=8 d=2": dilated(n, 8, 2), "滑窗 w=8 + 全局 {0}": with_global(window(n, 8), [0])}
    for k, m in pats.items():
        r2 = reach_two_layers(m)
        print(f"  {k:<18} 占比 {density(m):.3f}；两层后能覆盖的 (i ≥ j) 对占比 {(r2 & causal(n)).sum() / causal(n).sum():.3f}")
    print(f"  N = 16384、l = 128：strided 每行 ≈ l + N/l = {128 + 16384 // 128} 个，全注意力最多 16384 个")

    print("\n第二步 滑窗推理为什么要留 sink")
    p, q = sink_softmax()
    print(f"  第 0 个 token 拿走 {p[0]:.3f} 的注意力；挤掉它以后，其余 token 的权重总和从 {p[1:].sum():.3f} 被抬到 1.000（每个放大 {1 / p[1:].sum():.2f} 倍）")
    print("  StreamingLLM Table 1（Llama-2-13B，PG19 第一本书）：0 + 1024 滑窗 PPL 5158.07；4 + 1020 PPL 5.40；4 个换行符 + 1020 PPL 5.60")


if __name__ == "__main__":
    main()
