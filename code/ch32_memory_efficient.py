"""第 32 章 分块注意力 + 重算：一个 query 只要常数内存（累加 v*、s*、m*）；query 和 key 都分块，
整张 N × N 分数表从来不出现；反向时重算每块的分数，不存。

讲义：beyond-transformer/notes/lessons/32-memory-efficient.md
运行：uv run python ch32_memory_efficient.py
"""

import numpy as np


def naive_attention(q, k, v):
    s = q @ k.T / np.sqrt(q.shape[-1])
    p = np.exp(s - s.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True)) @ v


def single_query_stream(q, k, v):
    """§2–§3：一个 query，按顺序读 (k_i, v_i)，只留 v*（d 维）、s*（标量）、m*（标量）。"""
    d = q.shape[-1]
    v_acc, s_acc, m_acc = np.zeros(v.shape[-1]), 0.0, -np.inf
    for ki, vi in zip(k, v):
        si = q @ ki / np.sqrt(d)
        m_new = max(m_acc, si)
        scale = np.exp(m_acc - m_new)
        v_acc = v_acc * scale + vi * np.exp(si - m_new)
        s_acc = s_acc * scale + np.exp(si - m_new)
        m_acc = m_new
    return v_acc / s_acc


def chunked_attention(q, k, v, q_chunk, k_chunk):
    """§4：query 分块、key 分块。每块只算 q_chunk × k_chunk 的分数，记下块内 max、块内 Σe、块内 Σe·v，再合并。
    返回输出和“同时存在的最大分数块”元素数。"""
    n, d = q.shape
    out = np.zeros((n, v.shape[-1]))
    peak = 0
    for i in range(0, n, q_chunk):
        qi = q[i:i + q_chunk]
        vals, sums, maxs = [], [], []
        for j in range(0, k.shape[0], k_chunk):
            s = qi @ k[j:j + k_chunk].T / np.sqrt(d)          # 只有这一块分数
            peak = max(peak, s.size)
            m = s.max(-1, keepdims=True)
            e = np.exp(s - m)
            vals.append(e @ v[j:j + k_chunk]); sums.append(e.sum(-1, keepdims=True)); maxs.append(m)
        m_all = np.max(np.concatenate(maxs, -1), -1, keepdims=True)
        num = sum(vv * np.exp(mm - m_all) for vv, mm in zip(vals, maxs))
        den = sum(ss * np.exp(mm - m_all) for ss, mm in zip(sums, maxs))
        out[i:i + q_chunk] = num / den
    return out, peak


def score_bytes(n, q_chunk=None, k_chunk=None, bytes_per=4):
    """整张分数表 n² 个数 vs 一块 q_chunk × k_chunk。"""
    if q_chunk is None:
        return n * n * bytes_per
    return q_chunk * k_chunk * bytes_per


def main():
    rng = np.random.default_rng(0)
    n, d = 64, 16
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))
    ref = naive_attention(q, k, v)

    print("第一步 一个 query：常数内存")
    o = single_query_stream(q[5], k, v)
    print(f"  逐个读 64 对 (k, v)，只留 v*（16 维）+ s* + m*：和整行 softmax 的最大误差 {np.abs(o - ref[5]).max():.1e}")

    print("\n第二步 query、key 都分块")
    for qc, kc in [(64, 64), (16, 16), (8, 8)]:
        out, peak = chunked_attention(q, k, v, qc, kc)
        print(f"  q 块 {qc:>2}、k 块 {kc:>2}：同时存在的分数最多 {peak:>4} 个（整张表 {n * n}），误差 {np.abs(out - ref).max():.1e}")

    print("\n第三步 规模：n = 16384，一个头，float32")
    full = score_bytes(16384)
    blk = score_bytes(16384, 128, 128)
    blk2 = score_bytes(16384, 1024, 4096)
    print(f"  整张分数表 {full / 2**30:.1f} GiB；√n = 128 的块 {blk / 2**10:.0f} KiB；论文默认块（q 1024、k 4096）{blk2 / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
