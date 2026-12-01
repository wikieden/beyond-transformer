"""第 36 章 Native Sparse Attention：每个 query 看三路 K、V——压缩块（粗看全局）、选中的块（细看最相关的几块）、滑窗（最近 w 个），
三路输出用门控加权。选块的分数直接借压缩分支的注意力分数；同一个 GQA 组里的头共用一套选块。

讲义：beyond-transformer/notes/lessons/36-nsa.md
运行：uv run python ch36_nsa.py
压缩函数 φ 在论文里是带块内位置编码的 MLP，这里用块内平均代替。
"""

import numpy as np


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attn(q, k, v):
    p = softmax(q @ k.T / np.sqrt(q.shape[-1]))
    return p @ v, p


def compress(k, v, l, stride):
    """式 (7)：长度 l、步长 stride 的块各压成一个 key、一个 value。"""
    idx = range(0, len(k) - l + 1, stride)
    return np.stack([k[i:i + l].mean(0) for i in idx]), np.stack([v[i:i + l].mean(0) for i in idx])


def nsa_one_query(q_heads, k, v, l=8, n_sel=2, w=8, gates=(1 / 3, 1 / 3, 1 / 3)):
    """一个位置（序列末尾）、一个 GQA 组（多个 query 头共享 k、v）。l = 压缩块长 = 选择块长 = 步长（l' = l = d 的特例，式 8 直接复用）。
    返回每个头的输出、组内共用的选中块编号、三路一共看了多少个 key。"""
    kc, vc = compress(k, v, l, l)
    p_cmp = np.stack([attn(qh[None], kc, vc)[1][0] for qh in q_heads])      # 每个头对压缩块的注意力
    shared = p_cmp.sum(0)                                                   # 式 (10)：组内各头加起来
    sel = np.sort(np.argsort(-shared)[:n_sel])                              # 式 (11)：top-n 块
    ks = np.concatenate([k[b * l:(b + 1) * l] for b in sel])
    vs = np.concatenate([v[b * l:(b + 1) * l] for b in sel])
    outs = []
    for qh in q_heads:
        o_cmp, _ = attn(qh[None], kc, vc)
        o_sel, _ = attn(qh[None], ks, vs)
        o_win, _ = attn(qh[None], k[-w:], v[-w:])
        outs.append(gates[0] * o_cmp[0] + gates[1] * o_sel[0] + gates[2] * o_win[0])   # 式 (5)
    return np.stack(outs), sel, len(kc) + len(ks) + w


def decode_tokens(s, stride=16, n=16, l_sel=64, w=512):
    """§5.2：解码一步要读的 KV 数 ≈ s/stride 个压缩 token + n·l' 个选中 token + w 个窗口 token。"""
    return s // stride + n * l_sel + w


def needle_demo(seed=0):
    """一根“针”藏在很早的位置：key 和 query 高度相关。看选块能不能把它挑出来。"""
    rng = np.random.default_rng(seed)
    t, d = 256, 16
    k, v = rng.normal(0, 1, (t, d)), rng.normal(0, 1, (t, d))
    q = rng.normal(0, 1, (2, d))
    needle = 37
    k[needle] = 4 * q.mean(0)
    v[needle] = 5.0
    _, sel, n_keys = nsa_one_query(q, k, v)
    return needle, sel, n_keys, t


def main():
    print("第一步 三路：压缩 / 选块 / 滑窗")
    needle, sel, n_keys, t = needle_demo()
    print(f"  序列长 {t}，针在位置 {needle}（第 {needle // 8} 块）；组内共用的选中块 = {sel.tolist()}；三路一共只看 {n_keys} 个 key")

    print("\n第二步 解码时每步读多少 KV（论文设置：压缩步长 16，选 16 块 × 64，窗口 512）")
    for s in (8192, 16384, 32768, 65536):
        nt = decode_tokens(s)
        print(f"  上下文 {s:>5}：全注意力读 {s:>5}，NSA 读 {nt:>4}，预计加速 {s / nt:.1f}×")


if __name__ == "__main__":
    main()
