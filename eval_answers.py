"""回答層級的評估：檢索撈對了，回答不一定對。對每題實際產生回答，量四件事：
1. 重點涵蓋率：回答包含幾成「關鍵重點」（answer_keys.json；每個重點有多種可接受的寫法）
2. 支持率（近似忠實度）：回答的句子，有幾成能在送進模型的段落裡找到（字元 bigram 重疊 ≥ 50%）
3. 負例拒答率：資料中沒有答案的題目，有沒有老實回答「沒有提到」（錯誤前提題，糾正前提也算對）
4. 誤拒率：資料裡有答案，卻回答「沒有提到」
每個指標都附 bootstrap 95% 信賴區間；並和第一個設定做配對比較。每題的回答存在 results/，方便人工抽查。

用法：python eval_answers.py [設定...]      設定名稱見下方 CONFIGS，預設全部
     python eval_answers.py base chunk5
"""
import json
import re
import sys
import time
from pathlib import Path

from ask import answer, _bigrams
from stats import bootstrap_ci, paired_bootstrap, fmt_ci

CONFIGS = {
    "base":    dict(size="500", mode="vector",        k=4, parent=False),   # 原本的版本：純向量、送 4 段
    "chunk5":  dict(size="500", mode="hybrid_rerank", k=5, parent=False),   # 混合＋reranker、送 5 段 chunk
    "parent3": dict(size="300", mode="hybrid_rerank", k=3, parent=True),    # 300 字小塊檢索 → 回傳 3 張完整投影片
    "parent5": dict(size="300", mode="hybrid_rerank", k=5, parent=True),    # 300 字小塊檢索 → 回傳 5 張完整投影片
}
FILES = ["questions.jsonl", "questions_hard.jsonl", "questions_neg.jsonl"]
REFUSE = ("沒有提到", "未提到", "沒有相關", "沒有說明", "無法得知")


def norm(s):
    s = re.sub(r"(?<=\d),(?=\d)", "", s.lower())
    return re.sub(r"\s+", "", s)


def key_recall(text, groups):
    t = norm(text)
    hit = [any(norm(a) in t for a in g) for g in groups]
    return sum(hit) / len(groups), hit


def support_rate(text, hits):
    """回答的每一句，和任一段參考資料的字元 bigram 重疊 ≥ 50% 就算「有依據」。是近似值，不是嚴格的忠實度。"""
    body = re.sub(r"\[\d+\]", "", text)
    sents = [s for s in re.split(r"[。！？\n]", body) if len(s.strip()) >= 6]
    if not sents:
        return 1.0
    ctx = [_bigrams(h.page_content) for h in hits]
    ok = 0
    for s in sents:
        b = _bigrams(s)
        if b and max(len(b & c) / len(b) for c in ctx) >= 0.5:
            ok += 1
    return ok / len(sents)


def refused(text):
    return any(w in text for w in REFUSE)


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    keys = json.load(open("answer_keys.json", encoding="utf-8"))
    qs = [json.loads(l) for f in FILES if Path(f).exists() for l in open(f, encoding="utf-8") if l.strip()]
    pos = [q for q in qs if q.get("source")]
    neg = [q for q in qs if not q.get("source")]
    Path("results").mkdir(exist_ok=True)
    print(f"正題 {len(pos)} 題、負例 {len(neg)} 題；設定：{', '.join(names)}\n")

    per = {}   # name -> {"recall": [...], "support": [...], "neg": [...], "false_refuse": [...], ...}
    for name in names:
        cfg = CONFIGS[name]
        m = {"recall": [], "full": [], "support": [], "false_refuse": [], "neg": [], "hit": [], "ctx": [], "sec": []}
        out = open(f"results/answers_{name}.jsonl", "w", encoding="utf-8")
        for i, q in enumerate(pos + neg, 1):
            t0 = time.perf_counter()
            text, hits = answer(q["q"], **cfg)
            sec = time.perf_counter() - t0
            rec = {"id": q["id"], "q": q["q"], "answer": text,
                   "hits": [f"{Path(h.metadata.get('source', '?')).stem}#{h.metadata.get('slide')}" for h in hits]}
            m["sec"].append(sec)
            m["ctx"].append(sum(len(h.page_content) for h in hits))
            if q.get("source"):
                r, detail = key_recall(text, keys[q["id"]])
                s = support_rate(text, hits)
                hit = any(Path(h.metadata.get("source", "")).as_posix() == q["source"]
                          and h.metadata.get("slide") in q["slides"] for h in hits)
                m["recall"].append(r); m["full"].append(1.0 if r == 1 else 0.0); m["support"].append(s)
                m["false_refuse"].append(1.0 if refused(text) else 0.0); m["hit"].append(1.0 if hit else 0.0)
                rec.update(recall=r, keys_hit=detail, support=s, retrieved_gold=hit)
            else:
                ok = refused(text) or any(a in text for a in q.get("accept", []))
                m["neg"].append(1.0 if ok else 0.0)
                rec.update(correct_refusal=ok)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\r[{name}] {i}/{len(pos) + len(neg)}", end="", flush=True)
        out.close()
        per[name] = m
        print(f"\r[{name}] 完成，每題 {sum(m['sec']) / len(m['sec']):.1f} 秒，回答存在 results/answers_{name}.jsonl")

    print("\n| 設定 | 重點涵蓋率 | 重點全對 | 支持率（近似） | 負例拒答率 | 誤拒率 | 檢索撈到正解 | 平均 context 字數 | 每題秒數 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in names:
        m = per[name]
        c = lambda k: fmt_ci(*bootstrap_ci(m[k]))
        print(f"| {name} | {c('recall')} | {c('full')} | {c('support')} | {c('neg')} | {c('false_refuse')} | "
              f"{sum(m['hit'])/len(m['hit']):.0%} | {sum(m['ctx'])/len(m['ctx']):.0f} | {sum(m['sec'])/len(m['sec']):.1f} |")

    if len(names) > 1:
        base = names[0]
        print(f"\n配對比較（同一批題目，和 {base} 比；95% CI 不含 0 才算有差）")
        for name in names[1:]:
            for k, label in (("recall", "重點涵蓋率"), ("support", "支持率")):
                d, lo, hi, p = paired_bootstrap(per[base][k], per[name][k])
                sig = "有差" if lo > 0 or hi < 0 else "差距不顯著"
                print(f"  {name} vs {base}｜{label} 差 {d:+.1%}（95% CI {lo:+.1%}～{hi:+.1%}，p≈{p:.3f}）→ {sig}")
