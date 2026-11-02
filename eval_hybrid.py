"""比較四種檢索方式（題目有 type 欄位時，另外列出各題型的 Hit@5）的命中率：vector／bm25／hybrid（向量＋BM25，RRF 合併）／hybrid_rerank（再加 reranker）。
用法：python eval_hybrid.py [chunk_size=500] [題目檔...]
     python eval_hybrid.py 500 questions.jsonl questions_hard.jsonl
指標（都是投影片層級：撈到正確檔案中、題目標註的任一張投影片才算對）：
- Hit@5：前 5 段裡有沒有正確投影片（ask.py 實際送進 LLM 的就是前 5 段，見 sweep.py 的實驗）
- MRR@10：正確投影片第一次出現在第幾名，取倒數平均（第 1 名=1、第 2 名=0.5…，10 名外=0）
source 為 null 的題目（資料裡沒有答案）不計入。"""
import json
import sys
import time
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from hybrid import HybridRetriever
from stats import bootstrap_ci, paired_bootstrap

MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
K = 5   # 和 ask.py 的 TOP_K 一致


def norm(path):
    return path.replace("\\\\", "/").replace("\\", "/")


def first_rank(docs, item):
    for r, d in enumerate(docs, 1):
        if norm(d.metadata.get("source", "")) == item["source"] and d.metadata.get("slide") in item["slides"]:
            return r
    return None


def short(d):
    return f"{Path(d.metadata.get('source', '?')).stem}#{d.metadata.get('slide')}"


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "500"
    files = sys.argv[2:] or ["questions.jsonl", "questions_hard.jsonl"]
    if not Path(f"db_{size}").exists():
        sys.exit(f"找不到 db_{size}，請先執行 python ingest.py {size}")
    db = Chroma(persist_directory=f"db_{size}", embedding_function=OllamaEmbeddings(model="bge-m3"),
                collection_name="projects")
    r = HybridRetriever(db)

    table = []
    per_q = {}   # mode -> {"hit": [...], "rr": [...]}，所有題目檔合併，用來算信賴區間與配對比較
    for f in files:
        qs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        qs = [q for q in qs if q.get("source")]
        print(f"\n######## {f}（{len(qs)} 題，chunk={size}）")
        for mode in MODES:
            t0 = time.perf_counter()
            hit = mrr = 0.0
            misses = []
            by_type = {}
            for item in qs:
                docs = r.retrieve(item["q"], mode=mode, k=10)
                rank = first_rank(docs, item)
                ok = rank is not None and rank <= K
                hit += ok
                mrr += 1 / rank if rank else 0
                pq = per_q.setdefault(mode, {"hit": [], "rr": []})
                pq["hit"].append(1.0 if ok else 0.0)
                pq["rr"].append(1 / rank if rank else 0.0)
                if "type" in item:
                    t = by_type.setdefault(item["type"], [0, 0])
                    t[0] += ok
                    t[1] += 1
                if not ok:
                    misses.append((item, rank, docs[:K]))
            sec = (time.perf_counter() - t0) / len(qs)
            table.append((f, mode, hit, len(qs), mrr / len(qs), sec))
            print(f"=== {mode:14s} Hit@{K} {int(hit)}/{len(qs)} ({hit/len(qs):.0%})  MRR@10 {mrr/len(qs):.3f}  每題 {sec:.2f} 秒")
            if by_type:
                print(f"   題型 Hit@{K}：" + "　".join(f"{t} {h}/{n}" for t, (h, n) in sorted(by_type.items())))
            for item, rank, top in misses:
                where = f"第 {rank} 名" if rank else "10 名外"
                print(f"   ✗ [{item['id']}] 正確段落在{where}｜前 {K}：{', '.join(short(d) for d in top)}｜{item['q']}")

    print(f"\n| 題目檔 | 檢索方式 | Hit@{K} | MRR@10 | 每題秒數 |")
    print("|---|---|---|---|---|")
    for f, mode, hit, n, mrr, sec in table:
        print(f"| {f} | {mode} | {int(hit)}/{n} ({hit/n:.0%}) | {mrr:.3f} | {sec:.2f} |")

    # ---- 全部題目合併：95% 信賴區間，以及各方法和純向量的配對比較
    n_all = len(per_q["vector"]["hit"])
    print(f"\n全部 {n_all} 題合併（bootstrap 10,000 次）")
    print(f"| 檢索方式 | Hit@{K}（95% CI） | MRR@10（95% CI） | 和 vector 比 MRR 差（95% CI） | 判斷 |")
    print("|---|---|---|---|---|")
    for mode in MODES:
        h, hl, hh = bootstrap_ci(per_q[mode]["hit"])
        r, rl, rh = bootstrap_ci(per_q[mode]["rr"])
        if mode == "vector":
            cmp, sig = "—", "基準"
        else:
            d, lo, hi, _ = paired_bootstrap(per_q["vector"]["rr"], per_q[mode]["rr"])
            cmp, sig = f"{d:+.3f}（{lo:+.3f}～{hi:+.3f}）", ("有差" if lo > 0 or hi < 0 else "差距不顯著")
        print(f"| {mode} | {h:.0%}（{hl:.0%}～{hh:.0%}） | {r:.3f}（{rl:.3f}～{rh:.3f}） | {cmp} | {sig} |")

