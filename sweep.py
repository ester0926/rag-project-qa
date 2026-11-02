"""參數掃描：用實驗決定「送幾段給 LLM（Top-K）」和「reranker 要重排幾段（候選數 N）」。
用法：python sweep.py [chunk_size=500] [題目檔...]
     python sweep.py 500 questions.jsonl questions_hard.jsonl
- Top-K：比較 K = 3、5、10 的命中率（Hit@K）。K 越大越容易撈到，但送進 3B 模型的雜訊也越多、prompt 越長。
- 候選數 N：reranker 只重排 RRF 合併後的前 N 段，N = 10、20、30。N 越大越不容易漏，但 reranker 時間大約跟 N 成正比。
最後的選擇不只看命中率，也要抽幾題實際看回答品質，和每題的延遲。"""
import json
import sys
import time
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from hybrid import HybridRetriever
from eval_hybrid import first_rank

KS = [3, 5, 10]
NS = [10, 20, 30]

size = sys.argv[1] if len(sys.argv) > 1 else "500"
files = sys.argv[2:] or ["questions.jsonl", "questions_hard.jsonl"]
qs = []
for f in files:
    qs += [q for q in (json.loads(l) for l in open(f, encoding="utf-8") if l.strip()) if q.get("source")]
db = Chroma(persist_directory=f"db_{size}", embedding_function=OllamaEmbeddings(model="bge-m3"),
            collection_name="projects")
r = HybridRetriever(db)
r.retrieve("暖身", mode="hybrid_rerank", k=1)   # 先載入 reranker，避免第一次載入時間算進結果
print(f"題數：{len(qs)}（{', '.join(files)}），chunk={size}\n")

rows = []
def run(label, **kw):
    t0 = time.perf_counter()
    ranks = [first_rank(r.retrieve(q["q"], k=10, **kw), q) for q in qs]
    sec = (time.perf_counter() - t0) / len(qs)
    hits = {k: sum(1 for x in ranks if x and x <= k) for k in KS}
    mrr = sum(1 / x for x in ranks if x) / len(qs)
    rows.append((label, hits, mrr, sec))
    print(f"{label:28s} " + "  ".join(f"Hit@{k} {hits[k]}/{len(qs)}" for k in KS) + f"  MRR {mrr:.3f}  每題 {sec:.2f} 秒")

for mode in ["vector", "bm25", "hybrid"]:
    run(mode, mode=mode)
for n in NS:
    run(f"hybrid_rerank（N={n}）", mode="hybrid_rerank", n_candidates=n)

print("\n| 檢索方式 | " + " | ".join(f"Hit@{k}" for k in KS) + " | MRR@10 | 每題秒數 |")
print("|---|" + "---|" * len(KS) + "---|---|")
for label, hits, mrr, sec in rows:
    print(f"| {label} | " + " | ".join(f"{hits[k]}/{len(qs)} ({hits[k]/len(qs):.0%})" for k in KS) + f" | {mrr:.3f} | {sec:.2f} |")
