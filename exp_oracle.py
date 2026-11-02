"""兩個實驗：瓶頸是檢索、資料格式，還是 3B 模型本身？
回答品質用 eval_answers.py 同一套指標（重點涵蓋率、支持率、誤拒率）。

四種條件（都用同一個 3B 模型、同一個 prompt）：
  rag_raw       ：正常流程（300 字小塊檢索 → 回傳 3 張原始投影片），也就是目前的預設
  oracle_raw    ：不檢索，直接給「標註的正確投影片」（原始格式）
  oracle_clean  ：不檢索，直接給正確投影片，但先用 clean_format.py 整理格式（資訊不變）
  rag_clean     ：正常檢索，回傳的投影片先整理格式（可以直接放進正式流程的版本）

怎麼解讀（配對比較，95% CI 不含 0 才算有差）：
  oracle_raw  vs rag_raw    ：差很多 → 檢索還有問題；差不多 → 瓶頸不在檢索
  oracle_clean vs oracle_raw：明顯變好 → 格式是問題；差不多 → 是 3B 模型的能力上限
  rag_clean   vs rag_raw    ：整理格式在實際流程中有沒有幫助（含負例拒答率）

用法：python exp_oracle.py                    # 四種條件全跑
     python exp_oracle.py oracle_raw oracle_clean
     python exp_oracle.py --reuse            # rag_raw 直接讀 results/answers_parent3.jsonl（eval_answers.py 跑過的）
"""
import json
import sys
import time
from pathlib import Path

from langchain_core.documents import Document

from ask import generate, get_retriever, get_store
from clean_format import clean_slide
from eval_answers import key_recall, support_rate, refused
from hybrid import retrieve_parents
from stats import bootstrap_ci, paired_bootstrap, fmt_ci

CONDITIONS = ["rag_raw", "oracle_raw", "oracle_clean", "rag_clean"]
FILES = ["questions.jsonl", "questions_hard.jsonl"]
NEG_FILES = ["questions.jsonl", "questions_neg.jsonl"]


def cleaned(docs):
    return [Document(page_content=clean_slide(d.page_content), metadata=dict(d.metadata)) for d in docs]


def contexts(cond, q):
    store = get_store()
    if cond.startswith("oracle"):
        docs = [store.get(q["source"], s) for s in q["slides"]]
        docs = [d for d in docs if d is not None]
    else:
        docs = retrieve_parents(get_retriever("300"), store, q["q"], mode="hybrid_rerank", k=3, n_candidates=10)
    return cleaned(docs) if cond.endswith("clean") else docs


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    reuse = "--reuse" in sys.argv
    conds = args or CONDITIONS
    keys = json.load(open("answer_keys.json", encoding="utf-8"))
    pos = [q for f in FILES for q in (json.loads(l) for l in open(f, encoding="utf-8") if l.strip()) if q.get("source")]
    neg = [q for f in NEG_FILES if Path(f).exists()
           for q in (json.loads(l) for l in open(f, encoding="utf-8") if l.strip()) if not q.get("source")]
    Path("results").mkdir(exist_ok=True)
    print(f"正題 {len(pos)} 題（負例 {len(neg)} 題只用在 rag_* 條件）；條件：{', '.join(conds)}\n")

    res = {}
    for cond in conds:
        m = {"recall": {}, "support": {}, "false_refuse": {}, "neg": [], "ctx": [], "sec": []}
        cached = Path("results/answers_parent3.jsonl")
        if cond == "rag_raw" and reuse and cached.exists():
            for r in (json.loads(l) for l in open(cached, encoding="utf-8")):
                if "recall" in r:
                    m["recall"][r["id"]] = r["recall"]; m["support"][r["id"]] = r["support"]
                    m["false_refuse"][r["id"]] = 1.0 if refused(r["answer"]) else 0.0
                elif "correct_refusal" in r:
                    m["neg"].append(1.0 if r["correct_refusal"] else 0.0)
            res[cond] = m
            print(f"[{cond}] 沿用 {cached}")
            continue
        out = open(f"results/exp_{cond}.jsonl", "w", encoding="utf-8")
        todo = pos + (neg if cond.startswith("rag") else [])
        for i, q in enumerate(todo, 1):
            t0 = time.perf_counter()
            docs = contexts(cond, q)
            text = generate(q["q"], docs)
            m["sec"].append(time.perf_counter() - t0)
            m["ctx"].append(sum(len(d.page_content) for d in docs))
            rec = {"id": q["id"], "q": q["q"], "answer": text,
                   "context": [f"{Path(d.metadata.get('source', '?')).stem}#{d.metadata.get('slide')}" for d in docs]}
            if q.get("source"):
                r, detail = key_recall(text, keys[q["id"]])
                m["recall"][q["id"]] = r
                m["support"][q["id"]] = support_rate(text, docs)
                m["false_refuse"][q["id"]] = 1.0 if refused(text) else 0.0
                rec.update(recall=r, keys_hit=detail, support=m["support"][q["id"]])
            else:
                ok = refused(text) or any(a in text for a in q.get("accept", []))
                m["neg"].append(1.0 if ok else 0.0)
                rec.update(correct_refusal=ok)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\r[{cond}] {i}/{len(todo)}", end="", flush=True)
        out.close()
        res[cond] = m
        print(f"\r[{cond}] 完成，每題 {sum(m['sec']) / len(m['sec']):.1f} 秒，回答存在 results/exp_{cond}.jsonl")

    ids = [q["id"] for q in pos]
    print("\n| 條件 | 重點涵蓋率 | 支持率（近似） | 誤拒率 | 負例拒答率 | 平均 context 字數 |")
    print("|---|---|---|---|---|---|")
    for cond in conds:
        m = res[cond]
        rec = [m["recall"][i] for i in ids]; sup = [m["support"][i] for i in ids]; fr = [m["false_refuse"][i] for i in ids]
        negs = fmt_ci(*bootstrap_ci(m["neg"])) if m["neg"] else "—"
        ctx = f"{sum(m['ctx']) / len(m['ctx']):.0f}" if m["ctx"] else "—"
        print(f"| {cond} | {fmt_ci(*bootstrap_ci(rec))} | {fmt_ci(*bootstrap_ci(sup))} | {fmt_ci(*bootstrap_ci(fr))} | {negs} | {ctx} |")

    pairs = [("rag_raw", "oracle_raw", "檢索的影響（給正確答案頁會不會更好）"),
             ("oracle_raw", "oracle_clean", "格式的影響（同樣的資訊、整理過的寫法）"),
             ("rag_raw", "rag_clean", "實際流程中整理格式的效果")]
    print("\n配對比較（95% CI 不含 0 才算有差）")
    for a, b, label in pairs:
        if a in res and b in res:
            for k, name in (("recall", "重點涵蓋率"), ("support", "支持率")):
                d, lo, hi, p = paired_bootstrap([res[a][k][i] for i in ids], [res[b][k][i] for i in ids])
                sig = "有差" if lo > 0 or hi < 0 else "差距不顯著"
                print(f"  {label}｜{b} − {a}｜{name} {d:+.1%}（95% CI {lo:+.1%}～{hi:+.1%}）→ {sig}")
