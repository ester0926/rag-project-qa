import os
import re
import sys
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from opencc import OpenCC

to_tw = OpenCC("s2twp")   # 簡體 → 台灣繁體（含用語轉換），小模型常混入簡體字，這裡做最後保險

from hybrid import HybridRetriever, SlideStore, retrieve_parents

# 用法：python ask.py "問題" [chunk_size] [mode] [parent]
#   chunk_size：檢索用的索引（db_300／db_500…），預設 300（搭配整頁回傳）
#   mode：vector｜bm25｜hybrid｜hybrid_rerank（預設；也可用環境變數 RAG_MODE 設定，app.py 會沿用）
#   parent：1＝小塊檢索、整頁回傳（small-to-big，預設），0＝直接回傳 chunk（也可用 RAG_PARENT 設定）
DB_SIZE = sys.argv[2] if __name__ == "__main__" and len(sys.argv) > 2 else os.environ.get("RAG_DB", "300")
MODE = (sys.argv[3] if __name__ == "__main__" and len(sys.argv) > 3
        else os.environ.get("RAG_MODE", "hybrid_rerank"))
PARENT = (sys.argv[4] if __name__ == "__main__" and len(sys.argv) > 4 else os.environ.get("RAG_PARENT", "1")) == "1"

# 由實驗決定（見 README）：
# - N=10：sweep.py 裡 reranker 重排 10 段的 MRR 最高，速度是 20 段的一半
# - 整頁回傳 3 張：eval_answers.py 裡重點涵蓋率與支持率最高；給 5 張反而讓 3B 模型更容易亂答、拒答率下降
TOP_K = 3
N_CANDIDATES = 10

EMB = OllamaEmbeddings(model="bge-m3")
_RETRIEVERS = {}
_STORE = None


def get_retriever(size):
    """每個索引（db_300、db_500…）只建一次檢索器；reranker 模型在 hybrid.py 裡共用。"""
    if size not in _RETRIEVERS:
        db = Chroma(persist_directory=f"db_{size}", embedding_function=EMB, collection_name="projects")
        _RETRIEVERS[size] = HybridRetriever(db)
    return _RETRIEVERS[size]


def get_store():
    global _STORE
    if _STORE is None:
        _STORE = SlideStore()
    return _STORE


# 整頁回傳前先整理格式（圖表表格轉句子、備忘稿放前面…，見 clean_format.py）。
# exp_oracle.py 實驗：同樣資訊只改寫法，重點涵蓋率 53% → 71%（顯著）；實際流程支持率 73% → 87%（顯著）。
CLEAN = os.environ.get("RAG_CLEAN", "1") == "1"


def retrieve(question, size=None, mode=None, k=None, n_candidates=None, parent=None):
    size, mode = size or DB_SIZE, mode or MODE
    k, n_candidates = k or TOP_K, n_candidates or N_CANDIDATES
    parent = PARENT if parent is None else parent
    r = get_retriever(size)
    if parent:
        docs = retrieve_parents(r, get_store(), question, mode=mode, k=k, n_candidates=n_candidates)
        if CLEAN:
            from clean_format import clean_slide
            docs = [type(d)(page_content=clean_slide(d.page_content), metadata=dict(d.metadata)) for d in docs]
        return docs
    return r.retrieve(question, mode=mode, k=k, n_candidates=n_candidates)


# num_ctx：Ollama 預設的 context 只有 2048 tokens（依版本不同），送 5 段或整張投影片時會被默默截斷，
# 所以明確設成 8192；qwen2.5:3b 多出的 KV cache 約 0.3GB，GTX 1650 放得下。
llm = ChatOllama(model="qwen2.5:3b", temperature=0.1, num_ctx=8192)

PROMPT = """你是專案問答助理。只能根據下方「參考資料」回答；資料中沒有的內容請回答「資料中沒有提到」，不要猜測。

規則：
1. 每段參考資料開頭的 [專案｜Slide N：標題] 標示它屬於哪個專案、哪張投影片。
2. 問題如果指定了某個專案或子計畫（例如「子 7」），只能使用標題或內文明確屬於它的段落；其他子計畫的問題、數字、做法都不要混進答案。
3. 直接回答問題本身，不要重複問題，也不要照抄參考資料的投影片格式（例如「問題／角色／方法／結果／限制」）。
4. 一律使用繁體中文（台灣用語），不要使用簡體字。
5. 在句子後面用 [編號] 標出這句話來自哪段參考資料，例如「API 回傳含水量 31.5 [3]」；只標實際用到的段落。

參考資料：
{context}

問題：{question}"""

def generate(question: str, hits):
    """給定參考段落，產生回答（檢索和生成分開，實驗時可以直接指定段落，例如 exp_oracle.py）。"""
    context = "\n\n".join(
        f"[{i+1}] ({h.metadata['source']})\n{h.page_content}" for i, h in enumerate(hits)
    )
    reply = llm.invoke(PROMPT.format(context=context, question=question))
    text = to_tw.convert(reply.content).strip()
    # OpenCC 會把「为了解决」誤轉成「為瞭解決」（把「了解」當成一個詞），這裡改回來
    text = text.replace("為瞭解", "為了解")
    # 小模型有時還是會先重複一次問題（「問題：…」），這裡把開頭那行拿掉
    text = re.sub(r"^\s*問題[:：].*\n+", "", text)
    return text


def answer(question: str, **cfg):
    """cfg 可覆寫 size／mode／k／n_candidates／parent，給 eval_answers.py 比較不同設定用。"""
    hits = retrieve(question, **cfg)
    return generate(question, hits), hits


def cited_ids(text: str):
    """回答中用 [n] 引用到的段落編號，例如 {3}。"""
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def _bigrams(s: str):
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def overlap_scores(text: str, hits):
    """估計回答內容來自哪一段：回答的字元 bigram 有多少比例出現在該段（0～1）。
    3B 模型常不照指示標 [編號]，所以用字面重疊當備援；這是近似值，不是模型真正的引用。"""
    a = _bigrams(re.sub(r"\[\d+\]", "", text))
    if not a:
        return [0.0] * len(hits)
    return [len(a & _bigrams(h.page_content.split("\n", 1)[-1])) / len(a) for h in hits]

if __name__ == "__main__":
    text, hits = answer(sys.argv[1])
    print(f"（使用 db_{DB_SIZE}，檢索模式 {MODE}，{'整頁回傳' if PARENT else '回傳 chunk'}，Top-{TOP_K}）")
    print(text)
    used = cited_ids(text)
    scores = overlap_scores(text, hits)
    print("\n檢索到的段落（✓＝回答有標 [編號] 引用；% ＝回答內容與該段的字面重疊度）：")
    for i, (h, s) in enumerate(zip(hits, scores), 1):
        m = h.metadata
        print(f"  {'✓' if i in used else ' '} [{i}] 重疊 {s:.0%}｜{m['source']}｜Slide {m.get('slide', '?')}：{m.get('title', '')}")
