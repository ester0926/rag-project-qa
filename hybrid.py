"""混合檢索：向量（bge-m3＋Chroma）＋ BM25 關鍵字，用 RRF 合併，再用 reranker 重新排序。

為什麼要加：
- 向量檢索擅長「意思相近」，但對代號和數字不夠精準，例如「子 7」「1740 秒」「DATABASE_URL」。
- BM25 是關鍵字比對，剛好補這一塊；兩邊排名用 RRF（Reciprocal Rank Fusion）合併，不用調分數尺度。
- Reranker（交叉編碼器）把「問題＋段落」一起讀，判斷比向量更準，但比較慢，所以只重排前 10 名候選。

BM25 的語料直接從現有的 Chroma 索引讀出來（db.get），不用重建索引，也保證兩邊用的是同一批 chunk。

用法：
    from hybrid import HybridRetriever
    r = HybridRetriever(db)                      # db 是 langchain_chroma.Chroma
    docs = r.retrieve("子 7 遇到什麼問題", mode="hybrid_rerank", k=5)
mode：vector｜bm25｜hybrid｜hybrid_rerank
"""
import math
import re
from collections import Counter

from langchain_core.documents import Document

# ---------------------------------------------------------------- 斷詞
# 中文用「字元 bigram」：不需要斷詞字典，專有名詞（例如「稻穗」「含水量」）也不會被切錯；
# 英文與數字整個詞保留（docker、arm64、1740、database_url）。
_CJK = r"[一-鿿]"
_TOKEN_RE = re.compile(rf"{_CJK}+|[a-z0-9_.\-/]+")


def normalize(text: str) -> str:
    text = text.lower().replace("，", ",")
    text = re.sub(r"子\s*(\d+)", r"子\1", text)          # 「子 7」「子7」統一成「子7」
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)        # 1,740 → 1740
    return text


def tokenize(text: str):
    toks = []
    for m in _TOKEN_RE.finditer(normalize(text)):
        w = m.group(0)
        if re.match(_CJK, w):
            toks += [w[i:i + 2] for i in range(len(w) - 1)] or [w]
        else:
            w = w.strip(".-/")
            if w:
                toks.append(w)
    # 「子7」這種代號另外當成一個完整的詞，讓它的權重更明確
    toks += re.findall(r"子\d+", normalize(text))
    return toks


# ---------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25（k1=1.5, b=0.75）。語料只有幾百個 chunk，自己寫比多裝一個套件清楚。"""

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in corpus_tokens]
        self.len = [len(t) for t in corpus_tokens]
        self.avgdl = sum(self.len) / max(len(self.len), 1)
        n = len(corpus_tokens)
        df = Counter(w for t in corpus_tokens for w in set(t))
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query_tokens):
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for w in query_tokens:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion：每個排名清單給第 r 名 1/(k+r) 分，加總後排序。只看名次，不看原始分數。"""
    score = Counter()
    for ranking in rankings:
        for r, doc_id in enumerate(ranking, 1):
            score[doc_id] += 1 / (k + r)
    return [doc_id for doc_id, _ in score.most_common()]


# ---------------------------------------------------------------- Reranker
class Reranker:
    """交叉編碼器 reranker，預設 BAAI/bge-reranker-base（支援中文）；第一次使用會從 Hugging Face 下載。
    優先用 fastembed（onnxruntime 執行，不需要 PyTorch）：Windows 的「智慧型應用程式控制」會封鎖
    PyTorch 的 DLL（WinError 4551），onnxruntime 不受影響。沒有 fastembed 時才退回 sentence-transformers。"""

    def __init__(self, model_name="BAAI/bge-reranker-base", max_length=512):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder   # 延遲載入：不用 rerank 時不需要裝
            self.backend = "fastembed"
            self.model = TextCrossEncoder(model_name=model_name)
        except ImportError:
            from sentence_transformers import CrossEncoder
            self.backend = "sentence-transformers"
            self.model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query, texts):
        if self.backend == "fastembed":
            return [float(s) for s in self.model.rerank(query, texts)]
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]

    def rerank(self, query, docs):
        if not docs:
            return docs
        scores = self.score(query, [d.page_content for d in docs])
        order = sorted(range(len(docs)), key=lambda i: -scores[i])
        for i in order:
            docs[i].metadata["rerank_score"] = scores[i]
        return [docs[i] for i in order]


_RERANKERS = {}


def get_reranker(model_name="BAAI/bge-reranker-base"):
    """同一個 reranker 模型只載入一次（約 1GB），多個索引共用。"""
    if model_name not in _RERANKERS:
        _RERANKERS[model_name] = Reranker(model_name)
    return _RERANKERS[model_name]


# ---------------------------------------------------------------- 主體
class HybridRetriever:
    def __init__(self, db, reranker_model="BAAI/bge-reranker-base"):
        self.db = db
        data = db.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = {i: Document(page_content=t, metadata=m or {})
                     for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
        self.bm25 = BM25([tokenize(self.docs[i].page_content) for i in self.ids])
        self._reranker_model = reranker_model
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker(self._reranker_model)
        return self._reranker

    def vector_ids(self, query, n):
        # 用 Chroma 原生 query 拿到 id，才能和 BM25 的結果對上同一個 chunk
        res = self.db._collection.query(
            query_embeddings=[self.db.embeddings.embed_query(query)], n_results=n)
        return res["ids"][0]

    def bm25_ids(self, query, n):
        s = self.bm25.scores(tokenize(query))
        order = sorted(range(len(s)), key=lambda i: -s[i])
        return [self.ids[i] for i in order[:n] if s[i] > 0]

    def retrieve(self, query, mode="hybrid_rerank", k=5, n_candidates=10):
        """k＝送給 LLM 的段落數；n_candidates＝reranker 重排的候選數。預設值由 sweep.py 實驗決定（見 README）。"""
        if mode == "vector":
            ids = self.vector_ids(query, k)
        elif mode == "bm25":
            ids = self.bm25_ids(query, k)
        else:
            ids = rrf([self.vector_ids(query, n_candidates), self.bm25_ids(query, n_candidates)])[:n_candidates]
            if mode == "hybrid":
                ids = ids[:k]
        docs = [Document(page_content=self.docs[i].page_content, metadata=dict(self.docs[i].metadata)) for i in ids]
        if mode == "hybrid_rerank":
            docs = self.reranker.rerank(query, docs)[:k]
        return docs


# ---------------------------------------------------------------- 小塊檢索、整頁回傳（small-to-big）
# 與 ingest.py 相同的投影片切分規則（不直接 import ingest.py：它在載入時會讀命令列參數）
PROJECT_NAMES = {
    "thesis": "碩論專案（多模態 LLM 影片配樂推薦）",
    "taide": "TAIDE 專案（國科會農業 AI 計畫：神農 TAIDE 模型容器化與 API 交付驗證）",
    "emotion": "國科會情緒專案（學習情緒轉換與參與度的學習成效預測）",
    "aicup": "AI CUP 2024 競賽專案（太陽能發電量預測）",
}
_SLIDE_RE = re.compile(r"^## Slide (\d+)\s*$", re.M)


def split_slides(text):
    parts = _SLIDE_RE.split(text)
    slides = [(0, "", parts[0].strip())] if parts[0].strip() else []
    for num, body in zip(parts[1::2], parts[2::2]):
        body = body.strip()
        title = next((line.strip() for line in body.splitlines() if line.strip()), "")
        slides.append((int(num), title, body))
    return slides


class SlideStore:
    """每張投影片的完整內容（加上「專案｜Slide N：標題」標頭），當作回傳給 LLM 的「父段落」。
    直接讀 docs/*.md、沿用 ingest.py 的切分規則，所以跟索引裡 chunk 的 source／slide 對得上。"""

    def __init__(self, doc_dir="docs"):
        from pathlib import Path
        self.slides = {}
        for p in sorted(Path(doc_dir).glob("*.md")):
            project = PROJECT_NAMES.get(p.stem, p.stem)
            for num, title, body in split_slides(p.read_text(encoding="utf-8")):
                header = f"[{project}｜Slide {num}：{title}]" if num else f"[{project}]"
                key = (p.as_posix(), num)
                self.slides[key] = Document(page_content=f"{header}\n{body}",
                                            metadata={"source": str(p), "project": project, "slide": num,
                                                      "title": title, "parent": True})

    def get(self, source, slide):
        return self.slides.get((source.replace("\\", "/"), slide))


def retrieve_parents(retriever, store, query, mode="hybrid_rerank", k=3, n_candidates=10):
    """用小塊（例如 300 字）檢索求準，命中後回傳整張投影片求完整。
    依小塊的名次依序換成所屬投影片、去掉重複，取前 k 張。"""
    children = retriever.retrieve(query, mode=mode, k=n_candidates, n_candidates=n_candidates)
    out, seen = [], set()
    for c in children:
        key = (c.metadata.get("source", ""), c.metadata.get("slide"))
        if key in seen:
            continue
        seen.add(key)
        parent = store.get(*key)
        if parent is not None:
            d = Document(page_content=parent.page_content, metadata=dict(parent.metadata))
            if "rerank_score" in c.metadata:
                d.metadata["rerank_score"] = c.metadata["rerank_score"]
            out.append(d)
        if len(out) >= k:
            break
    return out
