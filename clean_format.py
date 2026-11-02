"""把 markitdown 轉出的投影片文字，整理成小模型比較好讀的格式。只改「寫法」，不增減資訊：
1. 圖表表格 → 句子：「| GPU | 60.0 |」變成「GPU：秒 60.0」
2. 備忘稿（完整句子）放前面，投影片上零碎的字詞放後面
3. 拿掉時間標記（【5:35–6:35｜約 60 秒】）、【逐字稿】標籤、單獨一行的頁碼、投影片的圖示字元
4. 零碎的短行合併成一行，用「；」分隔
規則是固定的、可重跑，不是人工改寫，避免不小心把答案寫得更明顯。
用法（看效果）：python clean_format.py taide 9
"""
import re

_TIME_MARK = re.compile(r"^【[0-9:：–\-~～ ]+[｜|][^】]*】\s*$|^【[^】]*逐字稿[^】]*】\s*$|^【\d+:\d+[^】]*】\s*$")


def _table_to_sentences(lines):
    """lines：一個 markdown 表格的所有行（含表頭與分隔線）。回傳句子列表。"""
    rows = []
    for l in lines:
        if re.match(r"^\|\s*-{2,}", l):
            continue
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return [" ".join(lines)]
    head, body = rows[0], rows[1:]
    out = []
    for r in body:
        label = r[0]
        vals = [f"{h} {v}" if h and h != "Category" else v for h, v in zip(head[1:], r[1:]) if v]
        out.append(f"{label}：" + "、".join(vals))
    return ["；".join(out) + "。"]


def _merge_table_rows(lines):
    """markitdown 會把一格裡的換行拆成兩行（例如「CPU 4 核」／「（廠商主機） | 1740.0 |」），先接回去。"""
    merged, buf = [], ""
    for l in lines:
        if buf:
            buf += " " + l.strip()
            if buf.rstrip().endswith("|"):
                merged.append(buf); buf = ""
            continue
        if l.lstrip().startswith("|") and not l.rstrip().endswith("|"):
            buf = l.strip()
            continue
        merged.append(l)
    if buf:
        merged.append(buf)
    return merged


def _convert_tables(text):
    lines = _merge_table_rows(text.split("\n"))
    out, i = [], 0
    while i < len(lines):
        l = lines[i]
        # 表格最後一列後面常直接黏著下一段文字（「| 23:00 | 0.1 |過去 60 步…」），先拆開
        m = re.match(r"^(\|.*\|)([^|]+)$", l.strip())
        if m and l.strip().startswith("|"):
            lines[i] = m.group(1)
            lines.insert(i + 1, m.group(2))
            l = lines[i]
        if l.strip().startswith("|"):
            j = i
            block = []
            while j < len(lines) and lines[j].strip().startswith("|"):
                mm = re.match(r"^(\|.*\|)([^|]+)$", lines[j].strip())
                if mm:
                    block.append(mm.group(1)); lines.insert(j + 1, mm.group(2)); j += 1
                    break
                block.append(lines[j].strip()); j += 1
            out += _table_to_sentences(block)
            i = j
            continue
        out.append(re.sub(r"^###\s*Chart:?\s*", "圖表：", l))
        i += 1
    return "\n".join(out)


def _tidy(text, merge_short=True):
    lines = []
    for l in text.split("\n"):
        s = l.strip()
        if not s or _TIME_MARK.match(s) or re.fullmatch(r"\d{1,2}", s) or s == "圖表：":
            continue
        lines.append(s)
    if not merge_short:
        return "\n".join(lines)
    out, frag = [], []
    for s in lines:
        if len(s) <= 14 and not s.startswith(("Q：", "A：", "【")):
            frag.append(s)
            continue
        if frag:
            out.append("；".join(frag)); frag = []
        out.append(s)
    if frag:
        out.append("；".join(frag))
    return "\n".join(out)


def clean_slide(page_content):
    """輸入 SlideStore 的投影片內容（第一行是標頭），回傳整理後的版本。"""
    page_content = re.sub(r"[\ue000-\uf8ff]", "", page_content)   # 投影片圖示字型（私用區字元），對模型沒有意義
    header, _, body = page_content.partition("\n")
    slide, _, notes = body.partition("### Notes:")
    slide = _tidy(_convert_tables(slide), merge_short=True)
    notes = _tidy(_convert_tables(notes), merge_short=False)
    notes = notes.replace("【若被追問】", "補充問答：")
    parts = [header]
    if notes.strip():
        parts.append("講者說明：\n" + notes)
    if slide.strip():
        parts.append("投影片重點：\n" + slide)
    return "\n".join(parts)


if __name__ == "__main__":
    import sys
    from hybrid import SlideStore
    st = SlideStore()
    doc = st.get(f"docs/{sys.argv[1]}.md", int(sys.argv[2]))
    print(clean_slide(doc.page_content))
