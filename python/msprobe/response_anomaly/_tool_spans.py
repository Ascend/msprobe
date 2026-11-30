# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""基于纯 Token ID 的工具调用（tool_call）区间识别与因果分段过滤。

支持主流单/多 token 工具调用协议（Qwen/GLM、DeepSeek 含 DSML、Kimi-K2/K3、Mistral、Llama）：
  - 仅跳过起止标记成对闭合的 tool_call 区间，未闭合起始标记不会丢弃后续内容；
  - 显式 `<think>...</think>` 内不触发跳过，工具调用参数内字面 `</think>` 不打断跳过；
  - 输出原始坐标系下的非工具调用半开切片 `[(start, end), ...]`，避免跨段拼接误报并保留原始 `fired_at`。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 单个起止标记的 token ID 序列（单 token 为 1 元组，多 token 为有序元组）
MarkerSeq = Tuple[int, ...]
# 成对闭合的工具调用起止标记与显式思考起止标记，均为 (start_seq, end_seq)
ToolMarkerPair = Tuple[MarkerSeq, MarkerSeq]
ThinkPair = Tuple[MarkerSeq, MarkerSeq]

# 常见单 token 工具调用起止标记对，覆盖 Qwen/GLM、DeepSeek、Kimi-K2、Mistral、Llama 等主流协议
SINGLE_TOOL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
    ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
    ("<|tool_call_begin|>", "<|tool_call_end|>"),
    ("<|tool_call|>", "<|/tool_call|>"),
    ("<|call|>", "<|/call|>"),
    ("<function_call>", "</function_call>"),
    ("<|plugin|>", "<|/plugin|>"),
    ("<|action_start|>", "<|action_end|>"),
    ("[TOOL_CALLS]", "[/TOOL_CALLS]"),
    ("<|python_tag|>", "<|eom_id|>"),
)
# 常见单 token 显式思考起止标记对；其区间内出现的 tool_call 标记视为思维链引用，不触发跳过
SINGLE_THINK_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|thought_start|>", "<|thought_end|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("[THINK]", "[/THINK]"),
    ("<thought>", "</thought>"),
)

# DeepSeek DSML 容器标签（V3.2 function_calls / V4 tool_calls / V4.1 前导空格 calls）
_DSML_TAGS = ("function_calls", "tool_calls", " calls")
# DSML 标签（含 ByteLevel 空格 Ġ 与 SentencePiece 空格 ▁ 形式）的全部非空子串，
# 用于读取 tokenizer.json 的 merges 时按需剪枝，仅保留与 DSML 标签编码相关的合并规则
_DSML_SUBS = frozenset(
    s[i:j]
    for s in ("function_calls", "tool_calls", " calls", "\u0120calls", "\u2581calls")
    for i in range(len(s))
    for j in range(i + 1, len(s) + 1)
)
# 自动识别所需的全部单 token 候选词片（单 token 起止对、Kimi-K3 XTML 及 DeepSeek DSML 前缀）
_ALL_CANDIDATES: Tuple[str, ...] = (
    *(t for p in (*SINGLE_TOOL_PAIRS, *SINGLE_THINK_PAIRS) for t in p),
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    "tools",
    "think",
    "｜DSML｜",
    "<dsml:",
    "</dsml:",
)
# 与区间标记识别相关的词片全集，供 _vocab.py 在解析 tokenizer_config.json 时按需筛选附加词片
SPAN_RELEVANT_PIECES = frozenset(_ALL_CANDIDATES) | _DSML_SUBS


def _build_dsml_merge_ranks(merges: Sequence[Any]) -> Dict[Tuple[str, str], int]:
    """从 BPE merges 列表中筛选与 DSML 标签子串相关的合并规则，返回 (left, right) -> rank 优先级映射。

    兼容 tokenizer.json 中 "a b" 字符串与 ["a", "b"] 二元组两种 merges 存储格式；
    仅保留合并结果落入 _DSML_SUBS 的条目，避免为少量固定标签构造全量词表合并表。
    """
    ranks: Dict[Tuple[str, str], int] = {}
    for rank, item in enumerate(merges):
        parts = item.split(" ") if isinstance(item, str) else item
        if isinstance(parts, (list, tuple)) and len(parts) == 2 and all(isinstance(x, str) for x in parts):
            if parts[0] + parts[1] in _DSML_SUBS:
                ranks[(parts[0], parts[1])] = rank
    return ranks


def _bpe_encode_ascii(
    text: str,
    piece_to_id: Dict[str, int],
    merge_ranks: Dict[Tuple[str, str], int],
    space_char: Optional[str] = None,
) -> Optional[MarkerSeq]:
    """在无实时分词器对象时，按 BPE 合并优先级离线编码 ASCII 标签文本为 token ID 序列。

    若文本包含空格，优先替换为显式指定的 space_char（如 ByteLevel 的 Ġ 或 SentencePiece 的 ▁），
    未指定时按词表命中情况回退推断；若初始单字符或合并后词片不在 piece_to_id 中，返回 None。
    """
    if " " in text:
        # 优先使用调用方指定的空格表示字符，否则按词表存在性依次回退至 Ġ -> ▁ -> 普通空格
        rep = space_char or ("\u0120" if "\u0120" in piece_to_id else ("\u2581" if "\u2581" in piece_to_id else " "))
        text = text.replace(" ", rep)
    syms = list(text)
    if any(ch not in piece_to_id for ch in syms):
        return None
    # 按 BPE 规则循环查找当前相邻对中 rank 最小（优先级最高）的一对并自左向右贪心合并
    while len(syms) > 1:
        best = min(((merge_ranks[p], p) for p in zip(syms, syms[1:]) if p in merge_ranks), default=None)
        if best is None:
            break
        pa, pb = best[1]
        merged: List[str] = []
        i, n = 0, len(syms)
        while i < n:
            if i + 1 < n and syms[i] == pa and syms[i + 1] == pb:
                merged.append(pa + pb)
                i += 2
            else:
                merged.append(syms[i])
                i += 1
        syms = merged
    return tuple(int(piece_to_id[s]) for s in syms) if all(s in piece_to_id for s in syms) else None


def _encode_via_fn(encode_fn: Callable[[str], Any], text: str) -> Optional[MarkerSeq]:
    """安全调用分词器编码回调将 text 转为 token ID 元组；兼容 Encoding.ids 与普通序列，异常或空结果返回 None。"""
    try:
        res = encode_fn(text)
    except Exception:
        return None
    ids = res.ids if hasattr(res, "ids") else res
    return tuple(int(x) for x in ids) if ids else None


def detect_span_markers(
    piece_to_id: Dict[str, int],
    chunks: Optional[Sequence[bytes]] = None,
    merges: Optional[Sequence[Any]] = None,
    encode_fn: Optional[Callable[[str], Any]] = None,
    space_char: Optional[str] = None,
) -> Tuple[Tuple[ToolMarkerPair, ...], Tuple[ThinkPair, ...]]:
    """单次扫描词表，自动识别工具调用起止序列与显式思考起止标记对（不要求 special=True）。

    支持三类协议来源：
      1. SINGLE_TOOL_PAIRS / SINGLE_THINK_PAIRS 中的单 token 起止对；
      2. Kimi-K3 XTML 多 token 标记（<|open|>tools<|sep|> 与 <|open|>think<|sep|>）；
      3. DeepSeek DSML 多 token 容器标记（优先经 encode_fn 实时编码，不可用时回退至 merges 离线 BPE 推导）。
    返回 (tool_call_markers, think_pairs)，未识别到的协议自动跳过。
    """
    # 仅对未在 piece_to_id 直接命中的少量候选标记按需反查 chunks 字节，避免构造全词表 dict
    bytes_to_id: Dict[bytes, int] = {}
    if chunks is not None:
        needed = {s.encode("utf-8") for s in _ALL_CANDIDATES if s not in piece_to_id}
        if needed:
            for i, b in enumerate(chunks):
                if b in needed and b not in bytes_to_id:
                    bytes_to_id[b] = i
                    if len(bytes_to_id) == len(needed):
                        break

    def lookup(text: str) -> Optional[int]:
        """优先查词片字符串表，未命中时回退至 chunks UTF-8 字节反查表。"""
        tid = piece_to_id.get(text)
        return int(tid) if tid is not None else bytes_to_id.get(text.encode("utf-8"))

    tools: Dict[MarkerSeq, MarkerSeq] = {}
    thinks: Dict[MarkerSeq, MarkerSeq] = {}

    # 1) 识别单 token 工具调用与思考起止标记对（起止 token 均存在于词表才注册）
    for s_tok, e_tok in SINGLE_TOOL_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            tools.setdefault((sid,), (eid,))
    for s_tok, e_tok in SINGLE_THINK_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            thinks.setdefault((sid,), (eid,))

    # 2) 识别 Kimi-K3 XTML 多 token 标记：<|open|>tools<|sep|> 与 <|open|>think<|sep|>
    id_open, id_close, id_sep = lookup("<|open|>"), lookup("<|close|>"), lookup("<|sep|>")
    if id_open is not None and id_close is not None and id_sep is not None:
        id_tools, id_think = lookup("tools"), lookup("think")
        if id_tools is not None:
            tools.setdefault((id_open, id_tools, id_sep), (id_close, id_tools, id_sep))
        if id_think is not None:
            thinks.setdefault((id_open, id_think, id_sep), (id_close, id_think, id_sep))

    # 3) 识别 DeepSeek DSML 多 token 标记（去掉外侧 '<'、'</'、'>'，保证跨 BPE 上下文稳定匹配）
    dsml_specs: List[Tuple[str, int, str, int]] = []
    id_dsml = lookup("｜DSML｜")
    if id_dsml is not None:
        dsml_specs.append(("｜DSML｜", id_dsml, "｜DSML｜", id_dsml))
    id_xml_s, id_xml_e = lookup("<dsml:"), lookup("</dsml:")
    if id_xml_s is not None and id_xml_e is not None:
        dsml_specs.append(("<dsml:", id_xml_s, "</dsml:", id_xml_e))

    if dsml_specs:
        # 延迟构造 DSML 子集 merge 优先级表，并按标签缓存 BPE 尾部序列供多种前缀规格复用
        ranks: Optional[Dict[Tuple[str, str], int]] = None
        for tag in _DSML_TAGS:
            tail: Optional[MarkerSeq] = None
            tail_ready = False
            for sp, sid, ep, eid in dsml_specs:
                # 优先使用实时分词器编码，并校验首 token 与前缀一致且总长 >= 2
                if encode_fn is not None:
                    s_seq = _encode_via_fn(encode_fn, sp + tag)
                    e_seq = s_seq if sp == ep else _encode_via_fn(encode_fn, ep + tag)
                    if s_seq and e_seq and len(s_seq) >= 2 and s_seq[0] == sid and e_seq[0] == eid:
                        tools.setdefault(s_seq, e_seq)
                        continue
                # 无实时编码回调或编码未命中时，回退至 merges 离线推导标签尾部并拼接前缀 token ID
                if merges is not None:
                    if not tail_ready:
                        ranks = _build_dsml_merge_ranks(merges) if ranks is None else ranks
                        tail = _bpe_encode_ascii(tag, piece_to_id, ranks, space_char=space_char)
                        tail_ready = True
                    if tail is not None:
                        tools.setdefault((sid,) + tail, (eid,) + tail)

    return tuple(tools.items()), tuple(thinks.items())


def detect_tool_call_markers(*args: Any, **kwargs: Any) -> Tuple[ToolMarkerPair, ...]:
    """detect_span_markers 的便捷封装，仅返回从分词器词表自动识别出的工具调用起止 token 序列对。"""
    return detect_span_markers(*args, **kwargs)[0]


def _normalize_seq(seq: Any, label: str, vocab_size: Optional[int] = None) -> MarkerSeq:
    """将单个起止标记规范化为非空整数 token ID 元组，并校验元素类型与词表范围。

    支持传入单个整数 token ID 或非空 list / tuple / np.ndarray，显式拒绝 bool / np.bool_；
    若指定 vocab_size，要求所有 ID 落在 [0, vocab_size) 内，否则抛出携带 label 上下文的 ValueError。
    """
    # Python 中 bool 为 int 子类，需显式排除 bool / np.bool_ 避免误当作 token ID 0/1
    is_int = isinstance(seq, (int, np.integer)) and not isinstance(seq, (bool, np.bool_))
    raw = (seq,) if is_int else seq
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) == 0:
        raise ValueError(f"{label} must be a token id or non-empty sequence of token ids, got {seq!r}")
    out: List[int] = []
    for x in raw:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"{label} must contain integer token ids, got {x!r}")
        tid = int(x)
        if tid < 0 or (vocab_size is not None and tid >= vocab_size):
            raise ValueError(f"{label} token id {tid} out of range")
        out.append(tid)
    return tuple(out)


def _normalize_pairs(pairs: Any, label: str, vocab_size: Optional[int] = None) -> Tuple[ToolMarkerPair, ...]:
    """将起止标记对集合校验并规范化为去重后的 ((start_seq, end_seq), ...) 元组。

    入参为 None 时返回空元组；拒绝 str / bytes（防止非法字符串被逐字符迭代）；
    逐项要求为二元组/二元列表 (start, end) 并调用 _normalize_seq 校验元素类型与词表范围；
    若存在相同的起始序列 start_seq，按首次出现顺序保留第一条配对。
    """
    if pairs is None:
        return ()
    if isinstance(pairs, (str, bytes)):
        raise ValueError(f"{label} must be 'auto', None, or a sequence of (start, end) pairs, got {pairs!r}")
    out: Dict[MarkerSeq, MarkerSeq] = {}
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"each {label} entry must be a (start, end) pair, got {item!r}")
        s = _normalize_seq(item[0], f"{label} start", vocab_size)
        e = _normalize_seq(item[1], f"{label} end", vocab_size)
        out.setdefault(s, e)
    return tuple(out.items())


def resolve_tool_call_markers(
    tables: Dict[str, Any],
    tool_call_markers: Any = "auto",
    think_pairs: Any = "auto",
    vocab_size: Optional[int] = None,
) -> Tuple[Tuple[ToolMarkerPair, ...], Tuple[ThinkPair, ...]]:
    """结合词表元数据与调用方配置，解析最终生效的 (tool_call_markers, think_pairs)。

    解析规则：
      - tool_call_markers 为 None 或解析结果为空时，直接禁用区间跳过并返回 ((), ())；
      - 取值 'auto' 时从 tables 属性（或回退字典键 _tool_call_markers / _think_pairs）读取自动识别结果，
        若提供 vocab_size 则静默过滤越界 ID（兼容 tokenizer_config.json 中超出实际词表的附加标记）；
      - 显式传入自定义标记对时，启用严格校验并在越界或格式非法时抛出 ValueError。
    """
    if tool_call_markers is None:
        return (), ()

    def resolve_one(val: Any, name: str):
        """解析单个标记配置项：'auto' 读取词表元数据并容错过滤越界项，显式配置执行严格校验。"""
        if isinstance(val, str) and val == "auto":
            norm = _normalize_pairs(getattr(tables, name, tables.get(f"_{name}", ())), name)
            if vocab_size is None:
                return norm
            return tuple((s, e) for s, e in norm if all(t < vocab_size for t in s) and all(t < vocab_size for t in e))
        return _normalize_pairs(val, name, vocab_size=vocab_size)

    spans = resolve_one(tool_call_markers, "tool_call_markers")
    if not spans:
        return (), ()
    thinks = () if think_pairs is None else resolve_one(think_pairs, "think_pairs")
    return spans, thinks


def _index_by_first(pairs: Sequence[Tuple[MarkerSeq, Any]]) -> Dict[int, List[Tuple[List[int], Any]]]:
    """按起始序列的首个 token ID 建立倒排索引，同桶内按长度降序排列以支持最长前缀优先匹配。

    同时将起始序列预转为 list，便于扫描阶段与 tok_list 切片直接做等值比较。
    """
    idx: Dict[int, List[Tuple[List[int], Any]]] = {}
    for s, e in pairs:
        idx.setdefault(s[0], []).append((list(s), e))
    for entries in idx.values():
        entries.sort(key=lambda item: -len(item[0]))
    return idx


def _find_seq(tok_list: List[int], seq: MarkerSeq, start: int) -> int:
    """在 tok_list[start:] 中查找目标 token 序列 seq 的首次出现下标，未命中返回 -1。

    借助 list.index 沿首 token 快速跳跃定位；多 token 序列校验完整切片，
    失配时步进 1 位继续查找以正确处理重叠前缀（如在 [1, 1, 1, 2] 中查找 (1, 1, 2)）。
    """
    first, k = seq[0], len(seq)
    target = list(seq) if k > 1 else None
    limit, pos = len(tok_list) - k + 1, start
    while pos < limit:
        try:
            pos = tok_list.index(first, pos, limit)
        except ValueError:
            return -1
        if target is None or tok_list[pos : pos + k] == target:
            return pos
        pos += 1
    return -1


def split_non_tool_segments(
    tokens: Sequence[int],
    tool_call_markers: Tuple[ToolMarkerPair, ...],
    think_pairs: Tuple[ThinkPair, ...] = (),
    tool_spans: Optional[List[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """因果扫描 token 序列，返回所有非 tool_call 区间在原始序列中的半开切片 [(start, end), ...]。

    扫描语义：
      - 快路径：若序列中不出现任何工具起始首 token，直接返回 [(0, n)]，避免构造 Python 列表；
      - 思考区保护：显式 <think>...</think> 内出现的 tool_call 标记不触发跳过（未闭合思考区保护至序列末尾）；
      - 闭合校验：仅当 tool_call 起始标记匹配到对应结束标记时才跳过该区间（期间字面 </think> 不打断跳过），
        未闭合起始标记仅推进游标继续向后扫描，不丢弃尾部内容，也不影响后续闭合调用的跳过；
      - 工具区间输出：当传入 tool_spans 列表时，按扫描顺序追加所有成对闭合的 tool_call 半开区间 (start, end)。
    """
    tok = np.asarray(tokens, dtype=np.int64)
    n = len(tok)
    if n == 0 or not tool_call_markers:
        return [(0, n)] if n else []

    # 1) 向量化快路径预检：无任何工具起始首 token 命中时直接返回整段，免去思考标记扫描与 list 转换
    tool_firsts = {s[0] for s, _ in tool_call_markers}
    tool_hits = (
        np.flatnonzero(tok == next(iter(tool_firsts)))
        if len(tool_firsts) == 1
        else np.flatnonzero(np.isin(tok, np.fromiter(tool_firsts, dtype=np.int64)))
    )
    if not len(tool_hits):
        return [(0, n)]

    # 2) 汇总工具与思考起始首 token 的候选下标并建立倒排索引（think_firsts 已被包含时直接复用 tool_hits）
    think_firsts = {s[0] for s, _ in think_pairs}
    cand_pos = (
        tool_hits.tolist()
        if think_firsts <= tool_firsts
        else np.flatnonzero(np.isin(tok, np.fromiter(tool_firsts | think_firsts, dtype=np.int64))).tolist()
    )
    tool_by_first, think_by_first = _index_by_first(tool_call_markers), _index_by_first(think_pairs)
    tok_list = tok.tolist()

    def match(table: Dict[int, List[Tuple[List[int], Any]]], pos: int) -> Tuple[int, Any]:
        """在 pos 处按倒排桶（已按长度降序）执行最长前缀匹配，返回 (匹配长度, 结束序列) 或 (0, None)。"""
        for s_list, end_seq in table.get(tok_list[pos], ()):
            if tok_list[pos : pos + len(s_list)] == s_list:
                return len(s_list), end_seq
        return 0, None

    # 3) 按候选位置因果推进：cursor 标记已消费区间右边界，seg_start 标记当前待输出的非工具切片起点
    segs: List[Tuple[int, int]] = []
    seg_start = cursor = 0
    for pos in cand_pos:
        if pos < cursor:
            continue
        # 优先判定思考区：进入后跳过至思考结束标记（未闭合则保护至末尾），屏蔽思考内容中的工具标记引用
        k, end_seq = match(think_by_first, pos)
        if k:
            end_pos = _find_seq(tok_list, end_seq, pos + k)
            cursor = n if end_pos < 0 else end_pos + len(end_seq)
            continue
        # 判定工具调用区：仅跳过成对闭合区间，未闭合时仅推进 cursor 以继续识别后续闭合调用
        k, end_seq = match(tool_by_first, pos)
        if k:
            end_pos = _find_seq(tok_list, end_seq, pos + k)
            if end_pos < 0:
                cursor = pos + k
                continue
            if pos > seg_start:
                segs.append((seg_start, pos))
            end = end_pos + len(end_seq)
            if tool_spans is not None:
                tool_spans.append((pos, end))
            cursor = seg_start = end

    if seg_start < n:
        segs.append((seg_start, n))
    return segs
