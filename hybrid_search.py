# -*- coding: utf-8 -*-
"""
多路召回 + 重排（RAG 检索增强版）
==================================
【解决的问题】原 tools.search_knowledge 只有"单路向量检索"。
  向量检索擅长"语义相近"——问"营收"能命中写"营业收入"的句子；
  但它对"精确关键词 / 具体数字"不敏感——"3.5亿元""同比增长25.3%"这类
  硬信息用关键词字面匹配往往更准。单路向量容易漏掉它们。

【本文件的思路】两路召回 → 融合 → （可选）重排：
    1. vector_search   向量召回：pgvector 余弦距离（语义相关）
    2. keyword_search  关键词召回：jieba 分词 + ILIKE 字面匹配（精确命中）
    3. rrf_fusion      倒数排名融合（RRF）：把两路的排名合并成一份候选
    4. rerank          交叉编码器重排（bge-reranker-v2-m3，需 8002 服务在线）
                        —— 比"向量相似度"更精细地判断 query 与候选的相关性
    5. hybrid_search   编排以上，输出与 tools.search_knowledge 同格式的文本

【与 tools.py 的关系】
    tools.search_knowledge = 单路向量检索（旧）
    hybrid_search           = 多路召回 + 重排（新，输出格式一致，Agent 里可无缝替换）

【依赖的服务】
    - embedding：127.0.0.1:8001（向量召回用）
    - rerank   ：127.0.0.1:8002（重排用，可选；不在线则自动降级，不影响主流程）
"""
from __future__ import annotations

import os

import jieba
import psycopg
import requests

from config import cfg

# rerank 服务地址（可加进 config.py；这里先用环境变量 + 默认值）
RERANK_URL = os.getenv("TD_RERANK_URL", "http://127.0.0.1:8002/rerank")

# 每路召回的候选条数（召回阶段宁多勿少，融合/重排后再截断到 top_k）
_CANDIDATE_K = 20


# ============================================================
# 基础辅助
# ============================================================

def _embed(text: str) -> list[float]:
    """把文本变成 1024 维向量。与 tools._embed_query 等价，独立实现保持本模块自包含。"""
    resp = requests.post(
        cfg.embed_url,
        json={"texts": [text], "batch_size": 1, "max_length": 512},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["vectors"][0]


def _vector_str(v: list[float]) -> str:
    """向量 → pgvector 字符串字面量 '[0.1,0.2,...]'。"""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _tokenize(query: str) -> list[str]:
    """把 query 切成关键词（用于关键词召回）。

    规则：jieba 分词 → 去掉单字/纯数字 → 去重保序。
    例："百诚医药 2023 营业收入" → ["百诚医药", "营业收入"]（"2023" 是纯数字被过滤）
    """
    words, seen = [], set()
    for w in jieba.cut(query):
        w = w.strip()
        if len(w) < 2 or w.isdigit():   # 单字、纯数字对字面匹配无意义
            continue
        if w not in seen:
            seen.add(w)
            words.append(w)
    return words


# ============================================================
# 路 1：向量召回
# ============================================================

def vector_search(query: str, top_k: int = _CANDIDATE_K, stock_code: str | None = None) -> list[dict]:
    """向量召回：与 tools.search_knowledge 的 SQL 一致，但返回结构化 list 而非格式化文本。

    返回每个元素是一行候选，含 child_id（融合时去重用）、score（余弦相似度）、content 等。
    """
    vs = _vector_str(_embed(query))
    filters = ["TRUE"]
    # 占位符按 SQL 中出现的顺序绑定：SELECT 的向量 → WHERE 的 stock_code → ORDER BY 的向量 → LIMIT
    params: list = [vs]
    if stock_code:
        filters.append("d.stock_code = %s")
        params.append(str(stock_code).strip().zfill(6))
    params.append(vs)
    params.append(top_k)

    sql = f"""
        SELECT
            c.child_id, c.parent_id,
            d.doc_id, d.title, d.stock_name, d.source_type, d.publish_date::text,
            p.content,
            1 - (c.embedding <=> %s::vector) AS score
        FROM {cfg.schema}.child_chunks c
        JOIN {cfg.schema}.parent_chunks p ON p.parent_id = c.parent_id
        JOIN {cfg.schema}.documents   d ON d.doc_id = c.doc_id
        WHERE {" AND ".join(filters)}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """

    cols = ["child_id", "parent_id", "doc_id", "title", "stock_name", "source_type", "publish_date", "content", "score"]
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    return [dict(zip(cols, row)) for row in rows]


# ============================================================
# 路 2：关键词召回
# ============================================================

def keyword_search(query: str, top_k: int = _CANDIDATE_K, stock_code: str | None = None) -> list[dict]:
    """关键词召回：对 query 分词后，用 ILIKE 做字面匹配，按"命中词数"排序。

    说明：
      - 用 ILIKE '%词%' 做包含匹配（中文无大小写，ILIKE 与 LIKE 等价）
      - "命中词数越多 → 越相关"：这是朴素的相关性打分，生产环境可换成
        PostgreSQL 全文检索（to_tsvector + zhparser/pg_jieba 分词）或 pg_trgm 索引
    """
    words = _tokenize(query)
    if not words:
        return []

    or_clause = " OR ".join(["c.content ILIKE %s"] * len(words))
    filters = [f"({or_clause})"]
    params: list = [f"%{w}%" for w in words]
    if stock_code:
        filters.append("d.stock_code = %s")
        params.append(str(stock_code).strip().zfill(6))

    sql = f"""
        SELECT
            c.child_id, c.parent_id,
            d.doc_id, d.title, d.stock_name, d.source_type, d.publish_date::text,
            p.content
        FROM {cfg.schema}.child_chunks c
        JOIN {cfg.schema}.parent_chunks p ON p.parent_id = c.parent_id
        JOIN {cfg.schema}.documents   d ON d.doc_id = c.doc_id
        WHERE {" AND ".join(filters)}
        LIMIT %s
    """
    params.append(200)

    cols = ["child_id", "parent_id", "doc_id", "title", "stock_name", "source_type", "publish_date", "content"]
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    # 命中词数在 Python 里统计（避免 SQL 占位符顺序混乱，逻辑更直观）
    results = []
    for row in rows:
        item = dict(zip(cols, row))
        content = item["content"] or ""
        hits = sum(1 for w in words if w in content)
        item["hits"] = hits
        item["score"] = hits / len(words)   # 命中率归一化到 0~1，与向量相似度同量纲
        results.append(item)
    results.sort(key=lambda x: (-x["hits"], x["child_id"]))
    return results[:top_k]


# ============================================================
# 融合：RRF（Reciprocal Rank Fusion）
# ============================================================

def rrf_fusion(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """倒数排名融合：把多路召回的结果合并成一份候选。

    原理：某候选在一路里排得越靠前，越重要。用 1/(k+rank) 累加各路得分，
          不依赖各路原始分数的量纲（向量相似度 vs 命中数不可直接相加，RRF 解决这点）。

    参数：
        ranked_lists: 多路召回结果（每路已按相关性降序）
        k: RRF 平滑常数，经典值 60

    返回：按 RRF 得分降序的候选 list（每个 dict 额外带 "rrf" 字段）。
    """
    scores: dict[int, float] = {}
    items: dict[int, dict] = {}

    for lst in ranked_lists:
        for rank, item in enumerate(lst):
            key = item["child_id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            items.setdefault(key, item)      # 保留第一次出现的元数据

    merged = []
    for key, rrf in sorted(scores.items(), key=lambda kv: -kv[1]):
        item = dict(items[key])
        item["rrf"] = rrf
        merged.append(item)
    return merged


def _dedup_by_parent(items: list[dict]) -> list[dict]:
    """按父块去重：多个子块可能同属一个父块，最终喂给 LLM 的是父块内容，去重避免重复。"""
    seen, out = set(), []
    for item in items:
        pid = item.get("parent_id")
        if pid is None:  # 兼容没有 parent_id 的字段（向量/关键词召回没取，这里不涉及）
            out.append(item)
        elif pid not in seen:
            seen.add(pid)
            out.append(item)
    return out


# ============================================================
# 重排：bge-reranker（可选，服务不在线则降级）
# ============================================================

def rerank(query: str, candidates: list[dict], top_k: int = 6) -> list[dict] | None:
    """交叉编码器重排：把 query 与每个候选拼成 [query, doc] 对，用 bge-reranker-v2-m3 打分。

    比"向量相似度"更准——cross-encoder 直接建模 query-doc 的交互，
    能区分"字面像但语义无关"的候选。

    返回 None 表示 rerank 服务不可用（调用方应降级为直接使用融合结果）。
    """
    docs = [c["content"] for c in candidates]
    try:
        resp = requests.post(
            RERANK_URL,
            json={"query": query, "documents": docs, "top_k": top_k},
            timeout=120,
        )
        resp.raise_for_status()
        ranked = resp.json()["results"]        # [{index, score, text}]
    except requests.exceptions.RequestException:
        return None                            # 服务不可用 → 降级

    out = []
    for r in ranked:
        item = dict(candidates[r["index"]])
        item["rerank_score"] = r["score"]
        out.append(item)
    return out


# ============================================================
# 编排入口
# ============================================================

_TYPE_LABEL = {
    "financial_report": "财务报告",
    "stock_research": "个股研报",
    "industry_research": "行业研报",
}


def _format(items: list[dict]) -> str:
    """把候选格式化成与 tools.search_knowledge 一致的文本，供 LLM 阅读。"""
    if not items:
        return "知识库中没有检索到相关内容。请尝试更换检索关键词。"
    blocks = []
    for i, it in enumerate(items, start=1):
        label = it.get("stock_name") or _TYPE_LABEL.get(it.get("source_type"), it.get("source_type"))
        score = it.get("rerank_score", it.get("score", 0.0))
        header = f"【{i}】{it['title']}（{label}，{it.get('publish_date') or '日期未知'}，相关度 {float(score):.3f}）"
        blocks.append(f"{header}\n{it['content']}")
    return "\n\n".join(blocks)


def hybrid_search(query: str, top_k: int = 6, stock_code: str | None = None,
                  use_rerank: bool = True) -> str:
    """多路召回 + 重排的总入口。

    流程：向量召回 + 关键词召回 → RRF 融合 → 父块去重 →（可选）rerank → 截断 → 格式化
    """
    vec = vector_search(query, _CANDIDATE_K, stock_code)
    kw = keyword_search(query, _CANDIDATE_K, stock_code)
    fused = rrf_fusion([vec, kw])
    fused = _dedup_by_parent(fused)

    if use_rerank and fused:
        ranked = rerank(query, fused, top_k)
        if ranked is not None:
            fused = ranked

    return _format(fused[:top_k])


# ============================================================
# 自测：对比"单路向量"与"多路召回+重排"
# ============================================================

if __name__ == "__main__":
    import sys

    from tools import search_knowledge as old_vector_search

    question = sys.argv[1] if len(sys.argv) > 1 else "百诚医药 2023 营业收入"

    print("========== 单路向量检索（旧 tools.search_knowledge） ==========")
    print(old_vector_search(question, top_k=3))

    print("\n========== 多路召回 + 重排（新 hybrid_search） ==========")
    print(hybrid_search(question, top_k=3))

    # 提示 rerank 服务状态
    try:
        requests.get(RERANK_URL.rsplit("/", 1)[0] + "/health", timeout=3).raise_for_status()
        print("\n[提示] rerank 服务在线，已启用重排。")
    except requests.exceptions.RequestException:
        print("\n[提示] rerank 服务（8002）不在线，本次已降级为 RRF 融合。启动命令见泰迪杯部署手册。")
