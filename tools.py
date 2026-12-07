# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any

import psycopg
import requests

from config import cfg


# ============================================================
# 内部函数：查询向量化
# ============================================================

def _embed_query(query: str) -> list[float]:
    """
    把一段检索文本变成 1024 维向量。

    参数：
        query: 待向量化的文本，如 "昭衍新药 2023 半年度 营业收入"
               （由 LLM 自主生成，不再靠代码关键词表）

    调用方式：
        POST http://127.0.0.1:8001/embed        ← BGE-M3 服务（Q_ASystem 环境起的）
        请求体 {"texts": [query], "batch_size": 1, "max_length": 512}
        响应体 {"vectors": [[0.021, -0.113, ...]], "dim": 1024}

    返回：
        list[float]，长度 1024 的向量

    为什么要 max_length=512：
        检索 query 通常很短，512 token 足够，比入库时的 1024 更快。
        （入库用的是文档子块，长文本才需要 1024）

    注意：与入库必须同一个模型——向量空间才一致，相似度才有意义。
    """
    resp = requests.post(
        cfg.embed_url,
        json={"texts": [query], "batch_size": 1, "max_length": 512},
        timeout=300,
    )
    resp.raise_for_status()                     # HTTP 非 2xx 直接抛错
    payload = resp.json()
    if payload.get("dim") != cfg.embed_dimension:
        raise ValueError(f"embedding 维度异常: {payload.get('dim')}（应为 {cfg.embed_dimension}）")
    return payload["vectors"][0]


# ============================================================
# 工具 1：向量检索（核心）
# ============================================================

def search_knowledge(query: str, top_k: int | None = None, stock_code: str | None = None) -> str:
    """
    向量检索知识库（财报 + 研报），返回给 LLM 阅读的文本。

    参数（由 LLM 通过 JSON action 传入）：
        query       检索文本，如 "昭衍新药 半年度报告 营业收入"
        top_k       召回条数，默认 6（cfg.default_top_k）
        stock_code  可选。6 位股票代码（如 "603127"），传入则只检索该公司的文档；
                    模型自主决定是否使用——这是"决策权移交"的体现

    检索原理（父子分块三表 JOIN）：
        ① 子块 child_chunks.embedding 与查询向量算余弦距离（<=>），按距离升序取 top_k
        ② JOIN parent_chunks 取命中子块所属的父块【完整内容】
           —— 子块 ~512 字符"小而精"保证检索命中，父块 ~1024 字符"大而全"保证上下文
        ③ JOIN documents 取来源元数据（标题/公司/发布日期），供最终回答引用出处

    返回（字符串，直接回填 messages）：
        检索为空时：
            "知识库中没有检索到相关内容。请尝试更换检索关键词。"
        有结果时（每条一块）：
            【1】603127_20230831_8JIK（昭衍新药，2023-08-31，相似度 0.813）
            <父块完整内容>
            【2】...
    """
    top_k = top_k or cfg.default_top_k
    # --- ① 查询向量化 ---
    vector = _embed_query(query)

    # --- ② 拼接 pgvector 的向量字面量格式：'[0.1,0.2,...]' ---
    #     pgvector 接受字符串形式的向量，SQL 里用 %s::vector 显式转型
    vector_str = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"

    # --- ③ 可选的公司过滤（模型决定是否传 stock_code）---
    #     zfill(6)：兼容模型输出 "2821" 这种缺前导零的代码 → 补成 "002821"
    filters = ["TRUE"]
    params: list[Any] = [vector_str, vector_str]     # 两个 %s::vector 占位（SELECT 和 ORDER BY 各一个）
    if stock_code:
        filters.append("d.stock_code = %s")
        params.append(str(stock_code).strip().zfill(6))

    where = " AND ".join(filters)

    # --- ④ 核心检索 SQL ---
    #     <=> 是 pgvector 的余弦距离操作符（值越小越相似；1 - 距离 = 相似度分数）
    #     HNSW 索引（init_kb.sql 中建的）让这个 ORDER BY 不用全表扫描
    sql = f"""
        SELECT
            d.title,                     -- 文档标题
            d.stock_name,                -- 公司简称
            d.source_type,               -- financial_report / stock_research / industry_research
            d.publish_date::text,        -- 发布日期（::text 保证返回的就是字符串）
            p.content,                   -- 父块完整内容（喂给 LLM 的正文）
            1 - (c.embedding <=> %s::vector) AS score   -- 余弦相似度分数
        FROM {cfg.schema}.child_chunks c
        JOIN {cfg.schema}.parent_chunks p ON p.parent_id = c.parent_id  -- 子块 → 所属父块
        JOIN {cfg.schema}.documents   d ON d.doc_id = c.doc_id          -- 子块 → 所属文档元数据
        WHERE {where}
        ORDER BY c.embedding <=> %s::vector   -- 按与查询向量的距离升序（最相似在前）
        LIMIT %s
    """
    params.append(top_k)

    # --- ⑤ 执行查询（每次短连接，用完即关；问答频率下开销可忽略）---
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    if not rows:
        return "知识库中没有检索到相关内容。请尝试更换检索关键词。"

    # --- ⑥ 格式化输出（含来源信息，方便模型在最终回答里引用出处）---
    #     source_type → 中文标签；公司研报优先显示公司名，行业研报显示类型
    type_label = {
        "financial_report": "财务报告",
        "stock_research": "个股研报",
        "industry_research": "行业研报",
    }
    blocks = []
    for i, (title, stock_name, source_type, publish_date, content, score) in enumerate(rows, start=1):
        source_label = stock_name or type_label.get(source_type, source_type)
        header = f"【{i}】{title}（{source_label}，{publish_date or '日期未知'}，相似度 {float(score):.3f}）"
        blocks.append(f"{header}\n{content}")
    return "\n\n".join(blocks)


# ============================================================
# 工具 2：文档清单（辅助）
# ============================================================

def list_documents() -> str:
    """
    列出知识库全部文档（每行一条：[类型] 归属 | 标题 | 日期）。

    用途：
        - Agent 启动时调用一次，把清单塞进 system prompt（见 agent.py._build_kb_brief），
          让模型知道"家底"（有哪些公司、哪类报告），构造检索词更精准；
        - 运行中模型也可主动调用（action=list_documents）刷新认知。

    返回示例：
        [financial_report] 昭衍新药 | 603127_20230831_K4U5 | 2023-08-31
        [stock_research] 药明康德 | 2024年报点评：全年收入下滑... | 2025-05-09
    """
    sql = f"""
        SELECT source_type, stock_name, org_sname, title, publish_date::text
        FROM {cfg.schema}.documents
        ORDER BY source_type, stock_name NULLS LAST, publish_date
    """
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
    if not rows:
        return "知识库为空。"
    lines = []
    for source_type, stock_name, org_sname, title, publish_date in rows:
        owner = stock_name or org_sname or "-"       # 财报/个股研报显示公司，行业研报显示机构
        lines.append(f"[{source_type}] {owner} | {title} | {publish_date or '日期未知'}")
    return "\n".join(lines)


# ============================================================
# 工具注册表
# ============================================================
# agent.py 的循环按 action 名字从这里取函数执行：
#     TOOLS["search_knowledge"](query="...", top_k=6)
# agent 只"调用"工具；工具本身不含任何流程控制——职责单一，便于以后加新工具
# （加新工具 = 写一个函数 + 在这里注册 + system prompt 里说明用法，循环代码零改动）
TOOLS: dict[str, Any] = {
    "search_knowledge": search_knowledge,
    "list_documents": list_documents,
}
