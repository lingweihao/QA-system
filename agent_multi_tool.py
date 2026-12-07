# -*- coding: utf-8 -*-
"""
多工具 Agent：新增"计算/汇总类"工具，让 Agent 真正具备多工具编排能力
========================================================================
【动机】原 test.py 的 Agent 只有两类工具：检索（search_knowledge）+ 清单（list_documents），
        本质上还是"检索-回答"的单能力 Agent。要体现"多工具"，需要引入
        **不同性质** 的工具，让模型在多个动作之间自主选择。

【本文件新增】compare_financials —— 对比两家公司的某个财务指标（如营业收入）。
        它和 search_knowledge 的本质区别：
          - search_knowledge：单一动作（查一次库，返回原始片段）
          - compare_financials：多步编排（解析公司 → 两次定向检索 → 提取数字 → 计算差额/增幅）
        即"工具可以比检索更高层，内部组合底层检索能力"，这是工具抽象的关键一步。

【结构】
    1. compare_financials  —— 新工具（计算/汇总类）
    2. search_knowledge    —— 用 hybrid_search（多路召回+重排）增强版替换旧的单路向量
    3. Agent 循环           —— 复刻 test.py 的 JSON action 协议，注册 4 个动作
    4. SYSTEM_PROMPT        —— 加入 compare_financials 的用法说明

【运行方式】
    D:/anaconda/envs/agent_env/python.exe e:/qqq/agent_multi_tool.py
    依赖：pgvector + embedding(8001) + Ollama 已启动；rerank(8002) 可选。
"""
from __future__ import annotations

import json
import re

import psycopg
from langchain_ollama import ChatOllama

from config import cfg
from hybrid_search import hybrid_search
from tools import list_documents

'''
hybrid_search返回【1】百诚医药：2023年年度报告（百诚医药，2024-04-25，相关度 0.813）
<父块正文内容...>
【2】...
'''


# ============================================================
# 工具 1：对比两家公司指标（计算/汇总类，本文件核心新增）
# ============================================================

_AMOUNT_RE = re.compile(r"([0-9][0-9,\.]*)\s*(亿元|亿|万元|万|元)")
# 单位 → 亿元 的换算系数（统一折算到"亿元"方便比较）
_UNIT_TO_YI = {"亿元": 1.0, "亿": 1.0, "万元": 1e-4, "万": 1e-4, "元": 1e-8}
# 指标别名：问题可能用"营收""收入"等，都归一化到检索/提取用的主词
_METRIC_ALIASES = {"营收": "营业收入", "收入": "营业收入", "净利": "净利润", "利润": "净利润"}


def _resolve_code(name: str) -> str | None:
    """把公司名（或 6 位代码）解析成 stock_code。"""
    name = str(name).strip()
    if re.fullmatch(r"\d{6}", name):
        return name
    sql = f"SELECT stock_code FROM {cfg.schema}.documents WHERE stock_name ILIKE %s LIMIT 1"
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (f"%{name}%",))
            row = cur.fetchone()
    return row[0] if row else None


def _resolve_name(code: str) -> str:
    """由 stock_code 反查公司简称（用于结果展示）。"""
    sql = f"SELECT stock_name FROM {cfg.schema}.documents WHERE stock_code = %s LIMIT 1"
    with psycopg.connect(cfg.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (code,))
            row = cur.fetchone()
    return (row[0] if row else code) or code


def _normalize_metric(metric: str) -> str:
    """指标别名归一化，返回检索/提取用的主词。"""
    metric = str(metric).strip()
    return _METRIC_ALIASES.get(metric, metric)


def _to_yi(num_str: str, unit: str) -> float | None:
    """把"数字+单位"折算成亿元数值。"""
    try:
        return round(float(num_str.replace(",", "")) * _UNIT_TO_YI[unit], 4)
    except ValueError:
        return None


def _extract_amount_yi(text: str, metric: str) -> float | None:
    """从检索文本里提取"指标对应的金额"，统一折算成亿元。

    策略：优先在"指标关键词之后"的短窗口内匹配"数字+单位"，
          例如"营业收入金额为 101,744.81 万元"；
          避免误取指标之前的数字（如"新增订单金额 136,007.00 万元"）。
          全部没命中再回退到全文第一个带单位的金额。

    局限：表格型数据（数字与单位分离，如"单位:元"在表头、数字在单元格）
          无法用纯正则可靠提取；这是启发式抽取的边界，生产环境应改用
          结构化报表解析 / NL2SQL / LLM 抽取。此处仅演示"汇总计算工具"的骨架。
    """
    for m in re.finditer(metric, text): # 查找字符串中所有不重叠匹配
        am = _AMOUNT_RE.search(text[m.end(): m.end() + 120])  #指标词后面紧跟的金额
        if am:
            return _to_yi(am.group(1), am.group(2))    # group(1)：([0-9][0-9,\.]*)   group(2):(亿元|亿|万元|万|元)
    am = _AMOUNT_RE.search(text)  # 循环全失败后的兜底：全文第一个金额
    return _to_yi(am.group(1), am.group(2)) if am else None


def compare_financials(company_a: str, company_b: str,
                       metric: str = "营业收入", period: str | None = None) -> str: # metric = "营业收入"
    """对比两家公司的某个财务指标（工具内编排：解析 → 检索 → 提取 → 计算）。

    参数（由 LLM 通过 JSON action 传入）：
        company_a / company_b : 公司简称（如"百诚医药"）或 6 位股票代码
        metric                : 指标名，如"营业收入""净利润"
        period                : 可选报告期，如"2023年度""2023年半年报"

    返回：结构化对比文本（含两家的数值、差额、增幅、数据来源片段）。
    """
    code_a = _resolve_code(company_a)
    code_b = _resolve_code(company_b)
    if not code_a or not code_b:
        return "未能识别其中一家公司的股票代码，请用公司简称（如“百诚医药”）或 6 位代码重试。"

    metric = _normalize_metric(metric)
    query_suffix = f"{period} {metric}" if period else metric

    # 两次定向检索：各自限定股票代码，避免两家公司的数字混在一起
    text_a = hybrid_search(f"{company_a} {query_suffix}", top_k=3, stock_code=code_a)
    text_b = hybrid_search(f"{company_b} {query_suffix}", top_k=3, stock_code=code_b)

    amt_a = _extract_amount_yi(text_a, metric)
    amt_b = _extract_amount_yi(text_b, metric)
    name_a, name_b = _resolve_name(code_a), _resolve_name(code_b)

    lines = [f"【指标对比】{metric}" + (f"（{period}）" if period else ""), ""]
    lines.append(f"{name_a}({code_a})：{f'{amt_a} 亿元' if amt_a is not None else '未提取到数值'}")
    lines.append(f"{name_b}({code_b})：{f'{amt_b} 亿元' if amt_b is not None else '未提取到数值'}")

    if amt_a is not None and amt_b is not None and amt_b != 0:
        diff = amt_a - amt_b
        rate = diff / abs(amt_b) * 100
        lines.append(f"差额：{name_a} 较 {name_b} {'高' if diff >= 0 else '低'} "
                     f"{abs(diff):.2f} 亿元（{rate:+.1f}%）")

    lines.append("")
    lines.append("【数据来源（检索片段）】")
    lines.append(f"—— {name_a} ——\n{text_a[:700]}")
    lines.append(f"—— {name_b} ——\n{text_b[:700]}")
    return "\n".join(lines)


# ============================================================
# 工具 2：增强版检索（用 hybrid_search 无缝替换旧的单路向量）
# ============================================================

def search_knowledge(query: str, top_k: int = 6, stock_code: str | None = None) -> str:
    """检索知识库（多路召回 + 重排增强版）。

    参数名与旧 tools.search_knowledge 完全一致，Agent 无需改动即可享受
    "关键词 + 向量"混合召回与 rerank 重排带来的命中率提升。
    """

    '''
    hybrid_search返回【1】百诚医药：2023年年度报告（百诚医药，2024-04-25，相关度 0.813）
    <父块正文内容...>
    【2】...
    '''
    return hybrid_search(query, top_k=top_k, stock_code=stock_code)  # query想查什么 top_k想要几条结果 stock_code限定只查某家公司(无则全库)


# ============================================================
# 工具注册表
# ============================================================

TOOLS = {
    "search_knowledge": search_knowledge,
    "list_documents": list_documents,
    "compare_financials": compare_financials,
}


# ============================================================
# Agent 循环（复刻 test.py 的 JSON action 协议，多挂一个新工具）
# ============================================================

MAX_TURNS = 6
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

SYSTEM_PROMPT = """你是医药行业投研助手，后台有一个知识库（上市公司财务报告 + 券商研报），你通过调用工具检索知识库来回答问题。

## 可用工具（每次只输出一个 JSON，选择一个动作）

1. 检索知识库：
{"action": "search_knowledge", "query": "检索关键词", "top_k": 6}
可选字段 "stock_code": "603127"（6位股票代码，用于只检索某家公司的文档）

2. 对比两家公司指标（当问题需要比较两家公司的某个财务指标时，优先用它）：
{"action": "compare_financials", "company_a": "百诚医药", "company_b": "昭衍新药", "metric": "营业收入", "period": "2023年度"}

3. 查看知识库文档清单：
{"action": "list_documents"}

4. 回答问题（已掌握足够信息时）：
{"action": "answer", "answer": "完整回答，注明信息来源（文档名/公司/日期）"}

## 工作规则
1. 回答事实性问题前，必须先调用工具检索，严禁凭记忆编造数字和结论。
2. 问"对比/比较/哪家更高"这类问题，优先用 compare_financials 直接拿对比结果。
3. 一次检索不理想时，应更换关键词或换个角度再次检索。
4. 不要用完全相同的关键词重复检索。
5. 信息足够时立即 answer，不要无意义地多查。
6. 多次检索仍找不到相关信息，就如实回答"知识库中未找到相关信息"。
7. 回答中涉及的数据要来自工具返回结果，并注明出处。
8. 注意核对报告期：问"上半年"只引用半年度报告，问"全年"只引用年度报告。
9. 你的输出必须只是一个 JSON 对象，不要输出任何其他文字、不要用 markdown 代码块包裹。"""

llm = ChatOllama(model=cfg.llm_model, base_url=cfg.ollama_base_url, temperature=cfg.llm_temperature)


def doc():
    """文档清单（截断到 45 行，避免撑爆上下文）。"""
    listing = TOOLS["list_documents"]()
    lines = listing.splitlines()
    if len(lines) > 45:
        lines[45:] = ["..."]
    return "\n".join(lines)


def parse_action(raw: str) -> dict | None:
    """从 LLM 输出里抠出 JSON 对象（容忍多余文字 / markdown 代码块）。"""
    text = raw.strip()
    m = FENCE_RE.search(raw)
    if m:
        text = m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or start > end:
        return None
    try:
        payload = json.loads(text[start:end + 1])
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None


def run(question: str) -> str:
    system = SYSTEM_PROMPT + "\n\n## 知识库文档清单\n" + doc()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    for turn in range(1, MAX_TURNS + 1):
        raw = llm.invoke(messages).content
        payload = parse_action(raw)

        if payload is None:
            print(f"[turn {turn}] 输出不是合法 JSON，要求重试")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "你的输出格式错误，必须只输出一个 JSON 对象。请重新按规则输出。"})
            continue

        action = payload.get("action")

        if action == "answer":
            return str(payload.get("answer", "")).strip()

        tool_fn = TOOLS.get(action)
        if tool_fn is None:
            print(f"[turn {turn}] 未知动作：{action}")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"没有 '{action}' 这个动作。可用动作：search_knowledge / compare_financials / list_documents / answer。"})
            continue

        kwargs = {k: v for k, v in payload.items() if k != "action"}
        print(f"[turn {turn}] 调用 {action}({kwargs})")
        try:
            result = tool_fn(**kwargs) if kwargs else tool_fn()
        except TypeError:
            result = tool_fn(payload.get("query", "") if action == "search_knowledge" else "")
        except Exception as exc:
            result = f"工具执行出错：{exc}"

        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"工具返回结果：\n{result}\n\n请根据以上信息继续：信息足够则输出 answer，否则继续调用工具。"})
    return "（已达到最大检索轮数，仍未能组织出可靠回答。请尝试换一种问法。）"


if __name__ == "__main__":
    question = "对比百诚医药和昭衍新药 2023 年的营业收入"
    print("问题：", question)
    print("=" * 60)
    print(run(question))
