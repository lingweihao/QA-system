# -*- coding: utf-8 -*-
"""
td_agent 全局配置
=================
【职责】统一管理三类外部依赖的连接参数：
  1. pgvector 数据库   —— 存放向量化后的知识库（财报/研报分块）
  2. BGE-M3 embed 服务 —— 把文本变成 1024 维向量（检索的前提）
  3. Ollama LLM 服务   —— 大模型推理（qwen2.5:3b-instruct）

【被谁使用】
  - ingest/ingest.py（入库链路）     → 读 db_* / embed_url / schema / data_dir
  - tools.py（检索工具）             → 读 dsn / embed_url / schema / default_top_k
  - agent.py（Agent 循环）           → 读 ollama_base_url / llm_model / max_turns

【优先级】环境变量 TD_XXX > 代码默认值。想临时换模型/换库，不想改代码时用环境变量：
  PowerShell 临时设置示例：
    $env:TD_LLM_MODEL = "qwen2.5:7b-instruct"   # 换更大的模型
    $env:TD_DB_PASSWORD = "xxxxx"             # 换数据库密码
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 项目根目录 = e:/注释版本/td_agent（config.py 所在目录）
BASE_DIR = Path(__file__).resolve().parents[0]
# 用户提供的 md 化数据目录（入库脚本的输入，问答链路不读它）
DATA_DIR = BASE_DIR / "正式数据"


@dataclass(slots=True)
class Config:
    # ========== 1. pgvector 数据库 ==========
    # 对应容器（首次已创建，之后开机只需 docker start td-pgvector）：
    #   docker run -d --name td-pgvector \
    #     -e POSTGRES_PASSWORD=xxxxx -e POSTGRES_DB=financial_reports \
    #     -p 5432:5432 -v td_pgdata:/var/lib/postgresql/data pgvector/pgvector:pg16
    db_host: str = os.getenv("TD_DB_HOST", "localhost")            # 数据库主机
    db_port: int = int(os.getenv("TD_DB_PORT", "5432"))            # 端口（容器映射到本机 5432）
    db_name: str = os.getenv("TD_DB_NAME", "financial_reports")    # 库名
    db_user: str = os.getenv("TD_DB_USER", "postgres")             # 用户
    db_password: str = os.getenv("TD_DB_PASSWORD", "xxxxx")     # 密码（容器启动时设的）

    # 本项目的向量库 schema。
    # 对应原项目的 vector_0421；这里新建干净的 kb，三张表：
    #   documents（元数据）/ parent_chunks（父块）/ child_chunks（子块+向量）
    schema: str = "kb"

    # ========== 2. BGE-M3 embedding 服务 ==========
    # 复用原项目 泰迪杯/scripts/embed_service.py，由 Q_ASystem 环境启动（该环境依赖完整）：
    #   cd e:/注释版本/泰迪杯/scripts
    #   D:/anaconda/envs/Q_ASystem/python.exe -m uvicorn embed_service:app --port 8001
    # 注意：入库和检索必须用同一个 embedding 模型，否则向量空间不一致、检索全错
    embed_url: str = os.getenv("TD_EMBED_URL", "http://127.0.0.1:8001/embed")
    embed_dimension: int = 1024          # bge-m3 固定输出 1024 维（建表 VECTOR(1024) 与此对应）

    # ========== 3. LLM（Ollama，OpenAI 兼容接口）==========
    # 用户本地 4GB 显存（RTX 3050 Ti）跑 qwen2.5:3b-instruct（学习阶段已验证）
    # 换模型：改这里的默认值，或运行前设置环境变量 TD_LLM_MODEL
    ollama_base_url: str = os.getenv("TD_OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = os.getenv("TD_LLM_MODEL", "qwen2.5:3b-instruct")
    llm_temperature: float = 0.0         # 事实型问答温度必须 0：同一问题稳定复现，
                                         # 且防止小模型"发挥想象力"跳过检索直接编答案

    # ========== 4. Agent 行为 ==========
    max_turns: int = 8                   # 单个问题的最大工具调用轮数（防失控保险丝；
                                         # 正常由模型自己判断信息够了输出 answer 结束）
    default_top_k: int = 6               # 向量检索默认召回条数（模型可用 top_k 参数覆盖）

    # ========== 5. 数据目录 ==========
    data_dir: Path = DATA_DIR            # 正式数据/（仅入库链路使用）

    @property
    def dsn(self) -> str:
        """psycopg 连接串（libpq 格式）。tools.py 每次查询时 psycopg.connect(cfg.dsn) 用到。"""
        return (
            f"host={self.db_host} port={self.db_port} dbname={self.db_name} "
            f"user={self.db_user} password={self.db_password}"
        )


# 全局单例：其他模块直接 `from config import cfg` 使用，保证全项目读到同一份配置
cfg = Config()
