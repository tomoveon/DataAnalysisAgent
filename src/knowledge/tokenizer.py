"""混合检索共享分词器：标识符拆分、中英混合与中文二元组切分。

统一供 BM25 索引、Exact Match 通道和重排器使用，保证查询与文档两侧
词面一致。设计要点：
- 英文标识符保留完整形态（如 ``order_amount``），同时拆分 snake_case /
  camelCase 子词（order、amount），缩写（GMV）原样小写保留。
- 中文按连续片段生成二元组（bigram），单字片段保留单字；不引入分词
  依赖，保证离线确定性。
- 数字独立成词，避免 ``2024`` 与 ``t2024`` 混淆。
"""

from __future__ import annotations

import re

# 拉丁/数字/下划线连续片段（含 snake_case 与 camelCase 标识符）。
_IDENTIFIER_RUN = re.compile(r"[A-Za-z0-9_]+")
# CJK 连续片段。
_CJK_RUN = re.compile(r"[一-鿿]+")
# camelCase 边界：小写/数字 与 大写 之间，以及大写序列接大写+小写（如 GMVOrder）。
_CAMEL_SPLIT = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


# 方法作用：把单个拉丁/数字片段拆成子词（snake_case、camelCase、数字边界）。
# Args: run - 未经 lower 的标识符片段，如 order_amount / customerName / GMV。
# Returns: 小写子词列表；无法拆分时返回原词小写单元素列表。
def split_identifier(run: str) -> list[str]:
    parts: list[str] = []
    for underscore_part in run.split("_"):
        if not underscore_part:
            continue
        for camel_part in _CAMEL_SPLIT.split(underscore_part):
            if camel_part:
                parts.append(camel_part.lower())
    if not parts:
        parts = [run.lower()]
    return parts


# 方法作用：对 CJK 连续片段生成二元组，单字片段保留单字。
# Args: run - CJK 文本片段。
# Returns: 二元组/单字 token 列表，保持原文顺序。
def cjk_tokens(run: str) -> list[str]:
    if len(run) == 1:
        return [run]
    return [run[index : index + 2] for index in range(len(run) - 1)]


# 方法作用：统一分词入口——英文标识符拆分 + 中文二元组，供索引与查询共用。
# Args: text - 任意混合语言文本。
# Returns: 小写 token 列表（含重复，由调用方决定是否统计词频）。
def tokenize(text: str) -> list[str]:
    result: list[str] = []
    if not text:
        return result
    lowered = str(text).lower()
    # 拉丁片段：先保留完整形态（供精确匹配与完整标识符命中），再拆子词。
    for match in _IDENTIFIER_RUN.finditer(lowered):
        run = match.group(0)
        result.append(run)
        if "_" in run or _CAMEL_SPLIT.search(match.group(0)):
            result.extend(split_identifier(match.group(0)))
        elif run.isdigit():
            continue
    for match in _CJK_RUN.finditer(lowered):
        result.extend(cjk_tokens(match.group(0)))
    return result


# 方法作用：去重 token 集合，供词面重叠类计算使用。
# Args: text - 任意混合语言文本。
# Returns: 有序去重 token 列表。
def tokenize_set(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokenize(text):
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered
