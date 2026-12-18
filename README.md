# labs-llm — 模型接入层（provider / 路由 / 长缓存 / 预算 / 能力探测）

> 用标准库 `urllib` 接多源 **OpenAI 兼容**模型服务：provider 注册、按任务路由、内容寻址的长期响应缓存、
> 逐次 token 记账与预算闸门、熔断与失败显式化、带版本号的 prompt 模板。不绑定任何厂商 SDK。

- **版本**：`1.54.0`（与主仓 zjnote 同号）｜**包名**：`labs_llm`（6 个模块）
- **依赖**：`labs-core==1.54.0`（仅标准库，无额外运行时依赖）｜**Python**：≥3.11｜**许可**：MIT

## 1. 定位：在 zjnote 里的位置

| 关系 | 说明 |
|---|---|
| 主仓来源 | `zjnote/llm/`（client/providers/cache/budget/capability/prompts） |
| 分层位置 | L1 适配层；配置与库根来自 `labs-core`，路由与预算默认值定义在 `labs-core.config` |
| 谁依赖它 | `labs-reading`、`labs-rag`、`labs-survey`、`labs-ingest`、`labs-recommend` 与主仓应用层 |
| 独立安装能做什么 | 对已配置的 OpenAI 兼容来源发起 chat/JSON/视觉请求；按任务路由；复用缓存；记录 token 用量并执行预算；做能力预检与健康检查；渲染 prompt |
| 独立安装不做什么 | 不保存密钥（只解析配置里的引用）；不做 embedding/重排服务；不提供 HTTP 服务或任务队列 |

## 2. 开源参考与依据

### 2.1 OpenAI 兼容协议（代码中实际使用的字段）

本仓不引入 OpenAI SDK，按 **OpenAI 兼容 Chat Completions** 的常用字段直接发 HTTP（`client.py:_request`、
`_post_json`）：`POST <base_url>/chat/completions`、`GET <base_url>/models`、`Authorization: Bearer <key>`、
请求字段 `model/messages/max_tokens/temperature`，可选 `response_format={"type":"json_object"}` 与
`reasoning_effort`；响应读取 `choices[0].message.content`、`finish_reason`、`usage.prompt_tokens`/
`completion_tokens`/`completion_tokens_details.reasoning_tokens`。契约测试用本机回环的假 OpenAI 端点
断言这些字段与路径（`tests/test_contract.py`），**不依赖真实网络**。

兼容性降级（均据代码注释中的端点行为）：
- 端点拒绝 `response_format`（400 且报错含该词）→ 去掉 JSON 模式重试一次（`chat`）；
- 端点拒绝 `reasoning_effort`（400）→ 去掉该字段重试一次（`_request`）；
- 思考型模型把正文放在 `reasoning_content`/`reasoning`/`thinking` 时，`_extract_text()` 依次回退；
- `finish_reason=length`/空内容有独立的恢复阶梯，不再静默交给上层兜底。

### 2.2 路由、缓存、预算与熔断（自研设计，无外部框架）

- **provider 与路由**：provider = `base_url` + `api_key_ref` + 模型能力表 + `enabled`；密钥由 `labs-core`
  的 `resolve_secret()` 按 `env:/file:/keyring:/secret:` 解析；`models` 兼容 dict 与 list 两种配置形态
  （`providers.model_caps/declared_models`，list 形态能力表未知时按"未知"处理）。任务路由由
  `Settings.route(task)` 提供，未定义任务回落到 `ask`；`labs-llm` 只消费路由，不拥有路由表。
- **长期缓存**：键 = `sha256(task | profile | model | prompt_version | 归一化参数 | messages)`；
  参数含 `temperature/max_tokens/thinking/response_format`，图片内容以字节哈希纳入。小响应内联进
  `llm_cache`（≤256 KiB），大的落 `data/cache/blobs/<xx>/<key>.json`；命中更新 `hits/last_hit_at`，
  坏条目删除并当未命中；写缓存保留既有 `hits/pinned`（`cache.py`）。为什么：换 provider/模型/提示词
  天然各自留档，重复运行不重复花钱；`prompts.version_of()` 让"改一个字即失效缓存"。
- **预算按 token**：日/月上限与 `on_exceed` 来自 `labs-core.config`（默认 50,000,000 / 1,000,000,000 token，
  `degrade`；0 = 不限制）；计量来自供应商响应 `usage`，不按本地价目表折算美元（`budget.py` 头部说明）。
  旧 `daily_usd/monthly_usd` 配置按 `×1e6` 折算上限，避免升级后突然失去保护。
- **熔断器**：键 = `(库根, profile, model, task, thinking)`，冷却 600 s；超时/408/504 以及 `status=0`
  的非网络抖动失败触发，配置类 4xx、DNS/连接类瞬时错误不触发（HTTP 200 空体会重试两次但不熔断）；
  命中熔断也会在 `llm_calls` 留一行
  `error=breaker:...`（`tokens=0`），便于解释"为什么没调用"。
- **并发与超时**：真实 HTTP 调用占进程级信号量（默认最多 4 个在飞，`_LLM_GLOBAL_MAX`）；整次调用有总
  预算 `deadline`（默认 `timeout+60` s），避免黑洞端点把 3 次尝试叠成数分钟；`_attempt()` 是唯一记账入口，
  每次真实请求恰好一条 `llm_calls`。
- **能力预检（`capability.py`）**：快查（路由→provider→模型→Key，不联网）与可选探活（最小 chat，TTL 60 s，
  失败只缓存 10 s）；返回结构化 `code/task/profile/model/error/hint`，绝不返回 Key；探活不写熔断；
  `ZJNOTE_CAP_PROBE=0` 可关闭探活。任务→中文标签与"导入选项需要哪些任务"映射见 `TASK_LABELS`/
  `requirements_for_import()`。

### 2.3 prompt 版本与模板

`prompts.py` 是提示词唯一真源，共 23 个模板（翻译、图内文字、问答、重排、核验、综述、笔记、推荐、
评审等）。`PROMPT_VERSION = "2026-12-08.1"`；`version_of(name)` = 全局版本 + 模板内容 sha256 前 8 位，
作为缓存键成分；`get(name)` 对未知模板抛 `KeyError`，不静默返回空模板。契约测试对 `QUERY_REWRITE`、
`ASK_USER`、`TLDR` 的渲染结果做逐字黄金断言。

## 3. 机制与正确性保障

**关键不变量**

1. **每个真实上游请求恰好一条 `llm_calls`**：一次 `chat()` 在截断/空内容恢复时可能发多次请求，
   `_attempt()` 是唯一记账入口，`Result.usage` 汇总全部尝试的 usage；缓存命中 `cached=True`、
   不打上游、不重复计 token，但会在 `llm_calls` 记一行 `cached=1` 的调用。
2. **预算闸门在发请求之前**：`_attempt()` 先 `budget.require()`，超限抛 `BudgetExceeded`；缓存查找在闸门
   之前，因此"缓存命中即使超预算也放行"是明确语义（测试锁定）。
3. **失败显式**：空内容抛 `LLMError`（含 `finish_reason`/`max_tokens`/`reasoning_tokens`/`timeout`）；
   持续截断抛 `LLMError` 且不写缓存；`chat_json` 最终失败带 `finish_reason/max_tokens/tokens_out/
   parse_error` 四字段；HTTP 错误保留 `status` 与上游 body。
4. **预算/思考档安全**：`budget_floor()` 按任务下限、输入规模与模型 cap 只抬不降；思考档开启时
   `effective_max_tokens()` 至少 8000；`truncation_retry_plan()` 以 ×2、夹 cap、强制 `thinking=off` 重试；
   用户显式配置的 `max_tokens` 是硬上限（`routes_explicit`），自动策略不得突破。
5. **熔断作用域=库根**：临时库/副本库互不污染；`ZJNOTE_NO_BREAKER=1` 可关闭（批量重生成场景）；
   `breaker_clear()` 按非空字段匹配清理，便于"测试连接后重试"。
6. **连接与线程**：`LLM` 每线程一条 SQLite 连接（`threading.local`），避免共享连接跨线程 `commit` 崩溃；
   `LazyLLM` 延迟构造，无密钥时"不需要模型"的路径仍可运行。

**测试证据**：本仓 `tests/test_contract.py` 有 15 个测试函数（参数化共 17 个用例），起 127.0.0.1 假端点验证：
真 HTTP 通路与 usage 解析、请求路径/Bearer/payload、二次请求命中缓存且上游计数不增、改参数换键、
`use_cache=False` 双向绕过、预算累计与闸门（缓存放行）、500 重试 3 次后抛错并落库、超时熔断与恢复、
`providers.check` 写 `provider_state` 且只返回掩码、`models` dict/list 两形态、prompt 黄金值、
`parse_json` 容错、`effective_max_tokens` 与 `empty_retry_plan`。Python 3.14 环境实测 `pytest tests -q`
为 17 passed。主仓对应测试：`test_v150_llm_budget.py`、`test_v149x_token_budget.py`、
`test_v152_capability.py`、`test_v152_provider.py`、`test_round45_e4.py`、`test_round47_fixes.py`。

## 4. 快速开始

```bash
pip install -e ../labs-core   # 或 pip install labs-core
pip install -e .
python -m labs_llm --selftest   # 只做模块冒烟：不联网、不写库
python -m pytest tests -q
```

```python
import os
os.environ["ZJNOTE_HOME"] = "/path/to/your/library"
os.environ["DEEPSEEK_API_KEY"] = "sk-..."   # 默认 provider 的 api_key_ref 是 env:DEEPSEEK_API_KEY

from labs_core.config import load_settings
from labs_llm.client import LLM

s = load_settings()
with LLM(s) as llm:
    res = llm.chat("ask", [{"role": "user", "content": "用一句话解释 paged attention"}])
    print(res.text, res.tokens_in, res.tokens_out, res.cached)

    data, res2 = llm.chat_json("ask", [{"role": "user", "content": "输出 JSON：{\"ok\": true}"}])
    print(data, res2.finish_reason)
```

默认 provider 是 `deepseek-official`（`https://api.deepseek.com`，模型 `deepseek-flash`/`deepseek-v4-pro`），
默认路由与上限定义在 `labs-core.config`。改用其他 OpenAI 兼容服务时，在 `<库根>/zjnote.json` 配置
`providers.<name>.base_url`、`api_key_ref` 与 `routes.<task>`，或直接构造 settings 传入。
`LLM.chat` 默认走缓存且需要网络；`use_cache=False` 可强制实时调用。

## 5. 依赖与兼容

- **硬依赖**：`labs-core==1.54.0`；Python ≥3.11 标准库（`urllib`、`sqlite3`、`threading` 等）。
- **无额外依赖**：不依赖 `requests`、OpenAI SDK、tiktoken 或外部缓存/限流组件。
- **与主仓同号**：版本 `1.54.0`；默认路由/预算/思考档定义在 `labs-core.config`；修改提示词必须提升
  `PROMPT_VERSION` 或依赖 `version_of()` 的模板哈希，以自动失效缓存。`src/` 为派生快照，
  详见 `.generated.json`。
- **数据**：缓存/调用日志/`provider_state` 写入库根 `data/index.sqlite` 与 `data/cache/`；库路径由
  `ZJNOTE_HOME`/`ZJNOTE_DATA_DIR` 决定。

## 6. 边界与非目标

- **不负责**：密钥保存与 UI、prompt 业务语义（调用方决定发什么）、embedding/向量检索、重排模型、
  流式输出、tool/function calling、图像生成、语音、多租户配额与计费、分布式限流。
- **不提供**：精确 tokenizer（`approx_tokens()` 用字符数/3.5 近似，只用于抬预算地板）；
  跨进程熔断/共享缓存；金额计费（`cost_usd` 列保留但恒为 0）。
- **已知限制**：`models` 若配成 list，则模型能力表为空（`model_caps` 返回 `{}`），只能依赖 400 降级；
  熔断与并发信号量是**进程级**（非分布式），`ZJNOTE_NO_BREAKER=1` 会关闭熔断；缓存以明文存响应与 usage，
  含敏感文本，可用 `cache.purge()/rm()` 清理；`providers.check(probe_chat=True)` 会真实发起一次 chat；
  `capability.check(probe=True)` 同样会联网；本地预算按 API 返回的 `usage` 记账，不校验供应商账单。

## 7. 许可与引用

- **本仓许可**：MIT（`LICENSE`，Copyright (c) 2026 zjnote contributors；依赖见 `NOTICE`）。
- **组合分发**：本仓不含 PyMuPDF；若与 zjnote 阅读器（`labs-reading`）或离线包组合分发，组合物按
  **AGPL-3.0-or-later** 履行义务，详见主仓 `LICENSE`、`LICENSE-AGPL-3.0-or-later.txt`、`NOTICE`、
  `SOURCE-OFFER.md`；本文件不构成法律意见。
- **仓库**：主仓 <https://github.com/CWave-007/zjnote>；本仓
  <https://github.com/CWave-007/zjnote-labs-llm>。引用见主仓 `CITATION.cff`。
