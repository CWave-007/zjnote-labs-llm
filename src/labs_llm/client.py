"""LLM 客户端：路由 → 预算 → 缓存 → 调用（重试/退避）→ 计量。

对外只暴露 `LLM.chat()` / `LLM.chat_json()` / `LLM.vision()` / `LLM.vision_json()`，
所有任务共用同一条链路，避免"某个脚本忘了记 token/忘了走缓存"。
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from labs_core.config import Settings, redact
from labs_core import store
from labs_llm import budget, cache as cache_mod, prompts, providers

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
THINKING_MAP = {"off": "none", "none": "none", "low": "low", "medium": "medium",
                "high": "high", "max": "max"}

# v1.26.0（R25-①）：**熔断器**（进程级）。
# 事故：`survey_compile` 路由指向南湖 MaaS（`/models` 探活 ok，但 chat 请求被黑洞）
# → 单次调用 3 次尝试 × 180 s = **544.7 s**（实测 `llm_calls.latency_ms=544747`）才失败；
# 而"入库即触发增量提案"会对**每个受影响的切片**都调一次 → 一次导入卡十几分钟，
# 用户看到的是"导入一直不完成"。熔断器记住"这个 (来源, 模型, 任务) 刚超时过"，
# 冷却期内直接失败（毫秒级），并把原因写进错误信息。
_BREAKER: dict[tuple[str, str, str, str], tuple[float, str]] = {}
_BREAKER_TTL_S = 600.0
_BREAKER_LOCK = threading.Lock()


# P6-2（第四十八轮复审）：**进程级 LLM 并发上限**（默认 4，与项目"同时 ≤4"的硬上限一致）。
# 现场（p6-review 实测）：`ingest.import_.translate_all_pages` 页级并行（`page_workers` ≤4）
# × `reading.translate.translate_page_sentences` 块级并发（`translate.concurrency` ≤4）
# ⇒ 实测峰值 **16** 个真实请求同时在飞（6 页 × 4 worker × 4 块）。既有的
# `figures._llm_slot()` 只覆盖图内文字链路，管不住"导入 / 整篇翻译"这条链路。
# 闸门**只包真实 HTTP 调用**区间（`_request` 里的 `_post_json`）：缓存命中、budget 记账、
# 退避 sleep、prompt 拼装都在闸门外——否则闸门会把整条链路串起来，把并发提速抵消掉。
_LLM_GLOBAL_MAX = 4
_GLOBAL_SLOTS = threading.BoundedSemaphore(_LLM_GLOBAL_MAX)


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.llm.client", "_BREAKER", "熔断表"),
]


def _root_key() -> str:
    """熔断器的作用域 = **库根**（F-18）。进程级全局会让"临时库/副本库"互相污染：
    在 A 库里超时一次，B 库的同一 (profile, model, task) 也被冷却 10 分钟。"""
    try:
        from labs_core.config import _library_root
        return str(_library_root())
    except Exception:                                            # noqa: BLE001
        return ""


def breaker_check(profile: str, model: str, task: str, *, thinking: str = "") -> None:
    """冷却期内直接抛错（不发起请求）。

    v1.53.7（综述可靠性）：熔断键加入 **thinking 档**。旧键只有 (库, 来源, 模型, 任务)：
    `survey_compile` 先按路由 high 调、长思考超时后 `_chat_retry` 立刻回退 off，但同键
    仍在 600s 冷却期内 → off 也毫秒级被拒，整篇综述被判「模型没有任何可用输出」。
    高思考超时只该封高思考，不该封 off 回退。
    """
    key = (_root_key(), profile, model, task, str(thinking or ""))
    with _BREAKER_LOCK:
        hit = _BREAKER.get(key)
    if not hit:
        return
    ts, why = hit
    if time.time() - ts > _BREAKER_TTL_S:
        with _BREAKER_LOCK:
            _BREAKER.pop(key, None)
        return
    raise LLMError(f"来源 {profile}/{model} 在 {int(_BREAKER_TTL_S)} s 冷却期内"
                   f"（上次失败：{why}），本次直接跳过。可在设置页「测试连接」后重试。",
                   task=task)


def breaker_record(profile: str, model: str, task: str, why: str, *,
                   thinking: str = "") -> None:
    with _BREAKER_LOCK:
        _BREAKER[(_root_key(), profile, model, task, str(thinking or ""))] = \
            (time.time(), str(why)[:200])


def breaker_clear(profile: str = "", model: str = "", task: str = "",
                  *, thinking: str = "") -> int:
    """清除熔断；全空 = 清空所有，传部分字段 = **按字段前缀匹配**清掉相关条目。

    v1.26.0（审查修正）：旧实现用"完整键"比对，`breaker_clear(profile="南湖")` 永远清不掉
    （key 是 `profile|model|task`），而错误文案恰好教用户"去设置页点测试连接再重试" ——
    那个操作必须真的能清。现在按"非空字段逐位相等"匹配（空字段=通配）。
    """
    with _BREAKER_LOCK:
        if not (profile or model or task):
            n = len(_BREAKER)
            _BREAKER.clear()
            return n
        removed = 0
        for k in list(_BREAKER):
            _root, k_profile, k_model, k_task, k_thinking = k
            if ((not profile or k_profile == profile)
                    and (not model or k_model == model)
                    and (not task or k_task == task)
                    and (not thinking or k_thinking == thinking)):
                _BREAKER.pop(k, None)
                removed += 1
        return removed


def empty_retry_plan(finish: str | None, thinking: str | None, max_tokens: int,
                     model_cap: int = 0) -> list[dict]:
    """**空内容重试计划**（第四十五轮 E4 下半）。

    现场：Kimi-K3 + `thinking=high` + max_tokens=3000 → 221 秒后
    `LLMError: 模型返回空内容（finish=stop）`。旧阶梯只会把 thinking **降一档**（high→low），
    而"思考吃掉全部预算"这件事在 low 档同样会发生；`finish=length` 那条更糟 ——
    加倍了预算却**仍然开着思考**，多出来的 token 又被思考吃光。

    所以计划改成：
      · `finish=length`：预算 ×2 **并且**把 thinking 关掉（多出来的预算必须留给正文）；
      · `finish=stop` 且 thinking≠off：一次降到 **off**（不是降一档）；
      · 本来就没开思考：只加倍一次预算。
    返回 `[{max_tokens, thinking, why}]`，按顺序尝试。

    v1.49.1：新增可选 `model_cap` —— 加倍后的预算**必须夹在模型上限内**。
    实测踩过：模型 cap=16000、首轮 12010，这里 ×2 直接发出 **24020** 的请求，
    上游只能报 400/截断，"扩预算重试"反而更糟。`model_cap=0`（默认/未知）= 不夹，
    与旧调用方式（3 个位置参数）行为完全一致。
    """
    _th = str(thinking or "off").strip().lower()
    _cap = max(0, int(model_cap or 0))

    def _clamp(n: int) -> int:
        n = int(n)
        return min(n, _cap) if _cap else n

    plan: list[dict] = []
    if str(finish or "").lower() == "length":
        _x2 = _clamp(max_tokens * 2)
        plan.append({"max_tokens": _x2, "thinking": "off",
                     "why": f"length→max_tokens×2({_x2})"
                            f"{'，封顶模型上限' if _cap and _x2 == _cap else ''}+thinking=off"})
    if _th not in ("off", "none", ""):
        plan.append({"max_tokens": _clamp(max_tokens), "thinking": "off",
                     "why": f"空内容→thinking {thinking}→off"})
    else:
        _x2 = _clamp(max_tokens * 2)
        plan.append({"max_tokens": _x2, "thinking": "off",
                     "why": f"空内容→max_tokens×2({_x2})"
                            f"{'，封顶模型上限' if _cap and _x2 == _cap else ''}"})
    return plan


THINKING_MIN_TOKENS = 8000


def effective_max_tokens(base: int, thinking: str | None) -> int:
    """思考档开着时给 max_tokens 一个**下限**（第四十五轮 E4）。

    用户 2026-11-25 现场：南湖 MaaS 的 Kimi-K3 + `thinking=high` 提问，
    221 秒后报 `LLMError: 模型返回空内容（finish=stop）`。
    根因是 `routes.ask.max_tokens=3000` —— **思考 token 与正文共用这个预算**，
    长思考把 3000 全吃光，正文自然为空，而 `finish` 仍然是 `stop`。

    所以：思考档不是 off 时，预算至少 `THINKING_MIN_TOKENS`（只抬不降；
    路由里写了更大的值就以路由为准）。

    v1.49.1：这个函数**保留原语义**（只吃 base/thinking，不看任务与输入），
    供外部脚本/门禁继续按旧契约调用；`chat()` 已改走信息更全的
    `budget_floor(task, base, thinking) + effective_max_tokens` 组合，见下。
    """
    _t = str(thinking or "off").strip().lower()
    if _t in ("off", "none", ""):
        return int(base or 0)
    return max(int(base or 0), THINKING_MIN_TOKENS)


# ---------------------------------------------------------------------------
# 动态 token 地板（v1.49.1）
# ---------------------------------------------------------------------------
# 现场（用户实测）：综述编译一次输出 7543 tokens、`max_tokens=8000`、thinking=high
# → `finish_reason=length` 截断 → JSON 残缺 → 上层判"没有可用输出"走兜底。
# 两个原因叠加：
#   ① 任务默认上限偏低（已在本轮 `DEFAULT_ROUTES` 整体抬高）；
#   ② **输入越长、需要的输出越长**（摘要/笔记/评审要看全量上下文），
#      而旧实现在 `route.max_tokens` 之外**没有按输入规模抬预算**的机制。
#
# 所以给一个纯函数地板：`max(base, min(cap, max(1024, input*1.2, task_min)))`。
# 纯函数的意义是**可单测、无副作用、无 IO** —— 预算策略出问题时能单独定位，
# 不会被"网络/DB/重试"混在一起。
#
# task_min 的来源：各任务**真实产出**量级（不是拍脑袋的上限），见 `DEFAULT_ROUTES` 注释。
TASK_MIN_TOKENS: dict[str, int] = {
    "survey_compile": 12000,     # 综述正文单次编译：实测 6–10k，带 thinking 要更多
    "ask": 6000,                 # 问答：长上下文 + 结构化回答
    "notes_gen": 4000,           # 精读笔记 JSON
    "recommend": 3000,           # 推荐卡片 JSON 数组
    "translate": 4096,           # 整页翻译（段落级）
    "figure_ocr": 2048,
    "qa_judge": 2000,
    "verify_claim": 1600,
    "rerank": 1600,
    "tldr": 1000,
    "query_rewrite": 1024,
}
# 兜底地板：任何任务的预算都不低于这个值（避免"路由里写了 400"这种老配置又把结构化
# 输出截断；结构化 JSON 落到 1000 token 以下基本都是残缺的）。
FLOOR_MIN = 1024
# 输入 token → 输出预算的折算系数（1.2 = "输出至少能有输入的 1.2 倍预算"，纯启发式）。
FLOOR_INPUT_RATIO = 1.2


def budget_floor(task: str, *, input_tokens: int = 0, base: int = 0,
                 model_cap: int = 0) -> int:
    """按任务 / 输入规模 / 模型能力算 max_tokens 的**地板**（纯函数）。

    语义：`max(base, min(model_cap or ∞, max(FLOOR_MIN, input_tokens*1.2, task_min)))`

    · `base`          调用方或路由显式给了更大的值 → **以它为准**（只抬不降）；
    · `task_min`      任务级下限（`TASK_MIN_TOKENS`，未知任务 = 0）；
    · `input_tokens`  本次输入规模（近似值即可，见 `approx_tokens()`）；
    · `model_cap`     模型可用的输出上限；**0/未知 = 不设上限**（旧行为兼容，绝不因此变小）。

    返回 int；任何负数/异常输入都按 0 处理（调用方传 -1 表示"未知"时不至于把预算拉成负数）。
    """
    def _n(v, d=0) -> int:
        try:
            return max(0, int(v or 0))
        except (TypeError, ValueError):
            return d

    din = _n(input_tokens)
    dbase = _n(base)
    cap = _n(model_cap)
    tmin = _n(TASK_MIN_TOKENS.get(str(task or "").strip(), 0))
    want = max(FLOOR_MIN, int(din * FLOOR_INPUT_RATIO), tmin)
    if cap:
        # 已知模型上限就夹住**两边**：地板不能超 cap（上游 400），
        # 调用方给的 base 也不能超 cap —— 否则"显式 base"会把上游打成 400。
        want = min(want, cap)
        dbase = min(dbase, cap)
    # base 只抬不降：调用方显式给的值比算出来的地板大就以它为准。
    return max(dbase, want)


def approx_tokens(messages: list[dict] | None, chars_per_token: float = 3.5) -> int:
    """**近似输入 token 数**（不发请求、不用 tokenizer）。

    口径：文本字符数 / 3.5。中文约 1.5–2 字/token，英文约 4 字符/token，
    3.5 是个偏保守的中值；结构化字段（图片 URL 等）按序列化长度计。
    它只用来**抬预算地板**，不需要精确 —— 精确值拿到 `usage` 之后再兜一次。
    """
    try:
        text = json.dumps(messages or [], ensure_ascii=False)
    except Exception:                                            # noqa: BLE001
        return 0
    return int(len(text) / max(0.5, float(chars_per_token or 3.5)))


def truncation_retry_plan(*, max_tokens: int, model_cap: int = 0,
                          reasons: int = 2) -> list[dict]:
    """**截断 / 解析失败的重试计划**（v1.49.1）。

    与 `empty_retry_plan` 的区别：那个只处理"空内容"，本函数处理"有内容但不可用"：
    · `finish_reason=length`（文本非空但被截断，JSON 必然残缺）；
    · `parse_json` 失败（模型输出了非 JSON 的废话 / 截断的 JSON / 格式不符）。
    两种都**不是**"再问一遍同样的参数"能解决的，必须：预算 ×2（夹模型 cap）+ thinking 强制 off
    （思考 token 与正文共用预算，不关思考等于把新增预算又喂给思考）。

    返回 `[{max_tokens, thinking, why}]`，默认最多 2 次（第一次 ×2，第二次 ×4，封顶 cap）。
    """
    out: list[dict] = []
    cur = max(1, int(max_tokens or 0))
    cap = max(0, int(model_cap or 0))
    for _ in range(max(1, int(reasons))):
        if cap and cur >= cap:
            break           # 已经顶到模型上限，再翻倍也没意义（上游会 400）
        nxt = cur * 2
        capped = bool(cap) and nxt >= cap
        if capped:
            nxt = cap
        out.append({"max_tokens": int(nxt), "thinking": "off",
                    "why": f"截断→max_tokens×2({int(nxt)})"
                           f"{'，封顶模型上限' if capped else ''}+thinking=off"})
        cur = nxt
        if capped:
            break           # 这一步已经把预算推到上限，不再产生更多重复档
    return out


# ---------------------------------------------------------------------------
# 返回结构
# ---------------------------------------------------------------------------

@dataclass
class Result:
    text: str
    profile: str
    model: str
    task: str
    cached: bool = False
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    key: str = ""
    raw: dict | None = None
    # v1.49.1：本次调用**实际生效**的 max_tokens（动态地板/思考下限之后的值）。
    # `chat_json` 的截断重试要以它为基数扩预算——用 `tokens_out` 当基数在
    # "首轮截断→内部重试"之后会失真（重试那次的输出 token 已经不是首轮预算了）。
    max_tokens: int = 0

    @property
    def tokens_in(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def tokens_out(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def reasoning_tokens(self) -> int:
        return int(((self.usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)

    @property
    def finish_reason(self) -> str:
        """上游 `finish_reason`（v1.49.1）。`length` = 被 max_tokens 截断。

        旧实现只在 `chat()` 内部临时看这个字段，调用方（含 `chat_json` 的恢复逻辑、
        上层兜底判断）拿不到 —— 于是一次 7543/8000 的截断在调用方看来只是
        "模型给了点东西但解析不出来"。现在暴露成只读属性，缓存命中时为 ""（未知）。
        """
        try:
            return str(((self.raw or {}).get("choices") or [{}])[0].get("finish_reason") or "")
        except Exception:                                        # noqa: BLE001
            return ""


class LLMError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0, body: str = "", task: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body
        self.task = task


class JSONParseError(LLMError):
    pass


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------

class LazyLLM:
    """惰性模型客户端：**第一次真正用到时才建 `LLM`**（F-09）。

    为什么需要：`survey.compare.generate_candidates(use_llm=False)`、`survey.batch`（不写大纲时）
    、`survey.merge.propose(create_llm=True)` 这些"纯逻辑"路径，旧实现会先 `LLM(settings)`
    ——而 `LLM.__init__` 要解析 provider/base_url/密钥，**没有密钥就直接抛 ProviderError**，
    于是"不需要模型的路径"反而失败（独立安装/无 key 环境最常见）。
    代理只推迟构造，任何真实调用的行为与 `LLM` 完全一致（`with`/`close`/属性全透传）。
    """

    def __init__(self, settings: "Settings", conn=None):
        self._settings = settings
        self._conn = conn
        self._real: LLM | None = None

    @property
    def created(self) -> bool:
        return self._real is not None

    def _get(self) -> "LLM":
        if self._real is None:
            self._real = LLM(self._settings) if self._conn is None else LLM(self._settings, self._conn)
        return self._real

    def __getattr__(self, item):
        return getattr(self._get(), item)

    def __enter__(self) -> "LazyLLM":
        self._get()
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def close(self) -> None:
        if self._real is not None:
            self._real.close()
            self._real = None


class LLM:
    def __init__(self, settings: Settings, conn: sqlite3.Connection | None = None):
        self.s = settings
        self._given = conn                     # 传入连接 = 调用方保证单线程（CLI/测试）
        self._own = conn is None
        # 并发调用（翻译页、批量综述）时**每个线程一条连接**：
        # 共享一条 sqlite3 连接跨线程 commit 会随机抛
        # "cannot commit - no transaction is active" / SystemError（实测踩过）。
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        self._db_lock = threading.RLock()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._given is not None:
            return self._given
        c = getattr(self._local, "conn", None)
        if c is None:
            c = store.connect(self.s)
            self._local.conn = c
            with self._db_lock:
                self._all_conns.append(c)
        return c

    @property
    def cache(self) -> cache_mod.Cache:
        return cache_mod.Cache(self.s, self.conn)

    def close(self) -> None:
        if not self._own:
            return
        with self._db_lock:
            conns, self._all_conns = self._all_conns, []
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        c = getattr(self._local, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
            self._local.conn = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- 路由 ---------------------------------------------------------------
    def route(self, task: str) -> dict:
        r = self.s.route(task)
        r.setdefault("thinking", "off")
        return r

    # -- 主入口 -------------------------------------------------------------
    def chat(self, task: str, messages: list[dict], *, profile: str | None = None,
             model: str | None = None, thinking: str | None = None,
             temperature: float | None = None, max_tokens: int | None = None,
             json_mode: bool = False, use_cache: bool = True,
             cache_meta: dict | None = None, prompt_version: str | None = None,
             timeout: int = 180, deadline_s: float | None = None,
             recover: bool = True, _floor: bool = True,
             _no_breaker: bool = False) -> Result:
        """主入口。`_floor=False` 仅供 `chat_json` 的重试阶段使用：

        重试阶段预算已经由 `truncation_retry_plan` 算好（×2、夹 cap），
        再走一遍地板/思考下限会把它抬回去，扩预算就不生效了。对外部调用方
        这个参数**不应出现**（下划线前缀 = 内部）。
        """
        # v1.53.10：批量重生成（全库翻译/图内文字）可用 `ZJNOTE_NO_BREAKER=1` 关闭熔断，
        # 避免一次瞬时超时把整批 worker 封 600s；单次调用仍各自有 timeout/重试。
        if not _no_breaker:
            try:
                import os as _os_nb
                _no_breaker = str(_os_nb.environ.get("ZJNOTE_NO_BREAKER", "")).strip().lower() in (
                    "1", "true", "yes", "on")
            except Exception:
                pass
        route = self.route(task)
        profile = profile or route.get("profile") or "deepseek-official"
        model = model or route.get("model") or "deepseek-flash"
        thinking = thinking if thinking is not None else route.get("thinking", "off")
        _eff_thinking = str(thinking or "off").strip().lower()
        temperature = route.get("temperature", 0.3) if temperature is None else temperature
        _explicit_cap = 0
        if max_tokens is None and task in getattr(self.s, "routes_explicit", set()):
            try:
                _explicit_cap = int(route.get("max_tokens") or 0)
            except Exception:
                _explicit_cap = 0
        max_tokens = max_tokens or route.get("max_tokens", 2000)
        json_mode = bool(json_mode or route.get("json", False))

        params: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens,
                                  "thinking": thinking, "json": json_mode}
        pv = prompt_version or prompts.PROMPT_VERSION
        key = cache_mod.make_key(task=task, profile=profile, model=model,
                                 prompt_version=pv, params=params, payload=messages)

        if use_cache:
            with self._db_lock:
                hit = self.cache.get(key)
            if hit:
                with self._db_lock:
                    budget.record(self.conn, task=task, profile=profile, model=model, cached=True,
                                  ok=True, latency_ms=0, tokens_in=0, tokens_out=0)
                # F-16：`Cache.get()` 会把内部键 `_cached`/`_key` 塞进 payload（缓存层契约），
                # 但 `Result.raw` 是"上游原始响应"的语义 —— 内部键进去会让调用方/前端
                # 看到一个不存在的 `_key` 字段（第四十六轮实测）。这里按前缀剔除。
                _raw = {k: v for k, v in hit.items() if not str(k).startswith("_")}
                return Result(text=hit.get("text", ""), profile=profile, model=model, task=task,
                              cached=True, usage=hit.get("usage") or {}, key=key, raw=_raw,
                              max_tokens=int(max_tokens or 0))

        # 第四十四轮 E5：**超时与 max_tokens 对外部模型更友好**。
        # ①超时默认 300 s（旧 180 s；思考型模型 + 长上下文实测常在 200–280 s 才回包）；
        # ②`max_tokens` 未显式给时，若路由没写就按"模型能力上限的 60%，至少 3000"估。
        # F-06：`int(timeout or 0)` 会把亚秒超时截成 0 → 落成 300 s（想快速失败反而等 5 分钟）。
        # 现在按 float 解析，只在"未指定/≤0"时才回落到路由默认或 300。
        try:
            _t = float(timeout or 0)
        except (TypeError, ValueError):
            _t = 0.0
        timeout = _t if _t > 0 else (float(route.get("timeout_s") or 0) or 300.0)
        # v1.49.1：**先查模型输出上限**（动态地板要用它夹住预算；上游对超 cap 的
        # max_tokens 通常直接 400，所以必须夹）。
        _cap = 0
        try:
            _cap = int((providers.model_caps(self.s, profile, model) or {}).get("max_tokens") or 0)
        except Exception:                                        # noqa: BLE001
            _cap = 0
        if not max_tokens:
            max_tokens = int(route.get("max_tokens") or 0) or (max(3000, int(_cap * 0.6)) if _cap else 3000)

        # 第四十五轮 E4：思考档开着时抬高预算下限（否则思考把预算吃光 ⇒ 空内容 + finish=stop）
        max_tokens = effective_max_tokens(max_tokens, thinking)
        # v1.49.1：**动态地板**——按输入规模再抬一次（长输入要长输出；综述编译/问答是重灾区）。
        # 顺序很重要：先按 thinking 抬到 8000，再用 budget_floor 按输入/任务抬到目标，
        # 最后再过一次 effective_max_tokens 保证"thinking 开着时正文预算不低于地板"
        # （地板算出来的值若比 THINKING_MIN_TOKENS 小，thinking 档仍要守住 8000）。
        #
        # `_floor=False`（`chat_json` 重试阶段）：预算已由调用方算好，**不再二次抬升**，
        # 否则"扩到 16000"会被地板/思考下限再改一遍，重试就白做了。
        if _floor:
            _in_tok = approx_tokens(messages)
            max_tokens = budget_floor(task, input_tokens=_in_tok, base=max_tokens, model_cap=_cap)
            max_tokens = effective_max_tokens(max_tokens, thinking)
        if _cap:                     # 地板/思考下限可能被抬过 cap → 再夹一次（上游会 400）
            max_tokens = min(max_tokens, _cap)
        # v1.50.0（V50-203）：用户显式配置的 max_tokens 是**单次硬上限**，
        # 自动地板/思考下限/截断恢复都不得突破（低于任务建议值时不静默调大）。
        if _explicit_cap:
            max_tokens = min(int(max_tokens), int(_explicit_cap))
        t0 = time.time()
        # v1.26.0（R25-①）：熔断器命中就毫秒级失败（别再让一个黑洞来源吃掉 9 分钟）
        # F-02：命中熔断也算一次"失败的调用"，必须落 `llm_calls` —— 否则用户查库只看到
        # 上一次超时，看不到"本次被跳过"，可观测性缺口会让人误判成"根本没调用"。
        try:
            if not _no_breaker:
                breaker_check(profile, model, task, thinking=_eff_thinking)
        except LLMError as _be:
            with self._db_lock:
                try:
                    budget.record(self.conn, task=task, profile=profile, model=model,
                                  cached=True, ok=False, latency_ms=0, tokens_in=0, tokens_out=0,
                                  error=f"breaker: {str(_be)[:160]}")
                except Exception:                                # noqa: BLE001
                    pass
            raise
        _usages: list[dict] = []
        try:
            try:
                raw = self._attempt(task, profile, model, messages, thinking=thinking,
                                    temperature=temperature, max_tokens=max_tokens,
                                    json_mode=json_mode, timeout=timeout,
                                    deadline_s=deadline_s)
                _usages.append(raw.get("usage") or {})
            except LLMError as _e1:
                # F-17：上游不认识 `response_format` 时会回 400。旧实现直接失败（而且
                # `models` 写成 list 时能力表为空 ⇒ 连"该不该降级"都判断不了）。
                # 现在：400 且报错文本提到 response_format → 去掉 json 模式重试**一次**。
                _msg = (str(getattr(_e1, "body", "") or "") + " " + str(_e1)).lower()
                if json_mode and int(getattr(_e1, "status", 0) or 0) == 400 and "response_format" in _msg:
                    raw = self._attempt(task, profile, model, messages, thinking=thinking,
                                        temperature=temperature, max_tokens=max_tokens,
                                        json_mode=False, timeout=timeout,
                                        deadline_s=deadline_s)
                    _usages.append(raw.get("usage") or {})
                else:
                    raise
        except LLMError as e:
            # `_attempt` 已经为该次请求落过一条失败记录；这里不再重复记账。
            # 只有"连上了但没回包"（超时 / 504 / 200 空体）才熔断；
            # 4xx 是配置问题（改配置即可，熔断反而挡住修复后重试）。
            # v1.39.1（第三十九轮 B40）：**DNS/连接类失败不得熔断**。
            # 实测事故：一次瞬时 `URLError: Temporary failure in name resolution`（status=0）
            # 被判成"黑洞来源"，把该 (来源,模型,任务) 封锁 **600 s**，
            # 之后 10 分钟内**所有**同路由调用被毫秒级拒绝（笔记生成全部失败）。
            # 这类是**瞬时网络抖动**，正确策略是短退避重试，不是熔断。
            _blob = (str(e) + " " + str(getattr(e, "body", "") or "")).lower()
            _net_transient = any(x in _blob for x in (
                "name resolution", "name or service not known", "temporary failure",
                "connection refused", "network is unreachable", "nodename nor servname",
                "connection reset", "ssl", "certificate verify"))
            # ⚠ 必须用 int 比较：`str(status) in (408, 504)` 是**字符串对整数**，恒为 False
            # （我第一版就写错了，靠行为验证抓回来：504 本该熔断却被判成不该熔断）。
            _st = int(getattr(e, "status", 0) or 0)
            _timeout_like = ("timed out" in _blob) or _st in (408, 504) \
                or (_st == 0 and not _net_transient)
            if _timeout_like and not _net_transient and not _no_breaker:
                breaker_record(profile, model, task, str(e), thinking=_eff_thinking)
            raise
        if not _no_breaker:
            breaker_clear(profile, model, task, thinking=_eff_thinking)

        latency = int((time.time() - t0) * 1000)
        text = _extract_text(raw)
        usage = raw.get("usage") or {}
        _fin = (raw.get("choices") or [{}])[0].get("finish_reason")
        _tries: list[str] = []

        def _recover(want_usable: bool) -> bool:
            """**截断 / 空内容的自愈重试**（v1.49.1，取代原来只处理"空文本"的写法）。

            `want_usable=True` 是 `chat_json` 传进来的：只要 `finish_reason=length`，
            哪怕文本非空**也**要重试 —— 因为被截断的 JSON 一定解析不出来，
            旧实现在这里直接交给上层兜底（用户看到"模型没有任何可用输出"）。

            计划来源：
              · 空内容 → `empty_retry_plan`（既有语义，原样复用）；
              · 截断   → `truncation_retry_plan`（×2 / ×4，thinking 强制 off，夹模型 cap）。
            """
            nonlocal raw, text, usage, _fin
            steps: list[dict] = []
            if want_usable and str(_fin or "").lower() == "length":
                steps.extend(truncation_retry_plan(max_tokens=max_tokens, model_cap=_cap))
            steps.extend(empty_retry_plan(_fin, thinking, max_tokens, model_cap=_cap))
            for _step in steps:
                if _step["why"] in _tries:      # 两个计划可能给出同一档，别重复打
                    continue
                if _cap:
                    _step["max_tokens"] = min(int(_step["max_tokens"]), int(_cap))
                if _step["max_tokens"] <= max_tokens and _step["thinking"] == thinking:
                    continue                    # 没有任何变化的重试 = 白花一次请求
                try:
                    _raw2 = self._attempt(task, profile, model, messages,
                                          thinking=_step["thinking"],
                                          temperature=temperature,
                                          max_tokens=_step["max_tokens"],
                                          json_mode=json_mode, timeout=timeout,
                                          deadline_s=deadline_s)
                    _usages.append(_raw2.get("usage") or {})
                except budget.BudgetExceeded:
                    raise                    # 预算耗尽必须中止恢复，不能被“重试失败”吞掉
                except Exception:                                    # noqa: BLE001
                    _tries.append(_step["why"] + "（请求失败）")
                    continue
                _tries.append(_step["why"])
                _t2 = _extract_text(_raw2)
                if not _t2.strip():
                    continue
                _f2 = (_raw2.get("choices") or [{}])[0].get("finish_reason")
                if want_usable and str(_f2 or "").lower() == "length":
                    # 重试后**还是截断**：文本保留着（错误信息要用），但继续下一次
                    raw, text, usage, _fin = _raw2, _t2, _raw2.get("usage") or usage, _f2
                    continue
                raw, text = _raw2, _t2
                usage = _raw2.get("usage") or usage
                _fin = _f2
                return True
            return bool(text.strip())

        if not text.strip() or str(_fin or "").lower() == "length":
            _recover(want_usable=False)
        # v1.50.0（V50-202）：普通 chat 最终仍被截断 => 失败，不得缓存“半截正文”。
        # chat_json 会传 recover=False，由 JSON 层统一做截断/解析恢复。
        if str(_fin or "").lower() == "length":
            if not recover:
                pass
            else:
                raise LLMError(
                    f"模型输出仍被截断（finish=length；已尝试：{('、'.join(_tries) or '无')}；"
                    f"max_tokens={max_tokens}，thinking={thinking}）", task=task)
        if not text.strip():
            _rt = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
            # 第四十五轮 E4（留痕）：**空内容失败也必须落 `llm_calls`**。
            # 旧实现只有成功/缓存命中会记录，于是"问答为什么空"在库里查不到任何痕迹
            # （用户现场：221 秒后报错，DB 里连一行 `task=ask` 都没有）。
            # `_attempt` 已为每次请求记账；这里只抛诊断，不重复记录。
            raise LLMError(
                f"模型返回空内容（finish={_fin}；已尝试：{('、'.join(_tries) or '无')}；"
                f"max_tokens={max_tokens}，thinking={thinking}，"
                f"reasoning_tokens={_rt if _rt is not None else '未返回'}，"
                f"timeout={timeout}s）", task=task)
        # 缓存 payload 保留**最终上游响应的原始 usage**（不能把聚合值塞回 raw 语义）；
        # `Result.usage` 才用全部 attempt 的聚合值。
        _final_usage = dict(usage or {})
        # v1.50.0（V50-201）：每次 `_attempt` 已单独记账；这里汇总本次 chat 的
        # **全部实际请求** usage（含未采用的截断响应），不再重复记录。
        _sum_u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for _u in _usages:
            for _k in _sum_u:
                try:
                    _sum_u[_k] += int((_u or {}).get(_k) or 0)
                except Exception:
                    pass
        if not any(_sum_u.values()):
            _sum_u = usage or _sum_u
        usage = _sum_u
        if use_cache and text and recover:
            with self._db_lock:
                self.cache.put(key, task=task, profile=profile, model=model, prompt_version=pv,
                               payload={"text": text, "usage": _final_usage,
                                        "model": raw.get("model", model),
                                        "finish_reason": _fin},
                               tokens_in=int(usage.get("prompt_tokens") or 0),
                               tokens_out=int(usage.get("completion_tokens") or 0),
                               meta=cache_meta)

        return Result(text=text, profile=profile, model=model, task=task, cached=False,
                      usage=usage, latency_ms=latency, key=key, raw=raw,
                      max_tokens=int(max_tokens or 0))

    # -- JSON ---------------------------------------------------------------
    def chat_json(self, task: str, messages: list[dict], **kw) -> tuple[Any, Result]:
        """取 JSON + 原始结果。

        v1.49.1：**截断/解析失败不再静默交给上层兜底**。
        现场：综述编译一次输出 7543 / max_tokens 8000 → `finish_reason=length` →
        JSON 残缺 → 旧实现直接 `raise JSONParseError`（上层只能"模型没有任何可用输出"）。
        现在：`finish=length` 或解析失败 → 扩预算（×2，夹模型 cap）+ thinking off 重试
        （`budget_floor` 保证地板已先行抬高，这里只是第二次机会）。
        全部失败抛 `LLMError`，消息里带 `finish_reason / max_tokens / tokens_out / parse_error`
        四个诊断字段 —— 用户/日志一眼看到"是预算不够还是模型没给 JSON"。

        调用方可用 `kw["recover"]`（默认 True）关掉重试；重试次数用 `kw["recover_tries"]`。
        """
        recover = bool(kw.pop("recover", True))
        tries = int(kw.pop("recover_tries", 2) or 0)
        _kw0 = dict(kw)
        _kw0["recover"] = False
        res = self.chat(task, messages, **_kw0)
        err: Exception | None = None
        try:
            return parse_json(res.text), res
        except JSONParseError as e:
            err = e
        if not recover:
            raise err
        # 模型输出上限：用来夹住下一次的预算（未知 = 不设上限）
        cap = 0
        try:
            cap = int((providers.model_caps(self.s, res.profile, res.model) or {})
                      .get("max_tokens") or 0)
        except Exception:                                        # noqa: BLE001
            cap = 0
        # 本次**实际**用的预算：取 `Result.raw` 里回显的请求参数优先（有的网关会回），
        # 否则用已用输出 token 当基数（截断场景下 tokens_out ≈ 被截断的那个上限，保守可用）。
        # 本次**实际生效**的预算（`chat()` 记在 Result 上，已含地板/思考下限）。
        # 不能用 `tokens_out` 当基数：`chat()` 内部可能已经重试过一次，
        # 那个输出 token 已经不是首轮预算了（实测会把 12010 推成 24020）。
        base_budget = int(getattr(res, "max_tokens", 0) or 0)
        if not base_budget:
            try:
                base_budget = int((res.raw or {}).get("max_tokens") or 0)
            except Exception:                                    # noqa: BLE001
                base_budget = 0
        if not base_budget:
            base_budget = max(int(res.tokens_out or 0), FLOOR_MIN)
        _tries: list[str] = []
        for step in truncation_retry_plan(max_tokens=base_budget, model_cap=cap, reasons=tries):
            _kw = dict(kw)
            _kw["thinking"] = step["thinking"]        # 思考 token 与正文共用预算 → 必须关
            _kw["max_tokens"] = step["max_tokens"]
            # ⚠️ `chat()` 会对传入的 max_tokens 再做预算地板/思考下限重算，可能把值抬回
            # 超过 `step` 的结果。重试阶段我们已经算好目标预算，这里关掉二次抬升，
            # 保证"扩展后的预算"真的生效、且不超过模型 cap。
            _kw["_floor"] = False
            _kw.setdefault("use_cache", False)        # 失败样本别再进缓存
            try:
                res2 = self.chat(task, messages, **_kw)
            except Exception as e2:                               # noqa: BLE001
                _tries.append(step["why"] + f"（请求失败：{e2}）")
                continue
            _tries.append(step["why"])
            try:
                return parse_json(res2.text), res2
            except JSONParseError as e3:
                err, res = e3, res2
                continue
        raise LLMError(
            f"模型输出无法解析为 JSON（任务 {task}）：finish_reason={res.finish_reason or '未知'}，"
            f"max_tokens={base_budget}，tokens_out={res.tokens_out}，"
            f"parse_error={str(err)[:200]}；"
            f"已尝试：{('、'.join(_tries) or '无')}。"
            f"若 finish_reason=length 说明预算仍不够，可在设置页调大该任务的 max_tokens。",
            task=task)

    # -- 视觉 ---------------------------------------------------------------
    def vision(self, task: str, prompt: str, images: list[bytes], **kw) -> Result:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img in images:
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
        kw.setdefault("thinking", "off")
        return self.chat(task, [{"role": "user", "content": content}], **kw)

    def vision_json(self, task: str, prompt: str, images: list[bytes], **kw) -> tuple[Any, Result]:
        res = self.vision(task, prompt, images, **kw)
        return parse_json(res.text), res

    # -- 单次请求（预算/记账唯一入口，v1.50.0 V50-201） ---------------------
    def _attempt(self, task: str, profile: str, model: str, messages: list[dict], *,
                 thinking: str, temperature: float, max_tokens: int, json_mode: bool,
                 timeout: float, deadline_s: float | None = None) -> dict:
        """发出**一次**真实 HTTP 请求，并在前后做预算/记账。

        所有路径（主请求、response_format 降级、empty/truncation 恢复、chat_json
        重试）都必须经这里，确保每个 request 恰好一条 `llm_calls`、且中间尝试的
        usage 不会丢。返回值保持上游 raw，聚合 usage 由 `chat()` 负责。
        """
        with self._db_lock:
            budget.require(self.s, self.conn)      # 超预算抛 BudgetExceeded（调用方降级）
        _t0 = time.time()
        try:
            raw = self._request(profile, model, messages, thinking=thinking,
                                temperature=temperature, max_tokens=max_tokens,
                                json_mode=json_mode, timeout=timeout,
                                deadline_s=deadline_s)
        except Exception as e:                                     # noqa: BLE001
            with self._db_lock:
                try:
                    budget.record(self.conn, task=task, profile=profile, model=model,
                                  cached=False, ok=False,
                                  latency_ms=int((time.time() - _t0) * 1000),
                                  tokens_in=0, tokens_out=0,
                                  error=redact(f"{type(e).__name__}: {e}")[:500])
                except Exception:                                  # noqa: BLE001
                    pass
            raise
        _u = (raw.get("usage") or {}) if isinstance(raw, dict) else {}
        with self._db_lock:
            try:
                budget.record(self.conn, task=task, profile=profile, model=model,
                              cached=False, ok=True,
                              latency_ms=int((time.time() - _t0) * 1000),
                              tokens_in=int(_u.get("prompt_tokens") or 0),
                              tokens_out=int(_u.get("completion_tokens") or 0))
            except Exception:                                      # noqa: BLE001
                pass
        return raw

    # -- 底层请求 -----------------------------------------------------------
    def _request(self, profile: str, model: str, messages: list[dict], *, thinking: str,
                 temperature: float, max_tokens: int, json_mode: bool, timeout: float,
                 deadline_s: float | None = None) -> dict:
        p = providers.resolve(self.s, profile)
        caps = providers.model_caps(self.s, profile, model)
        if caps and not caps.get("json", True) and json_mode:
            json_mode = False
        url = p["base_url"] + "/chat/completions"
        payload: dict[str, Any] = {"model": model, "messages": messages,
                                   "max_tokens": max_tokens, "temperature": temperature}
        if thinking in THINKING_MAP:
            payload["reasoning_effort"] = THINKING_MAP[thinking]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        # v1.26.0（R25-①）：**整次调用**有总预算（默认 timeout + 60 s），而不是"每次尝试 180 s × 3"。
        # 旧实现遇到黑洞来源（南湖 MaaS：/models ok、chat 不回包）要等 3×180 = 540 s，
        # 实测 `latency_ms=544747`；现在第二次尝试最多只能用到剩余预算，总耗时 ≤ deadline。
        _deadline = time.time() + (deadline_s if deadline_s else timeout + 60)
        last: LLMError | None = None
        for attempt in range(3):
            remain = _deadline - time.time()
            if remain <= 1.0:
                last = last or LLMError(f"总耗时超过 {int(deadline_s or timeout + 60)} s 预算",
                                        status=0, task="")
                break
            # P6-2：真实 HTTP 调用占一个全局名额（最多 4 个在飞）。拿不到名额也继续
            # （退化 = 不限流），绝不因为闸门本身让调用失败/卡死。
            _slot = _GLOBAL_SLOTS.acquire(timeout=max(1.0, min(remain, 600.0)))
            try:
                status, body, raw = _post_json(url, p["api_key"], payload,
                                               int(min(timeout, remain)))
            finally:
                if _slot:
                    _GLOBAL_SLOTS.release()
            if status == 200 and isinstance(raw, dict) and raw.get("choices"):
                return raw
            # v1.26.0（全库 A/B 实测）：DeepSeek 偶发 HTTP 200 + 空体（`null`）——
            # 旧实现把它当"非重试状态"直接失败，39 页图内文字因此只识别没翻译。
            # 这类是**服务端瞬时异常**，按可重试处理（最多两次），不进熔断。
            if status == 200 and raw is None:
                last = LLMError("HTTP 200 但没有响应体（服务端瞬时异常）", status=200)
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break
            text_body = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            # 某些 OpenAI 兼容端点不认 reasoning_effort → 去掉重试一次
            if status == 400 and "reasoning_effort" in text_body and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                last = LLMError(f"provider 不支持 reasoning_effort，已自动降级", status=status,
                                body=text_body[:300])
                continue
            last = LLMError(f"HTTP {status}: {text_body[:300]}", status=status, body=text_body[:500])
            if status == 0:
                # 超时/没回包：**最多再试一次**（原来是 3 次，白等 6 分钟）
                if attempt >= 1:
                    break
                time.sleep(1.0)
                continue
            if status not in RETRY_STATUS:
                break
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1) + (0.5 if status == 429 else 0))
        assert last is not None
        raise last


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _post_json(url: str, key: str, payload: dict, timeout: int) -> tuple[int, Any, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.loads(r.read().decode("utf-8"))
            return r.status, raw, raw
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        return e.code, body, None
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}", None


def _extract_text(raw: dict) -> str:
    try:
        msg = raw["choices"][0].get("message") or {}
    except (KeyError, IndexError, TypeError):
        return ""
    content = msg.get("content")
    # 第四十四轮 E3：思考型模型（Kimi-K3 / GLM 等）常把正文放在 `reasoning_content`，
    # `content` 为空串、`finish_reason=stop` —— 旧实现直接判"模型返回空内容"失败
    # （用户实测：南湖 MaaS 的 Kimi-K3 + high 必失败，而模型本身可用）。
    if not content or (isinstance(content, str) and not content.strip()):
        for alt in ("reasoning_content", "reasoning", "thinking"):
            alt_v = msg.get(alt)
            if isinstance(alt_v, str) and alt_v.strip():
                content = alt_v
                break
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") in ("text", "output_text"):
                parts.append(c.get("text") or "")
            elif isinstance(c, str):
                parts.append(c)
        return "".join(parts)
    return content or ""




# ---------------------------------------------------------------------------
# JSON 解析（容忍代码围栏 / 前后废话 / 单引号）
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)


def parse_json(text: str):
    if text is None:
        raise JSONParseError("空响应")
    s = text.strip()
    m = _FENCE.search(s)
    if m:
        s = m.group(1).strip()
    for candidate in (s, _slice_json(s, "{", "}"), _slice_json(s, "[", "]")):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            continue
    raise JSONParseError(f"无法解析 JSON：{text[:200]}")


def _slice_json(s: str, open_ch: str, close_ch: str) -> str | None:
    i, j = s.find(open_ch), s.rfind(close_ch)
    return s[i:j + 1] if i >= 0 and j > i else None


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
