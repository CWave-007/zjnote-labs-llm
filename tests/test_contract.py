"""labs-llm 契约测试：独立安装后必须成立的**行为**契约。

判据（每条都可判定）：
  1. 独立性：`zjnote` 不可导入，本仓只靠 labs-core 活着；
  2. 真实 HTTP 通路：用标准库 `http.server` 在 127.0.0.1 起一个假 OpenAI 兼容端点，
     通过 settings 的 provider/base_url 指过去 —— 验证问答真能拿到文本、usage/token 能解析。
     **不联网、不用真实 API key**；
  3. 缓存：同一请求第二次命中缓存（服务端请求计数不增加 + `cached=True`）；
  4. 预算：逐次记账（token 随调用增长，缓存命中不重复计 token）、超限被闸门拦住
     （按代码实际语义：闸门在缓存查找**之后**，故缓存命中即使超预算也放行）；
  5. 失败路径：500 重试后抛错、超时抛错并触发熔断，错误信息可定位（只断言关键子串）；
  6. prompts：模板渲染结果 + 版本号的**黄金值**逐字断言。

黄金值来源：主仓 zjnote v1.44.28（`PROMPT_VERSION = "2026-12-08.1"`）在同样 fixture 上
实测输出，签入本文件作为回归门；不是凭猜写下的期望值。
所有路径都在 pytest 的 `tmp_path` 下，不读用户真实知识库。
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fixtures import make_settings

# ---------------------------------------------------------------------------
# 假 OpenAI 兼容端点（仅本机回环，不出网）
# ---------------------------------------------------------------------------

REPLY = "分页 KV cache 把显存碎片压到 4% 以下，吞吐提升 2.4 倍 [1]。"
USAGE = {"prompt_tokens": 37, "completion_tokens": 21, "total_tokens": 58,
         "completion_tokens_details": {"reasoning_tokens": 0}}
UPSTREAM_MODEL = "fake-model-v1"          # 服务端回的上游模型名（应与请求里的 model 区分开）
HANG_SECONDS = 3.0                        # "hang" 模式挂住的时间：长于客户端 timeout 即可


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):         # 静音：测试输出里不要混服务端访问日志
        pass

    def handle_error(self, *args):        # 静音：客户端超时断开后，服务端写回包会 BrokenPipe
        pass

    def do_GET(self):
        """`providers.check()` 探活走 GET <base_url>/models。"""
        self.server.state.requests.append({"method": "GET", "path": self.path, "body": None})
        self._reply(200, {"object": "list",
                          "data": [{"id": "fake-model", "context_length": 8192}]})

    def do_POST(self):
        fake = self.server.state
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = None
        fake.requests.append({"method": "POST", "path": self.path,
                              "auth": self.headers.get("authorization"), "body": body})
        if fake.mode == "hang":
            time.sleep(HANG_SECONDS)
        if fake.mode == "fail500":
            self._reply(500, {"error": {"message": "upstream boom"}})
            return
        self._reply(200, {
            "id": "chatcmpl-fake", "object": "chat.completion", "model": UPSTREAM_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": REPLY}}],
            "usage": USAGE,
        })

    def _reply(self, code: int, obj) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass                          # 客户端已超时走人，属预期


class FakeOpenAI:
    """可切换模式的假服务：mode ∈ {"ok", "fail500", "hang"}，并记录收到的每个请求。"""

    def __init__(self) -> None:
        self.mode = "ok"
        self.requests: list[dict] = []
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._srv.state = self                # type: ignore[attr-defined]
        self._srv.daemon_threads = True       # 挂住的 handler 线程不阻碍退出
        self._srv.block_on_close = False
        # poll_interval=0.05：默认 0.5s 会让每个用例的 teardown 白等半秒（8 个用例 = 4s）
        threading.Thread(target=self._srv.serve_forever, args=(0.05,), daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._srv.server_address[1]}/v1"

    @property
    def posts(self) -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST"]

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


@pytest.fixture()
def fake():
    srv = FakeOpenAI()
    try:
        yield srv
    finally:
        srv.close()


@pytest.fixture(autouse=True)
def _isolated_process_state(monkeypatch):
    """端到端隔离：`ZJNOTE_DATA_DIR` 会把索引库指到真实库的 data/，必须清掉；
    熔断器是**进程级**全局字典，跨测试必须清零，否则前一个用例的失败会污染后一个。"""
    monkeypatch.delenv("ZJNOTE_DATA_DIR", raising=False)
    from labs_llm.client import breaker_clear
    breaker_clear()
    yield
    breaker_clear()


# ---------------------------------------------------------------------------
# 接线助手：把假端点挂成 provider，并把 ask 路由指过去
# ---------------------------------------------------------------------------

KEY = "lab-test-key-not-real"             # 明文假密钥：不读环境变量、不读 secrets.json
MESSAGES = [{"role": "user", "content": "paged attention 怎么省显存？"}]


def _add_provider(s, name: str, base_url: str, *, enabled: bool = True) -> str:
    s.raw.setdefault("providers", {})[name] = {
        "base_url": base_url,
        "api_key_ref": KEY,
        "enabled": enabled,
        "label": "假 OpenAI 兼容服务",
        "models": {"fake-model": {"context": 8192, "vision": False, "json": True}},
    }
    return name


def _route_to(s, profile: str, *, model: str = "fake-model") -> None:
    """把默认 ask 路由指向假 provider（temperature/max_tokens 固定，保证缓存键可复现）。"""
    s.raw.setdefault("routes", {})["ask"] = {
        "profile": profile, "model": model, "thinking": "off",
        "max_tokens": 256, "temperature": 0.3,
    }


def _wired(tmp_path, fake, **kw):
    s, conn = make_settings(tmp_path)
    _route_to(s, _add_provider(s, "fake-lab", fake.base_url, **kw))
    return s, conn


# ---------------------------------------------------------------------------
# 1. 独立性
# ---------------------------------------------------------------------------

def test_main_repo_not_importable():
    """本仓必须能脱离主仓工作：解释器里没有 zjnote，只有 labs_llm / labs_core。"""
    assert importlib.util.find_spec("zjnote") is None, "测试环境里存在主仓 zjnote，独立性验证无效"
    import labs_llm
    assert labs_llm.__version__.count(".") == 2


def test_imports_resolve_to_labs_namespaces():
    """生成器的导入改写真的生效了：模块级符号来自 labs_core / labs_llm，而不是主仓。"""
    from labs_llm import client, providers
    assert client.Settings.__module__ == "labs_core.config"
    assert client.store.__name__ == "labs_core.store"
    assert providers.resolve_secret.__module__ == "labs_core.config"
    assert client.budget.__name__ == "labs_llm.budget"


# ---------------------------------------------------------------------------
# 2. 真实 HTTP 通路（127.0.0.1 假服务）
# ---------------------------------------------------------------------------

def test_chat_over_fake_openai_gets_text_and_usage(tmp_path, fake):
    """问答通路端到端：真发 HTTP、拿到文本、解析出 usage/token。"""
    from labs_llm.client import LLM
    s, conn = _wired(tmp_path, fake)
    # 隔离证明：库根与索引库都在 tmp_path 下，没碰用户真实知识库
    assert str(s.db_path).startswith(str(tmp_path))

    res = LLM(s, conn).chat("ask", MESSAGES)

    assert res.text == REPLY, "正文被改写/截断"
    assert res.tokens_in == USAGE["prompt_tokens"], "prompt_tokens 没解析到 tokens_in"
    assert res.tokens_out == USAGE["completion_tokens"], "completion_tokens 没解析到 tokens_out"
    assert res.reasoning_tokens == 0
    assert res.usage["total_tokens"] == 58
    assert res.cached is False
    assert res.profile == "fake-lab" and res.model == "fake-model"
    assert res.raw["model"] == UPSTREAM_MODEL, "服务端回的上游模型名应原样保留"

    # 请求确实按 OpenAI 兼容协议发出：路径、Bearer 鉴权、payload 关键字段
    assert len(fake.posts) == 1, "一次成功调用应只发一次请求"
    req = fake.posts[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == f"Bearer {KEY}"
    assert req["body"]["model"] == "fake-model"
    # v1.49.x：预算有了动态地板（任务/输入/模型 cap 只抬不降）。
    # 路由写了 256，实际发出的是地板值（ask 任务下限 6000）；断言语义从"逐字 256"
    # 改成"等于当前策略算出的地板"，否则以后每次调策略都会误报。
    from labs_llm.client import budget_floor
    assert req["body"]["max_tokens"] == budget_floor("ask", base=256)
    assert req["body"]["temperature"] == 0.3
    assert req["body"]["messages"] == MESSAGES
    assert req["body"]["reasoning_effort"] == "none", "thinking=off 必须映射成 none（不思考）"


# ---------------------------------------------------------------------------
# 3. 缓存
# ---------------------------------------------------------------------------

def test_second_identical_request_hits_cache(tmp_path, fake):
    """同一请求第二次直接吃缓存：服务端计数不增加，且结果标 cached=True。"""
    from labs_llm.client import LLM
    from labs_llm import cache as cache_mod
    s, conn = _wired(tmp_path, fake)
    llm = LLM(s, conn)

    first = llm.chat("ask", MESSAGES)
    second = llm.chat("ask", MESSAGES)

    assert first.cached is False and second.cached is True
    assert len(fake.posts) == 1, "缓存命中却重新打了上游，等于缓存没生效"
    assert second.text == REPLY
    assert second.key == first.key
    assert second.usage == USAGE, "缓存里存了 usage，命中后必须还原（否则报表少算 token）"
    # 缓存行本身可查：命中计数 +1，且存了上游模型名
    stats = cache_mod.Cache(s, conn).stats()
    assert stats["entries"] == 1 and stats["hits"] == 1
    assert stats["tokens_in"] == 37 and stats["tokens_out"] == 21


def test_cache_key_covers_params_and_use_cache_false_bypasses(tmp_path, fake):
    """缓存键含参数：改 temperature 即新键；use_cache=False 时读写都不走缓存。"""
    from labs_llm.client import LLM
    s, conn = _wired(tmp_path, fake)
    llm = LLM(s, conn)

    a = llm.chat("ask", MESSAGES)
    b = llm.chat("ask", MESSAGES, temperature=0.9)
    assert b.cached is False and b.key != a.key, "temperature 变了缓存键却没变"
    assert len(fake.posts) == 2

    c = llm.chat("ask", MESSAGES, use_cache=False)
    assert c.cached is False and len(fake.posts) == 3, "use_cache=False 仍然命中了缓存"

    from labs_llm import cache as cache_mod
    assert cache_mod.Cache(s, conn).stats()["entries"] == 2, "use_cache=False 不应写入缓存"


# ---------------------------------------------------------------------------
# 4. 预算
# ---------------------------------------------------------------------------

def test_budget_usage_grows_and_cached_calls_add_no_tokens(tmp_path, fake):
    """预算记账：真调用累加 token；缓存命中只记一次调用（cached=1、token=0），不重复计费。"""
    from labs_llm.client import LLM
    from labs_llm import budget
    s, conn = _wired(tmp_path, fake)
    llm = LLM(s, conn)

    llm.chat("ask", MESSAGES)
    after_real = budget.used(conn)
    assert after_real["today_tokens"] == 58, "一次调用应记 37+21=58 token"
    assert after_real["today_calls"] == 1

    llm.chat("ask", MESSAGES)                      # 缓存命中
    after_cached = budget.used(conn)
    assert after_cached["today_tokens"] == 58, "缓存命中不该再计 token"
    assert after_cached["today_calls"] == 2, "缓存命中也要留一行调用记录"

    rows = [dict(r) for r in conn.execute(
        "select cached, ok, tokens_in, tokens_out from llm_calls order by call_id")]
    assert rows == [{"cached": 0, "ok": 1, "tokens_in": 37, "tokens_out": 21},
                    {"cached": 1, "ok": 1, "tokens_in": 0, "tokens_out": 0}]
    assert budget.report(conn)["by_task"][0]["tokens_total"] == 58


def test_budget_gate_blocks_uncached_but_lets_cache_through(tmp_path, fake):
    """预算闸门语义（按代码实际顺序）：新请求被拦、缓存命中放行 —— 闸门在缓存查找之后。"""
    from labs_llm.client import LLM
    from labs_llm import budget
    s, conn = _wired(tmp_path, fake)
    llm = LLM(s, conn)
    llm.chat("ask", MESSAGES)                      # 先把今天的量用到 58
    llm.chat("ask", MESSAGES)                      # 再留一条缓存

    s.raw["budget"] = dict(s.raw.get("budget") or {}, daily_tokens=1)   # 上限压到 1 token
    checked = budget.check(s, conn)
    assert checked["ok"] is False
    assert checked["reason"] == "已达当日 token 上限 1（今日已用 58）"
    assert checked["used_today"] == 58 and checked["daily_cap"] == 1

    n_before = len(fake.posts)
    with pytest.raises(budget.BudgetExceeded) as ei:
        llm.chat("ask", [{"role": "user", "content": "换一个问题"}])
    assert "当日 token 上限" in str(ei.value), "超预算的错误信息必须能定位到是哪条上限"
    assert ei.value.used_today == 58
    assert len(fake.posts) == n_before, "闸门必须在发请求之前拦住（不该白打上游）"

    hit = llm.chat("ask", MESSAGES)                # 同一请求：命中缓存
    assert hit.cached is True, "缓存命中在闸门之前，超预算也应放行"


# ---------------------------------------------------------------------------
# 5. 失败路径
# ---------------------------------------------------------------------------

def test_http_500_retries_then_raises_llm_error(tmp_path, fake):
    """上游 500：按 RETRY_STATUS 重试 3 次后抛 LLMError，错误信息含状态码与上游原文。"""
    from labs_llm.client import LLM, LLMError, breaker_check
    s, conn = _wired(tmp_path, fake)
    fake.mode = "fail500"

    t0 = time.time()
    with pytest.raises(LLMError) as ei:
        LLM(s, conn).chat("ask", MESSAGES)
    elapsed = time.time() - t0

    err = ei.value
    assert err.status == 500
    assert "HTTP 500" in str(err), "错误信息必须带状态码，否则无法定位"
    assert "upstream boom" in str(err), "上游响应体应被带进错误信息"
    assert "upstream boom" in err.body
    assert elapsed < 20, f"重试耗时失控：{elapsed:.1f}s"
    assert len(fake.posts) == 3, "500 属可重试状态，应尝试 3 次"

    # 失败也要落库（旧实现只记成功/缓存命中，导致"为什么失败"在库里查不到痕迹）
    rows = [dict(r) for r in conn.execute("select ok, error from llm_calls")]
    assert len(rows) == 1 and rows[0]["ok"] == 0
    assert "HTTP 500" in (rows[0]["error"] or "")

    # 500 是服务端错误而非"黑洞超时"：不该熔断（熔断会挡住修好后的重试）
    breaker_check("fake-lab", "fake-model", "ask")


def test_timeout_raises_trips_breaker_and_recovers(tmp_path, fake):
    """超时：抛 LLMError（status=0）→ 同路由随后被熔断毫秒级拒绝 → 清熔断后恢复。"""
    from labs_llm.client import LLM, LLMError, breaker_clear
    from labs_llm import budget
    s, conn = _wired(tmp_path, fake)
    fake.mode = "hang"
    llm = LLM(s, conn)

    t0 = time.time()
    with pytest.raises(LLMError) as ei:
        llm.chat("ask", MESSAGES, timeout=1)
    elapsed = time.time() - t0
    assert ei.value.status == 0
    assert "HTTP 0" in str(ei.value), "超时也要给可定位的错误前缀"
    assert "timed out" in str(ei.value).lower()
    assert elapsed < 20, f"超时路径耗时失控：{elapsed:.1f}s"

    # 熔断器：同 (profile, model, task) 冷却期内直接失败，不再发请求
    n_before = len(fake.posts)
    t1 = time.time()
    with pytest.raises(LLMError) as ei2:
        llm.chat("ask", [{"role": "user", "content": "再问一次"}], timeout=1)
    assert "冷却期" in str(ei2.value)
    assert time.time() - t1 < 2.0, "熔断后应毫秒级失败"
    assert len(fake.posts) == n_before, "熔断期间不得再打上游"

    # 真发出请求的那次失败必须落库（旧实现只记成功/缓存命中，导致"为什么失败"库里查不到）
    # 第四十七轮 F-02 起：**熔断命中也会留一行**（tokens=0、error 以 breaker: 开头），
    # 于是"被跳过"这件事在库里也查得到（以前是可观测性缺口）。
    fails = [dict(r) for r in conn.execute("select ok, error from llm_calls where ok=0"
                                          " order by call_id")]
    assert len(fails) == 2, fails
    _errs = [(r["error"] or "") for r in fails]
    assert any("timed out" in e.lower() for e in _errs), _errs
    assert any(e.startswith("breaker:") for e in _errs), _errs
    assert budget.used(conn)["today_calls"] == 1

    # 清熔断 + 上游恢复 → 立刻能重新调用（错误信息教用户"测试连接后重试"，这条路必须真通）
    assert breaker_clear("fake-lab") >= 1
    fake.mode = "ok"
    ok = llm.chat("ask", [{"role": "user", "content": "恢复后的问题"}])
    assert ok.text == REPLY and ok.cached is False


# ---------------------------------------------------------------------------
# 6. provider 注册与探活
# ---------------------------------------------------------------------------

def test_provider_check_records_health_into_db(tmp_path, fake):
    """`providers.check()` 真打 GET /models，并把健康度写进 provider_state 表。"""
    from labs_llm import providers
    s, conn = _wired(tmp_path, fake)

    got = providers.check(s, "fake-lab")
    assert got["health"] == "ok"
    assert got["models"] == ["fake-model"]
    assert got["detail"] == "1 个模型"
    assert fake.requests[0]["path"] == "/v1/models"

    row = dict(conn.execute("select profile, health, models_json from provider_state"
                            " where profile='fake-lab'").fetchone())
    assert row["health"] == "ok" and json.loads(row["models_json"]) == ["fake-model"]

    # 密钥只以掩码形式出现在列表视图里（配置/日志不得出现明文）
    view = next(p for p in providers.list_profiles(s) if p["profile"] == "fake-lab")
    assert view["has_key"] is True
    assert view["key_masked"] == "lab-te***real"
    assert KEY not in json.dumps(providers.list_profiles(s), ensure_ascii=False)


def test_provider_resolve_and_model_caps_edges(tmp_path, fake):
    """provider 解析的失败语义与 `models` 的两种配置形态（dict/list）都要能吃。"""
    from labs_llm import providers
    s, _conn = _wired(tmp_path, fake)
    _add_provider(s, "fake-off", fake.base_url, enabled=False)

    with pytest.raises(providers.ProviderError) as ei:
        providers.resolve(s, "no-such-profile")
    assert "未知 provider" in str(ei.value) and "no-such-profile" in str(ei.value)

    with pytest.raises(providers.ProviderError) as ei2:
        providers.resolve(s, "fake-off")
    assert "禁用" in str(ei2.value)

    # dict 形态：能力表可读
    assert providers.declared_models(s, "fake-lab") == ["fake-model"]
    assert providers.model_caps(s, "fake-lab", "fake-model")["context"] == 8192

    # list 形态（设置页存成 "a, b" 时）：声明名要能读，能力表退化为 {}
    # 回归点：旧实现在这里抛 AttributeError，导致**所有** LLM 调用失败
    s.raw["providers"]["fake-lab"]["models"] = ["fake-model", "other"]
    assert providers.declared_models(s, "fake-lab") == ["fake-model", "other"]
    assert providers.model_caps(s, "fake-lab", "fake-model") == {}

    ids, caps = providers.models_from_payload(
        {"data": [{"id": "m1", "context_length": 4096}, {"id": "m2"}]})
    assert ids == ["m1", "m2"]
    assert caps["m1"] == {"context": 4096, "vision": False, "inferred": False}
    assert caps["m2"]["inferred"] is True


# ---------------------------------------------------------------------------
# 7. prompts（黄金值逐字断言）
# ---------------------------------------------------------------------------

GOLD_QUERY_REWRITE = (
    '把用户的检索问题改写成 1-3 条更适合全文检索的查询式（补全领域缩写、给出同义表达）。'
    "\n"
    ''
    "\n"
    '用户问题：paged attention 如何降低显存占用？'
    "\n"
    ''
    "\n"
    '输出严格 JSON：{"queries": ["...", "..."], "keywords": ["..."]}'
    "\n"
    '只输出 JSON，不要解释。'
)

GOLD_ASK_USER = (
    '【问题】Q1'
    "\n"
    ''
    "\n"
    '【证据】（每条前缀 [n]，格式：出处·页码）'
    "\n"
    '[1] demo · p.3'
    "\n"
    ''
    "\n"
    '按系统要求输出 JSON。'
)

GOLD_TLDR = (
    '用 2-3 句中文概括这篇论文的核心（做了什么、关键方法、主要结论）。'
    "\n"
    '不要客套话，不要"本文提出"以外的引导语。只输出正文，≤180 字。'
    "\n"
    ''
    "\n"
    '标题：Paged Attention for LLM Serving'
    "\n"
    '正文/摘要片段：'
    "\n"
    'We propose ...'
)


@pytest.mark.parametrize("name,kwargs,expected", [
    ("QUERY_REWRITE", {"question": "paged attention 如何降低显存占用？"}, GOLD_QUERY_REWRITE),
    ("ASK_USER", {"question": "Q1", "evidence": "[1] demo · p.3"}, GOLD_ASK_USER),
    ("TLDR", {"title": "Paged Attention for LLM Serving", "body": "We propose ..."}, GOLD_TLDR),
])
def test_prompt_templates_render_golden(name, kwargs, expected):
    """模板渲染结果逐字稳定（黄金值来自主仓实测）：改一个字都会红，防止提示词静默漂移。"""
    from labs_llm import prompts
    assert prompts.get(name).format(**kwargs) == expected


def test_prompt_version_and_unknown_lookup():
    """PROMPT_VERSION 与 `version_of`（全局版本+模板内容哈希）都是缓存键成分，必须稳定。"""
    from labs_llm import prompts
    assert prompts.PROMPT_VERSION == "2026-12-08.1"
    assert prompts.version_of("TRANSLATE") == "2026-12-08.1+42edfd7a"
    assert prompts.version_of("ASK_SYSTEM") == "2026-12-08.1+b63725f0"
    assert prompts.version_of("QUERY_REWRITE") == "2026-12-08.1+9eb868b3"
    # 模板集合可枚举，且覆盖问答/翻译/综述三条主链路
    for required in ("TRANSLATE", "ASK_SYSTEM", "SURVEY_INTRO", "NOTE_GEN", "JUDGE_GROUNDING"):
        assert required in prompts._TEMPLATES

    with pytest.raises(KeyError) as ei:
        prompts.get("NO_SUCH_TEMPLATE")
    assert "未知提示词模板: NO_SUCH_TEMPLATE" in str(ei.value)


# ---------------------------------------------------------------------------
# 8. 客户端纯函数（结构化 JSON 与预算下限）
# ---------------------------------------------------------------------------

def test_parse_json_tolerates_fence_and_chatter():
    """结构化输出解析：代码围栏、前后废话都能救回来；纯垃圾必须显式报错。"""
    from labs_llm.client import JSONParseError, parse_json
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('好的：{"queries": ["x", "y"]} 完毕') == {"queries": ["x", "y"]}
    assert parse_json('[{"text": "hi", "box": [0, 0, 1, 1]}]') == [{"text": "hi", "box": [0, 0, 1, 1]}]
    with pytest.raises(JSONParseError) as ei:
        parse_json("not json at all")
    assert "无法解析 JSON" in str(ei.value)


def test_effective_max_tokens_and_empty_retry_plan():
    """两个"思考吃光预算"修复点的语义：抬下限（只抬不降）与空内容重试阶梯。"""
    from labs_llm.client import THINKING_MIN_TOKENS, effective_max_tokens, empty_retry_plan
    assert THINKING_MIN_TOKENS == 8000
    assert effective_max_tokens(3000, "high") == 8000, "思考档开着时预算下限应被抬到 8000"
    assert effective_max_tokens(12000, "high") == 12000, "路由写了更大的值要以路由为准（只抬不降）"
    assert effective_max_tokens(3000, "off") == 3000
    assert effective_max_tokens(0, None) == 0

    # finish=length：先加倍预算并关思考；再补一档"关思考"重试
    assert empty_retry_plan("length", "high", 1000) == [
        {"max_tokens": 2000, "thinking": "off", "why": "length→max_tokens×2(2000)+thinking=off"},
        {"max_tokens": 1000, "thinking": "off", "why": "空内容→thinking high→off"},
    ]
    # 本来就没开思考：只加倍一次预算
    assert empty_retry_plan("stop", "off", 700) == [
        {"max_tokens": 1400, "thinking": "off", "why": "空内容→max_tokens×2(1400)"},
    ]
