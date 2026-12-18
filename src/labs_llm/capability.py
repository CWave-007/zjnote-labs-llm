"""LLM 能力预检（v1.52.0）：单一真源，AI 入口/任务体共用。

为什么需要：
  · 旧实现只有 survey 编译在入口做 `_llm_preflight`；导入/增强/批量翻译/问答/推荐/图内文字
    等入口不检查，无 Key 时任务照样创建、逐项失败，用户看到"导入完成但笔记空白/0 译文"；
  · 设置页/任务体/多个端点各自判断，必然漂移；这里收口为：
      1) 快查：路由 → provider → 模型 → Key（不联网）；
      2) 探活（可选）：最小 chat，带 TTL 缓存/超时，确认"Key 真的可用"；
      3) 结构化错误：code/task/profile/model/error/hint，绝不返回 Key。

约定：
  · 本模块只读配置；不写配置/不落盘密钥；
  · 缓存 key 只含 Key 的 sha256 摘要（内存），不写日志/不返回；
  · 纯元数据导入 / 本地 OCR / 检索 / 阅读等不调用本模块（它们不需要模型）。
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time

from labs_core.config import Settings, resolve_secret

# 任务 → 中文名；与 DEFAULT_ROUTES 的任务键一致
TASK_LABELS: dict[str, str] = {
    "translate": "全文翻译",
    "notes_gen": "精读笔记",
    "tldr": "TL;DR",
    "ask": "问答",
    "survey_compile": "综述编译/增量提案",
    "recommend": "推荐",
    "figure_ocr": "图内文字识别/翻译",
    "query_rewrite": "问句改写",
    "rerank": "重排",
    "verify_claim": "引用核验",
    "qa_judge": "质量评审",
}

# 导入选项 → 需要的任务；纯元数据导入返回空列表
def requirements_for_import(*, note: str = "none", translate: bool = False,
                            propose: bool = False) -> list[str]:
    out: list[str] = []
    if str(note or "none") in ("tldr", "full"):
        out.append("notes_gen")
    if bool(translate):
        out.append("translate")
    if bool(propose):
        out.append("survey_compile")
    return out


def _label(task: str) -> str:
    return TASK_LABELS.get(task, task)


def _hint(code: str, task: str, profile: str = "", base_url: str = "") -> str:
    label = _label(task)
    if code == "llm_key_missing":
        return (f"先到「设置 → 模型来源」为 {profile or '对应来源'} 填写 API Key 并点「测试连接」；"
                f"或取消「{label}」后仅导入元数据")
    if code == "llm_provider_disabled":
        return f"到「设置 → 模型来源」启用 {profile or '对应来源'}，或把「{label}」路由改到可用来源"
    if code == "llm_provider_missing":
        return f"到「设置 → 模型来源」新增来源，再到「任务路由」把 {label} 指向它"
    if code == "llm_model_missing":
        return f"到「设置 → 任务路由」为 {label} 选择该来源已声明的模型"
    if code == "llm_route_missing":
        return f"到「设置 → 任务路由」配置 {label} 的来源与模型"
    if code == "llm_auth_failed":
        return "API Key 无效或无权限：重新粘贴完整 Key，并点「测试连接」确认"
    if code == "llm_unreachable":
        return "检查网络/代理与 Base URL，或稍后在设置页点「测试连接」"
    if code == "llm_budget_exceeded":
        return "今日/本月 token 预算已用尽：到「设置 → 预算」调整，或等下一周期"
    return "到「设置 → 模型来源」检查来源、Key 与测试连接"


def _classify_exception(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}".lower()
    if "budget" in text or "预算" in text or "exceed" in text:
        return "llm_budget_exceeded"
    if "401" in text or "403" in text or "unauthorized" in text or "forbidden" in text or "api key" in text and "invalid" in text:
        return "llm_auth_failed"
    if "缺少密钥" in text or "no_key" in text or "api_key_ref" in text and "未解析" in text:
        return "llm_key_missing"
    if "禁用" in text or "disabled" in text:
        return "llm_provider_disabled"
    if "未知 provider" in text or "unknown provider" in text:
        return "llm_provider_missing"
    if "base_url" in text:
        return "llm_unreachable"
    return "llm_unreachable"


def _fast_one(settings: Settings, task: str) -> dict:
    """不联网：路由/provider/模型/Key 四关。"""
    route = settings.route(task) or {}
    profile = str(route.get("profile") or "")
    model = str(route.get("model") or "")
    base = {"task": task, "label": _label(task), "profile": profile, "model": model}
    if not profile or not model:
        return {**base, "ok": False, "code": "llm_route_missing",
                "error": f"{_label(task)}没有配置任务路由",
                "hint": _hint("llm_route_missing", task, profile)}
    p = settings.provider(profile)
    if not p:
        return {**base, "ok": False, "code": "llm_provider_missing",
                "error": f"来源不存在：{profile}",
                "hint": _hint("llm_provider_missing", task, profile)}
    if not p.get("enabled", True):
        return {**base, "ok": False, "code": "llm_provider_disabled",
                "error": f"来源已停用：{profile}",
                "hint": _hint("llm_provider_disabled", task, profile)}
    models = p.get("models")
    if isinstance(models, str):
        # v1.52.0：兼容历史逗号分隔字符串（与 settings_store.provider_view 同口径）。
        names = [x.strip() for x in re.split(r"[,，]", models) if x.strip()]
    else:
        names = ([str(k) for k in models] if isinstance(models, dict)
                 else [str(x) for x in models] if isinstance(models, (list, tuple)) else [])
    if model not in names:
        return {**base, "ok": False, "code": "llm_model_missing",
                "error": f"模型 {model} 不属于来源 {profile}",
                "hint": _hint("llm_model_missing", task, profile)}
    if not resolve_secret(p.get("api_key_ref")):
        return {**base, "ok": False, "code": "llm_key_missing",
                "error": f"还没有可用的 API Key（{profile}）",
                "hint": _hint("llm_key_missing", task, profile)}
    base_url = str(p.get("base_url") or "").strip()
    if not base_url:
        return {**base, "ok": False, "code": "llm_unreachable",
                "error": f"来源 {profile} 缺少 Base URL",
                "hint": "到「设置 → 模型来源」填写 Base URL 后点「测试连接」"}
    return {**base, "ok": True, "code": "ok", "error": "", "hint": ""}


# 探活缓存：key=(task, profile, model, base_url, key_digest) → (timestamp, result)
_PROBE_CACHE: dict[tuple, tuple[float, dict]] = {}
_PROBE_LOCK = threading.Lock()
PROBE_TTL_S = 60.0


def clear_cache() -> None:
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()


def _key_digest(settings: Settings, profile: str) -> str:
    try:
        p = settings.provider(profile) or {}
        k = resolve_secret(p.get("api_key_ref")) or ""
        return hashlib.sha256(k.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return ""


def _probe_one(settings: Settings, task: str, *, timeout: int = 8,
               use_cache: bool = True) -> dict:
    fast = _fast_one(settings, task)
    if not fast.get("ok"):
        return fast
    profile, model = fast["profile"], fast["model"]
    base = str((settings.provider(profile) or {}).get("base_url") or "").strip()
    ck = (task, profile, model, base, _key_digest(settings, profile))
    now = time.time()
    if use_cache:
        with _PROBE_LOCK:
            hit = _PROBE_CACHE.get(ck)
        if hit and now - hit[0] < PROBE_TTL_S:
            return dict(hit[1], cached=True)
    # 熔断器已记录时先给原因（与 app._llm_preflight 旧语义一致）
    try:
        from labs_llm.client import LLM, breaker_check
        try:
            # 探活固定 off；只检查 off 熔断（v1.53.7：熔断按 thinking 隔离，不能再被 high 超时挡住探活）
            breaker_check(profile, model, task, thinking="off")
        except Exception as e:                                   # noqa: BLE001
            return {**fast, "ok": False, "code": _classify_exception(e),
                    "error": str(e)[:200], "hint": _hint(_classify_exception(e), task, profile)}
        # v1.53.7：探活是 8s 小请求，**绝不能写熔断**——旧实现里一次 DNS/瞬时超时会把
        # survey_compile(off) 封 600s，随后真正长调用全被「冷却期」挡住（用户只看到
        # 「模型不可用/没有任何可用输出」）。探活失败只返回本次错误，不污染熔断。
        _last_exc = None
        for _att in range(2):
            try:
                with LLM(settings) as llm:
                    llm.chat(task, [{"role": "user", "content": "仅做连通性检查，请只回复 OK"}],
                             max_tokens=8, temperature=0.0, thinking="off", use_cache=False,
                             timeout=timeout, deadline_s=timeout + 6, _no_breaker=True)
                _last_exc = None
                break
            except Exception as _e:                             # noqa: BLE001
                _last_exc = _e
                _blob = str(_e).lower()
                if _att == 0 and any(x in _blob for x in (
                        "name resolution", "temporary failure", "timed out", "timeout",
                        "connection refused", "network is unreachable", "connection reset")):
                    time.sleep(1.5)
                    continue
                break
        if _last_exc is not None:
            raise _last_exc
    except Exception as e:                                       # noqa: BLE001
        code = _classify_exception(e)
        res = {**fast, "ok": False, "code": code,
               "error": f"{type(e).__name__}: {str(e)[:180]}",
               "hint": _hint(code, task, profile)}
        # 失败不缓存太久（10s），避免设置刚改完仍被旧失败挡住
        with _PROBE_LOCK:
            _PROBE_CACHE[ck] = (now - max(0.0, PROBE_TTL_S - 10.0), res)
        return res
    res = {**fast, "ok": True, "code": "ok", "error": "", "hint": "", "probed": True}
    with _PROBE_LOCK:
        if len(_PROBE_CACHE) > 128:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[ck] = (now, res)
    return res


def check(settings: Settings, tasks: list[str] | str, *, probe: bool = False,
          timeout: int = 8, use_cache: bool = True) -> dict:
    """检查一组任务的能力。返回结构化结果；`ok=False` 时调用方应拒绝启动 AI 任务。"""
    # 测试/离线桩注入缝：假 LLM 的单元测试设置 ZJNOTE_CAP_PROBE=0 只走快查（不联网）；
    # 生产默认开启探活；不改变入口的失败/拒绝语义，仅跳过真实 chat 探活。
    if probe and str(os.environ.get("ZJNOTE_CAP_PROBE", "1")).strip().lower() in {"0", "false", "no", "off"}:
        probe = False
    if isinstance(tasks, str):
        tasks = [tasks]
    tasks = [str(t) for t in (tasks or [])]
    if not tasks:
        return {"ok": True, "code": "ok", "error": "", "hint": "",
                "tasks": [], "missing_tasks": [], "probed": False}
    results = [(_probe_one(settings, t, timeout=timeout, use_cache=use_cache) if probe
                else _fast_one(settings, t)) for t in tasks]
    bad = [r for r in results if not r.get("ok")]
    if not bad:
        return {"ok": True, "code": "ok", "error": "", "hint": "",
                "tasks": results, "missing_tasks": [], "probed": bool(probe),
                "profile": results[0].get("profile"), "model": results[0].get("model")}
    first = bad[0]
    return {"ok": False, "code": first.get("code") or "llm_unavailable",
            "error": first.get("error") or "模型不可用",
            "hint": first.get("hint") or _hint(first.get("code") or "", first.get("task") or "",
                                              first.get("profile") or ""),
            "tasks": results, "missing_tasks": [r["task"] for r in bad],
            "profile": first.get("profile") or "", "model": first.get("model") or "",
            "probed": bool(probe)}


def status(settings: Settings) -> dict:
    """设置页/弹窗横幅用：不联网，列任务可用性（不做探活，避免打开页面就打模型）。"""
    tasks = ["translate", "notes_gen", "ask", "survey_compile", "recommend", "figure_ocr"]
    rows = [_fast_one(settings, t) for t in tasks]
    return {"ok": all(r.get("ok") for r in rows),
            "tasks": rows,
            "missing_tasks": [r["task"] for r in rows if not r.get("ok")],
            "probed": False}


def as_http_error(res: dict) -> dict:
    """把 check() 结果压成前端/端点可消费的错误体（不含 Key）。"""
    return {"ok": False, "code": res.get("code") or "llm_unavailable",
            "error": res.get("error") or "模型不可用",
            "hint": res.get("hint") or "",
            "missing_tasks": list(res.get("missing_tasks") or []),
            "tasks": [{"task": r.get("task"), "label": r.get("label"),
                       "code": r.get("code"), "error": r.get("error")}
                      for r in (res.get("tasks") or []) if not r.get("ok")]}
