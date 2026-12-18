"""provider 解析与健康检查（软绑定的基石）。

一个 provider = base_url + 密钥引用 + 模型能力表 + 价格表。
`enabled` 只影响默认可用性，不会删除配置 —— 南湖 MaaS 额度恢复后改一行即可回来。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from labs_core.config import Settings, mask_key, resolve_secret


class ProviderError(RuntimeError):
    pass


def profile_names(settings: Settings) -> list[str]:
    return sorted(settings.providers.keys())


def resolve(settings: Settings, profile: str) -> dict:
    """返回补全后的 provider 描述（含解析出的密钥，调用方不得落盘/落日志）。"""
    p = settings.provider(profile)
    if not p:
        raise ProviderError(f"未知 provider: {profile}（可用: {profile_names(settings)}）")
    if not p.get("enabled", True):
        raise ProviderError(f"provider 已禁用: {profile}（{p.get('label','')}）")
    base = (p.get("base_url") or "").rstrip("/")
    if not base:
        raise ProviderError(f"provider 缺 base_url: {profile}")
    key = resolve_secret(p.get("api_key_ref"))
    if not key:
        raise ProviderError(
            f"provider {profile} 缺少密钥：api_key_ref={p.get('api_key_ref')} 未解析到值")
    out = dict(p)
    out["base_url"] = base
    out["api_key"] = key
    out["models"] = p.get("models") or {}
    # v1.24.0（R23-D）：金额口径移除，provider 视图不再暴露 pricing
    return out


def model_names(settings: Settings, profile: str) -> list[str]:
    """该 provider 声明了哪些模型（`models` 是 dict 或 list 都支持）。

    F-17 的根因之一：`list` 形态下旧代码直接 `{}` 了事，于是"能力未知"与"没有能力"
    无法区分（`json_mode` 永不降级、`max_tokens` 恒走兜底）。这个函数让调用方
    至少能拿到模型名；能力判断仍走 `model_caps`（未知即 `{}`，由调用方按"未知"处理）。
    """
    models = settings.provider(profile).get("models")
    if isinstance(models, dict):
        return [str(k) for k in models]
    if isinstance(models, (list, tuple)):
        return [str(x).strip() for x in models if str(x).strip()]
    return []


def model_caps(settings: Settings, profile: str, model: str) -> dict:
    """取某模型的元能力（是否支持 vision/json/上下文长度…）。

    兼容两种配置形态：`models` 既是 **dict**（默认配置：{模型名: {caps}}），
    也可能是 **list**（用户在设置页填的 "deepseek-flash, deepseek-v4-pro"）。
    历史 bug：list 形态下 `.get(model)` 抛 `AttributeError: 'list' object has no attribute 'get'`，
    导致**所有 LLM 调用失败**（翻译整篇不出译文、失败块被静默记成 failed）。
    """
    models = settings.provider(profile).get("models")
    if isinstance(models, dict):
        return dict(models.get(model) or {})
    return {}


def _http_json(url: str, key: str, timeout: float = 20, payload: dict | None = None) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Authorization", "Bearer " + key)
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        return e.code, body
    except Exception as e:  # 网络层
        return 0, f"{type(e).__name__}: {e}"


def check(settings: Settings, profile: str, *, probe_chat: bool = False) -> dict:
    """健康检查：/models 列表 + （可选）一次最小 chat。

    结果写回 provider_state 表，供 UI 与 CLI 展示；返回结构化 dict。
    """
    from labs_core import store

    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    result = {"profile": profile, "at": ts, "health": "unknown", "models": [], "detail": ""}
    try:
        p = resolve(settings, profile)
    except ProviderError as e:
        result.update(health="disabled" if "禁用" in str(e) else "no_key", detail=str(e))
    else:
        status, body = _http_json(p["base_url"] + "/models", p["api_key"])
        if status == 200 and isinstance(body, dict):
            ids = [m.get("id") for m in body.get("data", []) if m.get("id")]
            result.update(health="ok", models=ids, detail=f"{len(ids)} 个模型")
            if probe_chat and ids:
                model = _first_model(settings, profile, ids)
                st, bd = _http_json(
                    p["base_url"] + "/chat/completions", p["api_key"], timeout=60,
                    payload={"model": model, "messages": [{"role": "user", "content": "ping"}],
                             "max_tokens": 4})
                ok = st == 200 and isinstance(bd, dict) and bd.get("choices")
                result["chat"] = {"model": model, "ok": ok, "status": st,
                                  "detail": "" if ok else str(bd)[:200]}
                if not ok:
                    result["health"] = "chat_error"
        elif status in (401, 403):
            result.update(health="auth_error", detail=f"HTTP {status}: {str(body)[:200]}")
        elif status == 0:
            result.update(health="unreachable", detail=str(body)[:200])
        else:
            result.update(health="http_error", detail=f"HTTP {status}: {str(body)[:200]}")

    try:
        conn = store.connect(settings)
        conn.execute(
            "INSERT OR REPLACE INTO provider_state(profile, models_json, health, last_check, detail) "
            "VALUES(?,?,?,?,?)",
            (profile, json.dumps(result.get("models") or [], ensure_ascii=False),
             result["health"], ts, result.get("detail", "")),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass
    return result



def declared_models(settings: Settings, profile: str) -> list[str]:
    """配置里声明的模型名（`models` 既可能是 dict 也可能是 list，两种都要吃）。

    历史 bug（2026-11-03 实测）：设置页把 `models` 存成 list（"deepseek-flash, deepseek-v4-pro"），
    而 `/api/v1/providers` 里写的是 `(p.get("models") or {}).keys()` → **整个接口 500**，
    问答页的"来源/模型/思考"选择器因此永远空着（用户视角：换了模型看不到、也切不了）。
    """
    m = settings.provider(profile).get("models")
    if isinstance(m, dict):
        return list(m.keys())
    if isinstance(m, (list, tuple)):
        return [str(x) for x in m if str(x).strip()]
    return []

def _first_model(settings: Settings, profile: str, live_ids: list[str]) -> str:
    """优先用配置里声明且上游确实存在的模型；否则用上游第一个。"""
    declared = declared_models(settings, profile)
    for m in declared:
        if m in live_ids:
            return m
    return declared[0] if declared else live_ids[0]


def list_profiles(settings: Settings) -> list[dict]:
    out = []
    for name in profile_names(settings):
        p = settings.provider(name)
        key = resolve_secret(p.get("api_key_ref"))
        out.append({
            "profile": name,
            "label": p.get("label", name),
            "base_url": p.get("base_url", ""),
            "enabled": bool(p.get("enabled", True)),
            "has_key": bool(key),
            "key_masked": mask_key(key),
            "models": sorted(declared_models(settings, name)),

        })
    return out


def models_from_payload(data: dict) -> tuple[list[str], dict]:
    """从 OpenAI 兼容的 `/models` 响应里取模型 id 与能力（v1.14.0，P1-3）。

    放在这个轻量模块里（而不是 `api/app.py`）：门禁与单测都需要它，
    但导入 `app` 会连带创建 FastAPI 实例、连库，代价大且容易互相干扰。
    """
    items = [m for m in ((data or {}).get("data") or []) if isinstance(m, dict)]
    ids = [str(m.get("id") or "").strip() for m in items]
    ids = [x for x in ids if x]
    caps: dict = {}
    for m in items:
        mid = str(m.get("id") or "").strip()
        if not mid:
            continue
        caps[mid] = {
            "context": m.get("context_length") or m.get("context_window"),
            "vision": bool(m.get("vision") or m.get("supports_vision")),
            "inferred": not any(k in m for k in ("context_length", "context_window",
                                                 "vision", "supports_vision")),
        }
    return ids, caps
