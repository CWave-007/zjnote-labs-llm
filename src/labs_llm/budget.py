"""用量守卫：日/月 **token** 上限 + 超限降级（v1.24.0，R23-D）。

## 为什么从"美元"改成"token"

旧实现按美元预算（`daily_usd` / `monthly_usd`），金额是**本地用 token × 价目表**算出来的，
不是供应商账单。用户把任务路由切到**公司内部 MaaS（免费、只限流）**后，价目全 0 →
顶部永远显示 `$0.000`，完全看不出用掉多少额度。用户决策：
**顶栏只显示 token，金额口径从产品面移除**。

## 口径

- **token 是唯一原始事实**：来自供应商 API 响应的 `usage`（`prompt_tokens` /
  `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` / `completion_tokens`）。
- 预算按 **token 合计**（输入 + 输出）判；`0` 表示不限制。
- 历史行里的 `llm_calls.cost_usd` 列保留（SQLite 不宜轻动 schema），但**不再读也不再写有意义的值**。
"""
from __future__ import annotations

import sqlite3
import time

from labs_core.config import Settings


class BudgetExceeded(RuntimeError):
    """token 预算不足（类名保留，调用方不必改）。"""

    def __init__(self, reason: str, used_today: int = 0, used_month: int = 0):
        super().__init__(reason)
        self.reason = reason
        self.used_today = used_today
        self.used_month = used_month
        # 兼容旧字段名（外部若有引用不至于直接炸）
        self.spent_today = used_today
        self.spent_month = used_month


def _row_since(conn: sqlite3.Connection, since: str) -> tuple[int, int, int]:
    """(tokens_in, tokens_out, calls) since 某个日期前缀。

    第四十七轮 F-02：熔断跳过的那一行**不计入调用次数**（tokens 本来就是 0）。
    理由：`today_calls` 的语义是"今天真的调用了几次上游"；把"被熔断跳过"也算进去，
    设置页/成本页的调用数会虚高，而用户真正想知道的是"打了几次上游、被挡了几次"。
    """
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0),"
            " SUM(CASE WHEN COALESCE(error,'') LIKE 'breaker:%' THEN 0 ELSE 1 END)"
            " FROM llm_calls WHERE at >= ?", (since,)).fetchone()
        return int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
    except sqlite3.OperationalError:
        # v1.53.6：只读/全新库尚无 llm_calls 表时，设置页用量按 0 计，不让 /api/v1/settings 500。
        return 0, 0, 0


def used(conn: sqlite3.Connection) -> dict:
    """今日 / 本月 token 用量。"""
    today = time.strftime("%Y-%m-%d")
    month = time.strftime("%Y-%m")
    ti_d, to_d, n_d = _row_since(conn, today)
    ti_m, to_m, n_m = _row_since(conn, month)
    return {
        "today_in": ti_d, "today_out": to_d, "today_tokens": ti_d + to_d, "today_calls": n_d,
        "month_in": ti_m, "month_out": to_m, "month_tokens": ti_m + to_m, "month_calls": n_m,
    }


def check(settings: Settings, conn: sqlite3.Connection) -> dict:
    """返回 {ok, reason, used_today, used_month, daily_cap, monthly_cap, mode}（单位 token）。"""
    b = settings.budget or {}
    # 兼容旧配置键：若用户配置里还是 daily_usd/monthly_usd，按"1 美元 ≈ 1e6 token"折算上限，
    # 保证升级后**不会突然失去保护**（返回里用 migrated_from 标明）。
    daily = int(b.get("daily_tokens") or 0)
    monthly = int(b.get("monthly_tokens") or 0)
    migrated_from = ""
    if not daily and b.get("daily_usd"):
        daily = int(float(b["daily_usd"]) * 1_000_000)
        migrated_from = "daily_usd"
    if not monthly and b.get("monthly_usd"):
        monthly = int(float(b["monthly_usd"]) * 1_000_000)
        migrated_from = "monthly_usd" if not migrated_from else migrated_from + "+monthly_usd"
    mode = b.get("on_exceed", "degrade")
    u = used(conn)
    reason = ""
    if daily and u["today_tokens"] >= daily:
        reason = f"已达当日 token 上限 {daily:,}（今日已用 {u['today_tokens']:,}）"
    elif monthly and u["month_tokens"] >= monthly:
        reason = f"已达当月 token 上限 {monthly:,}（本月已用 {u['month_tokens']:,}）"
    return {
        "ok": not reason, "reason": reason, "mode": mode,
        "used_today": u["today_tokens"], "used_month": u["month_tokens"],
        "today_in": u["today_in"], "today_out": u["today_out"],
        "month_in": u["month_in"], "month_out": u["month_out"],
        "daily_cap": daily, "monthly_cap": monthly,
        "migrated_from": migrated_from,
    }


def require(settings: Settings, conn: sqlite3.Connection) -> None:
    """预算不足时抛 BudgetExceeded（调用方负责降级：编译走骨架、翻译跳过、推荐只重排）。"""
    r = check(settings, conn)
    if not r["ok"]:
        raise BudgetExceeded(r["reason"], r["used_today"], r["used_month"])


def record(conn: sqlite3.Connection, *, task: str, profile: str, model: str, cached: bool,
           ok: bool, latency_ms: int, tokens_in: int, tokens_out: int,
           error: str | None = None) -> None:
    """记一次调用（**只记 token，不记金额**）。"""
    conn.execute(
        "INSERT INTO llm_calls(task, profile, model, cached, ok, latency_ms, tokens_in,"
        " tokens_out, cost_usd, at, error) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (task, profile, model, 1 if cached else 0, 1 if ok else 0, latency_ms,
         tokens_in, tokens_out, 0.0, time.strftime("%Y-%m-%dT%H:%M:%S"), error),
    )
    conn.commit()


def report(conn: sqlite3.Connection, *, days: int = 30) -> dict:
    """按任务聚合的 **token** 用量报表（原美元成本口径已删除）。"""
    since = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
    rows = conn.execute(
        "SELECT task, COUNT(*) n, SUM(cached) c, SUM(tokens_in) ti, SUM(tokens_out) to_,"
        " AVG(latency_ms) lat FROM llm_calls WHERE at >= ? GROUP BY task"
        " ORDER BY (SUM(tokens_in)+SUM(tokens_out)) DESC", (since,)).fetchall()
    tot = conn.execute(
        "SELECT COUNT(*), SUM(cached), SUM(tokens_in), SUM(tokens_out)"
        " FROM llm_calls WHERE at >= ?", (since,)).fetchone()
    tin, tout = int(tot[2] or 0), int(tot[3] or 0)
    return {
        "since": since,
        "calls": int(tot[0] or 0), "cached": int(tot[1] or 0),
        "tokens_in": tin, "tokens_out": tout, "tokens_total": tin + tout,
        "by_task": [{
            "task": r["task"], "calls": r["n"], "cached": r["c"] or 0,
            "tokens_in": r["ti"] or 0, "tokens_out": r["to_"] or 0,
            "tokens_total": int(r["ti"] or 0) + int(r["to_"] or 0),
            "avg_latency_ms": int(r["lat"] or 0),
        } for r in rows],
    }
