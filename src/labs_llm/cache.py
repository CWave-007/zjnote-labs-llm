"""内容寻址的 LLM 长期缓存（用户可手动删除）。

键 = sha256(task | profile | model | prompt_version | 归一化参数 | 载荷哈希)
  - 归一化参数含 temperature/max_tokens/thinking/response_format
  - 载荷 = messages（含图片时纳图片字节哈希）
任何一项变化 → 新条目；因此"换 provider 做 A/B 对比"天然各自留档。

值：小响应内联进 SQLite（`inline:<json>`），大的落 data/cache/blobs/<xx>/<key>.json。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path

from labs_core.config import Settings

INLINE_LIMIT = 256 * 1024


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def make_key(*, task: str, profile: str, model: str, prompt_version: str,
             params: dict, payload) -> str:
    h = hashlib.sha256()
    h.update(_canon({"task": task, "profile": profile, "model": model,
                     "pv": prompt_version, "params": params}).encode())
    h.update(b"\x00")
    h.update(_canon(payload).encode())
    return h.hexdigest()


class Cache:
    def __init__(self, settings: Settings, conn: sqlite3.Connection):
        self.s = settings
        self.conn = conn

    # -- 读 ---------------------------------------------------------------
    def get(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM llm_cache WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        ref = row["ref"] or ""
        payload = None
        if ref.startswith("inline:"):
            try:
                payload = json.loads(ref[len("inline:"):])
            except Exception:
                payload = None
        elif ref.startswith("blob:"):
            p = self.s.cache_dir / ref[len("blob:"):]
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                payload = None
        if payload is None:          # 缓存文件丢了 → 当作未命中，并清掉坏条目
            self.conn.execute("DELETE FROM llm_cache WHERE key=?", (key,))
            self.conn.commit()
            return None
        self.conn.execute(
            "UPDATE llm_cache SET hits=hits+1, last_hit_at=? WHERE key=?",
            (time.strftime("%Y-%m-%dT%H:%M:%S"), key))
        self.conn.commit()
        # `_cached`/`_key` 是**缓存层的既有契约**（`Cache.get()` 的调用方与测试都依赖它），
        # 所以保留；真正要修的是"它们被原样塞进 `Result.raw`"—— 那一步在 client.chat 里清理（F-16）。
        payload["_cached"] = True
        payload["_key"] = key
        return payload

    # -- 写 ---------------------------------------------------------------
    def put(self, key: str, *, task: str, profile: str, model: str, prompt_version: str,
            payload: dict, tokens_in: int = 0, tokens_out: int = 0,
            meta: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False)
        nbytes = len(body.encode())
        if nbytes <= INLINE_LIMIT:
            ref = "inline:" + body
            p = None
        else:
            rel = Path("blobs") / key[:2] / f"{key}.json"
            p = self.s.cache_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
            ref = "blob:" + rel.as_posix()
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.conn.execute(
            "INSERT OR REPLACE INTO llm_cache(key, task, profile, model, prompt_version, ref, bytes,"
            " tokens_in, tokens_out, hits, pinned, meta_json, created_at, last_hit_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,COALESCE((SELECT hits FROM llm_cache WHERE key=?),0),"
            " COALESCE((SELECT pinned FROM llm_cache WHERE key=?),0),?,?,?)",
            (key, task, profile, model, prompt_version, ref, nbytes, tokens_in, tokens_out,
             key, key, json.dumps(meta or {}, ensure_ascii=False), now, now))
        self.conn.commit()

    # -- 管理 -------------------------------------------------------------
    def stats(self) -> dict:
        """缓存统计（v1.24.0，R23-D：**金额口径已删除**，改为"省下的 token"）。"""
        rows = self.conn.execute(
            "SELECT task, COUNT(*) n, SUM(bytes) b, SUM(hits) h, SUM(tokens_in) ti,"
            " SUM(tokens_out) to_ FROM llm_cache GROUP BY task ORDER BY b DESC").fetchall()
        total = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(bytes),0), COALESCE(SUM(hits),0),"
            " COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0) FROM llm_cache").fetchone()
        return {
            "entries": total[0], "bytes": total[1], "hits": total[2],
            "tokens_in": total[3], "tokens_out": total[4],
            "tokens_total": int(total[3] or 0) + int(total[4] or 0),
            "by_task": [{"task": r["task"], "entries": r["n"], "bytes": r["b"], "hits": r["h"],
                         "tokens_in": r["ti"], "tokens_out": r["to_"]} for r in rows],
        }

    def ls(self, *, task: str | None = None, limit: int = 100) -> list[dict]:
        q = ("SELECT key, task, profile, model, bytes, tokens_in, tokens_out, hits, pinned,"
             " created_at, last_hit_at, meta_json FROM llm_cache")
        args: list = []
        if task:
            q += " WHERE task=?"
            args.append(task)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(q, args).fetchall()]

    def rm(self, key: str) -> bool:
        row = self.conn.execute("SELECT ref FROM llm_cache WHERE key=?", (key,)).fetchone()
        if not row:
            return False
        self._drop_blob(row["ref"])
        self.conn.execute("DELETE FROM llm_cache WHERE key=?", (key,))
        self.conn.commit()
        return True

    def purge(self, *, task: str | None = None, profile: str | None = None,
              older_than_days: int | None = None, include_pinned: bool = False) -> int:
        where, args = [], []
        if task:
            where.append("task=?"); args.append(task)
        if profile:
            where.append("profile=?"); args.append(profile)
        if older_than_days is not None:
            cut = time.strftime("%Y-%m-%d", time.localtime(time.time() - older_than_days * 86400))
            where.append("created_at < ?"); args.append(cut)
        if not include_pinned:
            where.append("pinned=0")
        sql = "SELECT key, ref FROM llm_cache" + (" WHERE " + " AND ".join(where) if where else "")
        rows = self.conn.execute(sql, args).fetchall()
        for r in rows:
            self._drop_blob(r["ref"])
        if rows:
            self.conn.executemany("DELETE FROM llm_cache WHERE key=?", [(r["key"],) for r in rows])
            self.conn.commit()
        return len(rows)

    def pin(self, key: str, pinned: bool = True) -> bool:
        cur = self.conn.execute("UPDATE llm_cache SET pinned=? WHERE key=?", (1 if pinned else 0, key))
        self.conn.commit()
        return cur.rowcount > 0

    def _drop_blob(self, ref: str | None) -> None:
        if ref and ref.startswith("blob:"):
            p = self.s.cache_dir / ref[len("blob:"):]
            try:
                p.unlink()
            except OSError:
                pass

    # -- 导出（可复现 / 迁移）---------------------------------------------
    def export(self, out_path: Path) -> int:
        rows = self.conn.execute("SELECT * FROM llm_cache").fetchall()
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                d = dict(r)
                ref = d.get("ref") or ""
                if ref.startswith("blob:"):
                    try:
                        d["payload"] = (self.s.cache_dir / ref[len("blob:"):]).read_text(encoding="utf-8")
                    except OSError:
                        d["payload"] = None
                else:
                    d["payload"] = ref[len("inline:"):] if ref.startswith("inline:") else None
                d.pop("ref", None)
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return len(rows)


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def clear_all_blobs(settings: Settings) -> None:
    if settings.blobs_dir.exists():
        shutil.rmtree(settings.blobs_dir, ignore_errors=True)
    settings.blobs_dir.mkdir(parents=True, exist_ok=True)
