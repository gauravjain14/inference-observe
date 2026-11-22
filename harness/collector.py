"""Collector: merges every signal source into one live stream for the board.

Sources
  proxy    per-request lifecycle events, from the proxy's /_events WebSocket
  tap      per-step engine data, UDP datagrams from an in-process tap (io_taps)
  metrics  the engine's Prometheus endpoint, polled; used when no tap is talking
  gpu      NVML samples for the GPUs the engine runs on

Output
  ws://HOST:PORT/ws   hello, then every event (req.*, engine.step, engine.tick, gpu.tick, ...)
  <run>/collector.jsonl  the same stream, for exact replay
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web

from . import sse
from .events import FLOW_VERSION, EventSink, InFlight, now_ns

TICK_HZ = 10
RATE_WINDOW_S = 2.0
HIT_WINDOW_S = 60.0  # prefix-cache hit rate: prompts that started prefill in the last minute
TAP_FRESH_S = 2.0

# Prometheus gauges used when no tap is reporting. Values are summed across label sets
# (e.g. DP ranks), except kv usage which is averaged.
PROM = {
    "vllm": {"running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting",
             "kv_usage": "vllm:kv_cache_usage_perc", "preemptions_total": "vllm:num_preemptions_total"},
    "sglang": {"running": "sglang:num_running_reqs", "waiting": "sglang:num_queue_reqs",
               "kv_usage": "sglang:token_usage", "gen_tok_s": "sglang:gen_throughput",
               "prefix_hit_rate": "sglang:cache_hit_rate", "spec_accept_len": "sglang:spec_accept_length"},
}
AVERAGED = {"kv_usage", "prefix_hit_rate", "spec_accept_len"}
PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")
FLARE_LAUNCH_LINE = re.compile(r'^flare_graph_launches_total\{[^}]*kind="([^"]+)"[^}]*\}\s+([-+0-9.eEinfNa]+)')
FLARE_STEP_KINDS = {"prefill", "decode", "speculative", "mixed", "resume"}


def _base_url(url: str) -> str:
    """Normalize an engine base URL, tolerating a trailing /v1."""
    u = url.rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def parse_prometheus(text: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = PROM_LINE.match(line)
        if m:
            try:
                out.setdefault(m.group(1), []).append(float(m.group(3)))
            except ValueError:
                pass
    return out


def parse_flare_step_launches(text: str) -> tuple[float, float]:
    """Return (prefill_launches, decode_launches) from flare_graph_launches_total."""
    prefill = decode = 0.0
    for line in text.splitlines():
        m = FLARE_LAUNCH_LINE.match(line)
        if m and m.group(1) in FLARE_STEP_KINDS:
            try:
                v = float(m.group(2))
            except ValueError:
                continue
            if m.group(1) == "prefill":
                prefill += v
            else:
                decode += v
    return prefill, decode


class FlareMetrics:
    """Turns Flare's Prometheus gauges and cumulative counters into windowed tick metrics."""

    def __init__(self) -> None:
        self.samples: deque[tuple[float, dict[str, float]]] = deque()
        self.seq = 0

    @staticmethod
    def _val(vals: dict[str, list[float]], name: str) -> float | None:
        xs = vals.get(name)
        return sum(xs) if xs else None

    def _window_base(self, now: float, seconds: float) -> tuple[float, dict[str, float]] | None:
        if len(self.samples) < 2:
            return None
        base = self.samples[0]
        for s in self.samples:
            if now - s[0] >= seconds:
                base = s
            else:
                break
        return base

    def update(self, now: float, text: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        vals = parse_prometheus(text)
        total_pages = self._val(vals, "flare_total_kv_pages")
        free_pages = self._val(vals, "flare_free_kv_pages")
        cached_pages = self._val(vals, "flare_cached_kv_pages") or 0.0
        # Snapshot pages back retained checkpoints (reusable cache), not running requests: at idle,
        # total - free - cached equals exactly flare_snapshot_backing_pages.
        snapshot_pages = self._val(vals, "flare_snapshot_backing_pages") or 0.0
        page_tokens = self._val(vals, "flare_kv_page_tokens")
        kv_usage = None
        if total_pages and free_pages is not None:
            used = total_pages - free_pages - cached_pages - snapshot_pages
            kv_usage = max(0.0, min(1.0, used / total_pages))

        prefill_launches, decode_launches = parse_flare_step_launches(text)
        cur = {
            "prefill": self._val(vals, "flare_prefill_tokens_total") or 0.0,
            "gen": self._val(vals, "flare_generated_tokens_total") or 0.0,
            "reused": (self._val(vals, "flare_cache_reused_tokens_total") or 0.0)
                      + (self._val(vals, "flare_host_cache_reused_tokens_total") or 0.0),
            "accepted": self._val(vals, "flare_accepted_draft_tokens_total") or 0.0,
            "drafts": self._val(vals, "flare_verification_draft_tokens_total") or 0.0,
            "rounds": self._val(vals, "flare_draft_request_rounds_total") or 0.0,
            "steps": prefill_launches + decode_launches,
            "prefill_steps": prefill_launches,
            "decode_steps": decode_launches,
            "gpu_ns": self._val(vals, "flare_replay_gpu_nanoseconds_total") or 0.0,
        }
        prev = self.samples[-1][1] if self.samples else None
        # Reset history if the server restarted and counters went backwards.
        if prev and any(cur[k] < prev[k] for k in cur):
            self.samples.clear()
            prev = None
        self.samples.append((now, cur))
        while len(self.samples) > 2 and now - self.samples[0][0] > HIT_WINDOW_S + 2.0:
            self.samples.popleft()

        running = self._val(vals, "flare_active_requests")
        waiting = self._val(vals, "flare_pending_requests")

        step: dict[str, Any] | None = None
        if prev is not None:
            d_steps = int(cur["steps"] - prev["steps"])
            if d_steps > 0:
                d_prefill = int(cur["prefill"] - prev["prefill"])
                d_gen = int(cur["gen"] - prev["gen"])
                d_psteps = int(cur["prefill_steps"] - prev["prefill_steps"])
                d_dsteps = int(cur["decode_steps"] - prev["decode_steps"])
                d_gpu_ms = (cur["gpu_ns"] - prev["gpu_ns"]) / 1e6
                self.seq += d_steps
                step = {
                    "v": FLOW_VERSION,
                    "type": "engine.step",
                    "t_ns": now_ns(),
                    "src": "collector",
                    "engine": "flare",
                    "instance": "engine",
                    "source": "metrics",
                    "seq": self.seq,
                    "running": int(running) if running is not None else 0,
                    "waiting": int(waiting) if waiting is not None else 0,
                    "kv_usage": kv_usage,
                    "gen_tokens": d_gen,
                    "iter": {
                        "ctx_reqs": max(1, d_psteps) if d_prefill > 0 else 0,
                        "ctx_tokens": d_prefill,
                        "gen_reqs": int(running or 0) if (d_dsteps > 0 or d_gen > 0) else 0,
                        "gen_tokens": d_gen,
                        "elapsed_ms": round(d_gpu_ms / d_steps, 2) if d_gpu_ms > 0 else None,
                        "dummy": False,
                    },
                }

        prompt_tok_s = gen_tok_s = steps_per_s = None
        rate_base = self._window_base(now, RATE_WINDOW_S)
        if rate_base and now - rate_base[0] > 0:
            dt = now - rate_base[0]
            prompt_tok_s = round((cur["prefill"] - rate_base[1]["prefill"]) / dt, 1)
            gen_tok_s = round((cur["gen"] - rate_base[1]["gen"]) / dt, 1)
            steps_per_s = round((cur["steps"] - rate_base[1]["steps"]) / dt, 1)

        prefix_hit_rate = None
        spec = None
        hit_base = self._window_base(now, HIT_WINDOW_S)
        if hit_base:
            d_reused = cur["reused"] - hit_base[1]["reused"]
            d_prefill = cur["prefill"] - hit_base[1]["prefill"]
            if d_reused + d_prefill > 0:
                prefix_hit_rate = d_reused / (d_reused + d_prefill)
            d_at = cur["accepted"] - hit_base[1]["accepted"]
            d_dt = cur["drafts"] - hit_base[1]["drafts"]
            d_dr = cur["rounds"] - hit_base[1]["rounds"]
            if d_dt > 0 and d_dr > 0:
                spec = {"accept_rate": d_at / d_dt, "mean_accept_len": 1.0 + d_at / d_dr}

        metrics: dict[str, Any] = {
            "running": running,
            "waiting": waiting,
            "kv_usage": kv_usage,
            "preemptions_total": self._val(vals, "flare_preemptions_total"),
            "prompt_tok_s": prompt_tok_s,
            "gen_tok_s": gen_tok_s,
            "steps_per_s": steps_per_s,
            "prefix_hit_rate": prefix_hit_rate,
            "spec": spec,
            "has_spec": cur["drafts"] > 0,
        }
        geo: dict[str, Any] = {}
        if page_tokens:
            geo["page_size"] = int(page_tokens)
        if total_pages:
            geo["total_kv_pages"] = int(total_pages)
            if page_tokens:
                geo["max_total_tokens"] = int(total_pages * page_tokens)
        return metrics, geo, step


class TapProtocol(asyncio.DatagramProtocol):
    def __init__(self, collector: "Collector"):
        self.c = collector

    def datagram_received(self, data: bytes, addr: Any) -> None:
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            return
        self.c.on_tap(msg)


class Collector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.sink = EventSink(args.out / "collector.jsonl" if args.out else None, src="collector")
        self.gpu_ids = [int(x) for x in args.gpus.split(",")] if args.gpus else []
        self.hello: dict[str, Any] = {
            "v": FLOW_VERSION, "type": "hello", "src": "collector",
            "engine": args.engine, "engine_version": None, "model": args.model,
            "gpus": len(self.gpu_ids), "gpu_ids": self.gpu_ids,
            "coverage": {"requests": False, "steps": False, "kv": False, "spec": False, "gpu": False,
                         "moe": False},
            "config": {},
            "instances": {},
        }
        if args.label:
            self.hello["label"] = args.label
        self.inst_last: dict[str, dict[str, Any]] = {}
        self.inst_t: dict[str, float] = {}
        self.steps: deque[tuple[float, dict[str, Any]]] = deque()
        self.last_step: dict[str, Any] | None = None
        self.last_tap_t = 0.0
        self.preemptions_total = 0
        self.prom: dict[str, float | None] = {}
        self.active: set[str] = set()
        self.last_tick: dict[str, Any] | None = None
        self.last_gpu: dict[str, Any] | None = None
        self.notes: dict[str, dict[str, Any]] = {}
        self.moe_hist: deque = deque(maxlen=90)  # recent moe.tick, sent on connect for the expert heatmap
        self.inflight = InFlight()

    # ---- publishing -------------------------------------------------------------
    def publish(self, ev: dict[str, Any]) -> None:
        self.inflight.add(ev)
        self.sink.publish(ev)

    def set_coverage(self, key: str, on: bool = True) -> None:
        if self.hello["coverage"].get(key) != on:
            self.hello["coverage"][key] = on
            self.publish({**self.hello, "t_ns": now_ns()})

    # ---- proxy ------------------------------------------------------------------
    async def proxy_loop(self) -> None:
        url = self.args.proxy.rstrip("/") + "/_events"
        while True:
            try:
                async with ClientSession() as s, s.ws_connect(url, heartbeat=20) as ws:
                    self.set_coverage("requests")
                    async for msg in ws:
                        if msg.type != WSMsgType.TEXT:
                            continue
                        ev = json.loads(msg.data)
                        t = ev.get("type", "")
                        rid = ev.get("rid")
                        if t == "proxy.hello":
                            self.close_lost(set(ev.get("inflight") or []))
                            continue
                        if t == "req.arrive" and rid:
                            self.active.add(rid)
                        elif t in ("req.done", "req.cancel", "req.error") and rid:
                            self.active.discard(rid)
                        self.publish(ev)
            except (OSError, asyncio.TimeoutError, Exception):
                self.set_coverage("requests", False)
                await asyncio.sleep(1.0)

    def close_lost(self, serving: set[str]) -> None:
        """End requests the proxy is no longer serving (it restarted, or its event stream dropped them)."""
        for rid in sorted(self.active - serving):
            self.active.discard(rid)
            self.publish({"v": FLOW_VERSION, "type": "req.error", "t_ns": now_ns(), "src": "collector", "rid": rid,
                          "stage": "lost", "status": None,
                          "detail": "the proxy stopped serving this request without an end event; outcome unknown"})

    # ---- tap --------------------------------------------------------------------
    def match_rid(self, engine_request_id: str) -> str | None:
        for rid in self.active:
            if engine_request_id.endswith(rid) or f"-{rid}-" in engine_request_id or engine_request_id.startswith(rid):
                return rid
        m = re.match(r"^(?:chatcmpl|cmpl)-(.+)$", engine_request_id)
        return m.group(1) if m else None

    def on_tap(self, msg: dict[str, Any]) -> None:
        t = msg.get("type")
        if t in ("tap.hello", "tap.ready"):
            before = json.dumps(self.hello, sort_keys=True, default=str)
            self.hello["engine_version"] = msg.get("engine_version") or self.hello["engine_version"]
            self.hello["config"].update({k: v for k, v in (msg.get("config") or {}).items() if v is not None})
            if not self.hello["model"]:
                self.hello["model"] = self.hello["config"].get("model")
            inst = msg.get("instance", "engine")
            self.hello["instances"][inst] = {"role": inst.split("-")[0], "config": msg.get("config") or {},
                                             "url": msg.get("url")}
            if json.dumps(self.hello, sort_keys=True, default=str) != before:  # taps repeat their hello
                self.publish({**self.hello, "t_ns": now_ns()})
            return
        if t != "engine.step":
            if t == "moe.tick":
                self.set_coverage("moe")
                self.moe_hist.append(msg)
            self.publish(msg)
            return
        now = time.monotonic()
        self.last_tap_t = now
        if not self.hello["coverage"]["steps"]:
            self.set_coverage("steps")
            self.set_coverage("kv")
        if msg.get("spec") and not self.hello["coverage"]["spec"]:
            self.set_coverage("spec")
        self.preemptions_total += msg.get("preempted") or 0
        for f in msg.get("finished") or []:
            rid = self.match_rid(str(f.get("request_id", "")))
            if rid:
                f["rid"] = rid
        self.steps.append((now, msg))
        self.last_step = msg
        inst = msg.get("instance", "engine")
        self.inst_last[inst] = msg
        self.inst_t[inst] = now
        self.publish(msg)

    # ---- metrics fallback ---------------------------------------------------------
    async def _discover_flare(self, session: ClientSession, base_url: str) -> bool:
        try:
            async with session.get(base_url + "/v1/models") as r:
                if r.status != 200:
                    return False
                data = await r.json()
        except Exception:
            return False
        cards = data.get("data") or []
        if not cards or not isinstance(cards[0], dict):
            return False
        card = cards[0]
        flare_meta = card.get("flare") if isinstance(card.get("flare"), dict) else {}
        cfg: dict[str, Any] = {
            "prefix_caching": True,
            "max_model_len": card.get("max_model_len"),
            "root": card.get("root"),
            "max_concurrency": flare_meta.get("max_concurrency"),
            "prefill_chunk_size": flare_meta.get("prefill_chunk_size"),
            "default_max_tokens": flare_meta.get("default_max_tokens"),
            "vocab_size": flare_meta.get("vocab_size"),
            "input_modalities": flare_meta.get("input_modalities"),
        }
        self.hello["config"].update({k: v for k, v in cfg.items() if v is not None})
        if not self.hello["model"]:
            self.hello["model"] = card.get("id") or card.get("root")
        self.hello["instances"]["engine"] = {
            "role": "engine",
            "config": dict(self.hello["config"]),
            "url": base_url,
        }
        self.publish({**self.hello, "t_ns": now_ns()})
        return True

    async def metrics_loop(self) -> None:
        base_url = _base_url(self.args.engine_url)
        url = base_url + "/metrics"
        names = PROM.get(self.args.engine, {})
        flare = FlareMetrics() if self.args.engine == "flare" else None
        discovered = False
        async with ClientSession(timeout=ClientTimeout(total=2)) as s:
            while True:
                try:
                    if flare is not None and not discovered:
                        discovered = await self._discover_flare(s, base_url)
                    async with s.get(url) as r:
                        text = await r.text()
                    if flare is not None:
                        metrics, geo, step = flare.update(time.monotonic(), text)
                        self.prom = metrics
                        if geo and any(self.hello["config"].get(k) != v for k, v in geo.items()):
                            self.hello["config"].update(geo)
                            inst = self.hello["instances"].setdefault(
                                "engine", {"role": "engine", "config": {}, "url": base_url}
                            )
                            inst["config"] = dict(self.hello["config"])
                            self.publish({**self.hello, "t_ns": now_ns()})
                        if metrics.get("kv_usage") is not None:
                            self.set_coverage("kv")
                        if metrics.get("spec") or metrics.get("has_spec"):
                            self.set_coverage("spec")
                        if step is not None:
                            if not self.hello["coverage"]["steps"]:
                                self.set_coverage("steps")
                            self.publish(step)
                    else:
                        vals = parse_prometheus(text)
                        for key, name in names.items():
                            xs = vals.get(name)
                            self.prom[key] = None if not xs else (sum(xs) / len(xs) if key in AVERAGED else sum(xs))
                        if self.prom.get("kv_usage") is not None:
                            self.set_coverage("kv")
                except Exception:
                    pass
                await asyncio.sleep(0.2 if flare is not None else 0.5)

    # ---- gpu ----------------------------------------------------------------------
    async def gpu_loop(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            handles = [(i, pynvml.nvmlDeviceGetHandleByIndex(i)) for i in self.gpu_ids]
        except Exception as e:
            self.publish({"v": FLOW_VERSION, "type": "collector.warn", "t_ns": now_ns(), "src": "collector",
                          "detail": f"NVML unavailable: {e}"})
            return
        self.set_coverage("gpu", bool(handles))
        while True:
            gpus = []
            for i, h in handles:
                try:
                    u = pynvml.nvmlDeviceGetUtilizationRates(h)
                    m = pynvml.nvmlDeviceGetMemoryInfo(h)
                    gpus.append({
                        "i": i, "util": u.gpu, "mem_util": u.memory,
                        "mem_used_gb": round(m.used / 2**30, 2), "mem_total_gb": round(m.total / 2**30, 2),
                        "power_w": round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1),
                        "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                    })
                except Exception:
                    gpus.append({"i": i})
            self.last_gpu = {"v": FLOW_VERSION, "type": "gpu.tick", "t_ns": now_ns(), "src": "collector", "gpus": gpus}
            self.publish(self.last_gpu)
            await asyncio.sleep(1 / TICK_HZ)

    # ---- engine tick ----------------------------------------------------------------
    def window(self, seconds: float) -> list[dict[str, Any]]:
        now = time.monotonic()
        while self.steps and now - self.steps[0][0] > HIT_WINDOW_S:
            self.steps.popleft()
        return [m for t, m in self.steps if now - t <= seconds]

    async def tick_loop(self) -> None:
        while True:
            await asyncio.sleep(1 / TICK_HZ)
            tap_live = time.monotonic() - self.last_tap_t < TAP_FRESH_S
            tick: dict[str, Any] = {"v": FLOW_VERSION, "type": "engine.tick", "t_ns": now_ns(), "src": "collector",
                                    "engine": self.args.engine, "source": "tap" if tap_live else "metrics"}
            if tap_live and self.last_step:
                recent = self.window(RATE_WINDOW_S)
                hits = self.window(HIT_WINDOW_S)
                now = time.monotonic()
                fresh = {k: m for k, m in self.inst_last.items() if now - self.inst_t.get(k, 0) < 5.0}
                kvs = [m.get("kv_usage") for m in self.inst_last.values() if m.get("kv_usage") is not None]
                s = {"running": sum(m.get("running") or 0 for m in fresh.values()),
                     "waiting": sum(m.get("waiting") or 0 for m in fresh.values()),
                     "kv_usage": sum(kvs) / len(kvs) if kvs else None}
                instances = {}
                for name, last in self.inst_last.items():
                    mine = [m for m in recent if m.get("instance", "engine") == name]
                    live = name in fresh
                    instances[name] = {
                        "role": name.split("-")[0],
                        "running": last.get("running") if live else 0,
                        "waiting": last.get("waiting") if live else 0,
                        "kv_usage": last.get("kv_usage"),
                        "steps_per_s": round(len(mine) / RATE_WINDOW_S, 1),
                        "gen_tok_s": round(sum(m.get("gen_tokens") or 0 for m in mine) / RATE_WINDOW_S, 1),
                        "prompt_tok_s": round(sum((m.get("iter") or {}).get("ctx_tokens") or 0 for m in mine) / RATE_WINDOW_S, 1),
                    }
                tick["instances"] = instances
                gen = sum(m.get("gen_tokens") or 0 for m in recent)
                ctx = sum((m.get("iter") or {}).get("ctx_tokens") or 0 for m in recent)
                q = sum((m.get("prefix") or {}).get("queries", 0) for m in hits)
                h = sum((m.get("prefix") or {}).get("hits", 0) for m in hits)
                dt = sum((m.get("spec") or {}).get("draft_tokens", 0) for m in hits)
                at = sum((m.get("spec") or {}).get("accepted_tokens", 0) for m in hits)
                dr = sum((m.get("spec") or {}).get("drafts", 0) for m in hits)
                tick.update(
                    running=s.get("running"), waiting=s.get("waiting"), kv_usage=s.get("kv_usage"),
                    prefix_hit_rate=(h / q) if q else None,
                    prompt_tok_s=round(ctx / RATE_WINDOW_S, 1), gen_tok_s=round(gen / RATE_WINDOW_S, 1),
                    steps_per_s=round(len(recent) / RATE_WINDOW_S, 1),
                    preemptions_total=self.preemptions_total,
                    spec={"accept_rate": at / dt, "mean_accept_len": 1 + at / dr} if dt and dr else None,
                )
            else:
                p = self.prom
                spec = p.get("spec")
                if spec is None and p.get("spec_accept_len"):
                    spec = {"accept_rate": None, "mean_accept_len": p["spec_accept_len"]}
                tick.update(
                    running=p.get("running"), waiting=p.get("waiting"), kv_usage=p.get("kv_usage"),
                    prefix_hit_rate=p.get("prefix_hit_rate"), prompt_tok_s=p.get("prompt_tok_s"),
                    gen_tok_s=p.get("gen_tok_s"), steps_per_s=p.get("steps_per_s"),
                    preemptions_total=p.get("preemptions_total"), spec=spec,
                )
                if self.args.engine == "flare" and p:
                    tick["instances"] = {
                        "engine": {
                            "role": "engine",
                            "running": p.get("running"),
                            "waiting": p.get("waiting"),
                            "kv_usage": p.get("kv_usage"),
                            "steps_per_s": p.get("steps_per_s"),
                            "gen_tok_s": p.get("gen_tok_s"),
                            "prompt_tok_s": p.get("prompt_tok_s"),
                        }
                    }
            tick["active_requests"] = len(self.active)
            self.last_tick = tick
            self.publish(tick)

    # ---- board websocket ----------------------------------------------------------------
    async def ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=0)
        await ws.prepare(request)
        await ws.send_str(json.dumps({**self.hello, "t_ns": now_ns()}, default=str))
        backlog = ([ev for ev in (self.last_tick, self.last_gpu) if ev] + list(self.moe_hist) + list(self.notes.values())
                   + self.inflight.backlog())
        if backlog:
            await ws.send_str(json.dumps(backlog, default=str))
        q = self.sink.subscribe(maxsize=50_000)

        async def pump() -> None:
            while True:
                batch = [await q.get()]
                while not q.empty() and len(batch) < 500:
                    batch.append(q.get_nowait())
                # One frame per batch keeps per-message overhead low at thousands of events/s.
                await ws.send_str(json.dumps(batch, separators=(",", ":"), default=str))

        sender = asyncio.create_task(pump())
        try:
            async for msg in ws:
                if msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        finally:
            sender.cancel()
            self.sink.unsubscribe(q)
        return ws

    async def note(self, request: web.Request) -> web.Response:
        """Advisor/experiment notes, shown in the board's Field notes panel.

        Body: {id?, agent, title, body, predicted?, measured?, region?, status?}
        Re-posting the same id updates that note (e.g. when a measurement lands).
        """
        body = await request.json()
        ev = {"v": FLOW_VERSION, "type": "advisor.note", "t_ns": now_ns(), "src": body.get("agent", "advisor"),
              "id": body.get("id") or f"note-{now_ns()}", **{k: v for k, v in body.items() if k != "id"}}
        self.notes[ev["id"]] = ev
        if self.args.notes:
            with open(self.args.notes, "a") as f:
                f.write(json.dumps(ev, default=str) + "\n")
        self.publish(ev)
        return web.json_response({"ok": True, "id": ev["id"]})

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"hello": self.hello, "last_tick": self.last_tick, "dropped": self.sink.dropped,
                                  "active": len(self.active)}, dumps=lambda o: json.dumps(o, default=str))

    async def start(self, app: web.Application) -> None:
        if self.args.notes and self.args.notes.exists():
            for line in self.args.notes.read_text().splitlines():
                try:
                    ev = json.loads(line)
                    self.notes[ev["id"]] = ev
                except (json.JSONDecodeError, KeyError):
                    pass
        loop = asyncio.get_running_loop()
        for attempt in range(30):  # a collector that is still shutting down may hold the port briefly
            try:
                await loop.create_datagram_endpoint(lambda: TapProtocol(self), local_addr=("127.0.0.1", self.args.tap_port))
                break
            except OSError:
                if attempt == 29:
                    raise
                await asyncio.sleep(0.5)
        self.publish({**self.hello, "t_ns": now_ns()})
        for coro in (self.proxy_loop(), self.metrics_loop(), self.gpu_loop(), self.tick_loop()):
            asyncio.create_task(coro)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge proxy, engine tap, metrics and GPU signals into one stream")
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang", "flare"])
    ap.add_argument("--engine-url", default="http://127.0.0.1:18100")
    ap.add_argument("--proxy", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices the engine uses")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18200)
    ap.add_argument("--tap-port", type=int, default=18201)
    ap.add_argument("--out", type=Path, help="run directory for collector.jsonl")
    ap.add_argument("--label", help="caption on the board's plate, e.g. the traffic source")
    ap.add_argument("--notes", type=Path, help="notes log shared across runs (loaded at start, appended on post)")
    args = ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    sse.install_uvloop()
    c = Collector(args)
    app = web.Application()
    app.on_startup.append(c.start)
    app.router.add_get("/ws", c.ws_handler)
    app.router.add_get("/health", c.health)
    app.router.add_post("/note", c.note)
    web.run_app(app, host=args.host, port=args.port, print=None, shutdown_timeout=2.0)  # boards reconnect


if __name__ == "__main__":
    main()
