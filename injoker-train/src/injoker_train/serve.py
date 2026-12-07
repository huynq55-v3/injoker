"""Localhost HTTP inference server bridging Dota 2 Lua bot scripts with the Invoker Decision Transformer."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

from injoker_train.live_policy import InvokerPolicyRunner


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _format_hud_line(
    obs: dict[str, Any], result: dict[str, Any], latency_ms: float
) -> str:
    inv = obs.get("invoker") or {}
    t = float(obs.get("game_time_sec", 0.0) or 0.0)
    sign = "-" if t < 0 else ""
    at = abs(t)
    mm, ss = int(at // 60), int(at % 60)
    hp = int(inv.get("hp", 0) or 0)
    max_hp = int(inv.get("max_hp", 1) or 1)
    mp = int(inv.get("mana", 0) or 0)
    lvl = int(inv.get("level", 1) or 1)
    gold = int(inv.get("gold", 0) or 0)
    phrase = result.get("phrase") or []
    assist = result.get("assist")
    assist_tag = f" [ASSIST:{assist}]" if assist else ""
    return (
        f"[TICK {result['step']:05d}] {sign}{mm:02d}:{ss:02d} L{lvl} "
        f"HP={hp}/{max_hp} MP={mp} G={gold}{assist_tag} | "
        f"phrase={phrase} ({latency_ms:.1f}ms)"
    )


def _is_interesting_phrase(phrase: list[str]) -> bool:
    for tok in phrase:
        if (
            tok.startswith("Wait")
            or tok.startswith("Move")
            or tok.startswith("Polar")
            or tok.startswith("Minimap")
        ):
            continue
        return True
    return False


def create_server(
    runner: InvokerPolicyRunner,
    host: str = "127.0.0.1",
    port: int = 8765,
    checkpoint_name: str = "model.pt",
    log_every: int = 5,
    quiet: bool = False,
    dump_path: str | None = None,
) -> ThreadingHTTPServer:
    """Instantiates the multi-threaded HTTP server around a shared thread-locked runner."""
    lock = threading.Lock()
    dump_fh = open(dump_path, "a", encoding="utf-8") if dump_path else None
    params_count = runner.model.count_parameters()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "checkpoint": checkpoint_name,
                        "ckpt_step": runner.ckpt_step,
                        "params": params_count,
                        "device": str(runner.device),
                        "tick_count": runner.tick_count,
                        "pregame_walk": runner.macro_assist,
                        "causal_debias": runner.causal_debias,
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(n).decode("utf-8", errors="replace") if n > 0 else "{}"

            if self.path == "/reset":
                with lock:
                    runner.reset()
                if not quiet:
                    print("[RESET] Episode history cleared.", flush=True)
                self._send_json(200, {"ok": True})
                return

            if self.path == "/tick":
                try:
                    obs = json.loads(body)
                except json.JSONDecodeError as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return

                t0 = time.perf_counter()
                with lock:
                    result = runner.step(obs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                result["latency_ms"] = round(latency_ms, 2)
                if dump_fh is not None:
                    with lock:
                        dump_fh.write(json.dumps({"obs": obs, "result": result}, separators=(",", ":")) + "\n")
                        dump_fh.flush()

                if not quiet:
                    phrase = result.get("phrase") or []
                    if _is_interesting_phrase(phrase) or (
                        log_every > 0 and result["step"] % log_every == 0
                    ):
                        print(_format_hud_line(obs, result, latency_ms), flush=True)

                self._send_json(200, result)
                return

            self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return _ReusableThreadingHTTPServer((host, port), Handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve an Invoker Decision Transformer checkpoint over HTTP")
    p.add_argument("--checkpoint", type=str, default="checkpoint5000.pt", help="Path to .pt checkpoint")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--rtg", type=float, default=20.0, help="Target Return-to-Go (higher = more aggressive)")
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy argmax, >0 = sampling")
    p.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling cutoff. Keep 1.0: each 0.15s tick is mostly Wait (often >90%%), so "
        "top-p<1 cuts every action and the bot freezes (e.g. stood in fountain after respawn).",
    )
    p.add_argument("--wait-bias", type=float, default=0.0, help="Logit bias applied to Wait tokens at pos=0")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument(
        "--dump-obs",
        type=str,
        default=None,
        help="Append every raw Lua observation + model result as JSON lines to this file",
    )
    p.add_argument("--log-every", type=int, default=5, help="Heartbeat HUD log cadence in ticks")
    p.add_argument("--no-buy", action="store_true", help="Disable model BuyItem actions")
    p.add_argument("--no-upgrade", action="store_true", help="Disable model UpgradeAbility actions")
    p.add_argument(
        "--pure-model",
        action="store_true",
        help="Disable pre-game walk to mid (run pure neural network from t=-90s)",
    )
    p.add_argument(
        "--no-causal-debias",
        action="store_true",
        help="Disable 4-angle facing marginalization and K=1 action-echo breaking",
    )
    p.add_argument(
        "--debias-angles",
        type=int,
        default=4,
        help="Number of evenly-spaced fake facing angles for causal debiasing (default: 4); 0 = keep the real facing",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[SERVE] Loading {ckpt_path} ...", flush=True)
    runner = InvokerPolicyRunner.from_checkpoint(
        ckpt_path,
        device=args.device,
        default_rtg=args.rtg,
        temperature=args.temperature,
        top_p=args.top_p,
        wait_bias=args.wait_bias,
        allow_buy=not args.no_buy,
        allow_upgrade=not args.no_upgrade,
        macro_assist=not args.pure_model,
        causal_debias=not args.no_causal_debias,
        debias_angles=args.debias_angles,
    )
    server = create_server(
        runner,
        host=args.host,
        port=args.port,
        checkpoint_name=ckpt_path.name,
        log_every=args.log_every,
        dump_path=args.dump_obs,
    )
    print(
        f"[SERVE] Ready on http://{args.host}:{args.port} | "
        f"device={runner.device} ckpt_step={runner.ckpt_step} "
        f"params={runner.model.count_parameters():,} ctx={runner.cfg.context_len} "
        f"rtg={args.rtg:+.1f} temp={args.temperature:.2f} wait_bias={args.wait_bias:+.2f} "
        f"pregame_walk={runner.macro_assist} causal_debias={runner.causal_debias}(ang={runner.debias_angles})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVE] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
