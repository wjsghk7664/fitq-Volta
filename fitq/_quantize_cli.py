# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CLI argument parser and pure model-geometry helpers for ``fitq.quantize``."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from fitq.plan import add_targeting_arguments
from fitq.text import ingest as text_ingest

MAX_AUTO_MOE_COVERAGE_ROWS = 2048


def _auto_moe_coverage_rows(model_dir: Path, seq_len: int, base_rows: int) -> int:
    """Auto-size extra MoE coverage pool rows from the model's ``(E, top_k, d_in)`` in ``config.json``."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return base_rows
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base_rows
    cfgs = [raw]
    for sub in ("text_config", "llm_config", "language_config"):
        if isinstance(raw.get(sub), dict):
            cfgs.insert(0, raw[sub])

    def _pick(keys: tuple[str, ...]) -> int | None:
        for c in cfgs:
            for k in keys:
                v = c.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    return int(v)
        return None

    n_exp = _pick(("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"))
    if n_exp is None or n_exp <= 1:
        return base_rows
    top_k = _pick(("num_experts_per_tok", "num_selected_experts", "top_k", "router_top_k")) or 2
    d_in = _pick(("hidden_size", "d_model", "n_embd")) or 2048
    cover_n = 2 * d_in
    # 4x skew factor over uniform routing so cold-tail experts reach N >= 2 * d_in; per-layer capture stops early once full
    need = int(math.ceil(4.0 * float(n_exp) * float(cover_n) / float(max(1, top_k * int(seq_len)))))
    return min(MAX_AUTO_MOE_COVERAGE_ROWS, max(int(base_rows), need))


def _compute_moe_tap_chunk(
    n_experts: int,
    n_gpus: int,
    *,
    hidden_size: int = 0,
    moe_intermediate_size: int = 0,
    total_vram_bytes: int | None = None,
) -> int:
    """Optimal multi-GPU MoE ``--tap-chunk`` (aligned to 16, VRAM-capped along 64 -> 32 -> 16 -> 8)."""
    from fitq.convert.families._common import auto_cap_moe_tap_chunk

    base = max(16, min(64, ((int(n_experts) // max(1, 2 * int(n_gpus))) // 16) * 16))
    if hidden_size > 0 and moe_intermediate_size > 0 and total_vram_bytes is not None:
        return auto_cap_moe_tap_chunk(base, hidden_size, moe_intermediate_size, total_vram_bytes)
    return base


def _model_max_position_embeddings(model_dir: Path) -> int | None:
    """Return positive ``max_position_embeddings`` from ``config.json`` (text_config first), else None."""
    cfg_p = Path(model_dir) / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for raw in (tc.get("max_position_embeddings"), cfg.get("max_position_embeddings")):
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return int(raw)
    return None


def _compute_calib_bs(seq_len: int) -> int:
    """Token-budget-safe ``--calib-bs`` so ``--seq-len > 4096`` never exceeds calibration token limits."""
    return min(8, max(1, 32768 // max(1, int(seq_len))))


class _ExplicitFlagAction(argparse.Action):
    """Store a flag value while recording ``_<dest>_explicit = True`` on the Namespace."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


class _ConvertArgumentParser(argparse.ArgumentParser):
    """Supports positional ``MODEL OUT`` alongside ``--model``/``--out`` and ``--help-all``."""

    def parse_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        if "--help-all" in raw:
            parser(show_all=True).print_help()
            raise SystemExit(0)
        ns = super().parse_args(raw, namespace)
        pos_m, opt_m = getattr(ns, "model_pos", None), getattr(ns, "model", None)
        pos_o, opt_o = getattr(ns, "out_pos", None), getattr(ns, "out", None)
        if pos_m and opt_m and pos_m != opt_m:
            self.error(f"model specified twice: positional {pos_m!r} and --model {opt_m!r}")
        if pos_o and opt_o and pos_o != opt_o:
            self.error(f"output specified twice: positional {pos_o!r} and --out {opt_o!r}")
        ns.model = opt_m or pos_m
        ns.out = opt_o or pos_o
        if not ns.model:
            self.error("MODEL is required (pass positional MODEL OUT or --model PATH --out DIR)")
        if not ns.out:
            self.error("OUT is required (pass positional MODEL OUT or --model PATH --out DIR)")
        return ns


def parser(*, show_all: bool = False) -> argparse.ArgumentParser:
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    p = _ConvertArgumentParser(
        prog="fitq convert",
        description="Quantize a Hugging Face model to FITQ 2.0 (single or multi-GPU; alias: fitq quantize).",
        epilog=(None if show_all else "Run 'fitq convert --help-all' for advanced flags."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    g_core = p.add_argument_group("Everyday Options")
    g_core.add_argument("model_pos", nargs="?", default=None, metavar="MODEL",
                        help="Local Hugging Face model directory or Hub repo ID (e.g. Qwen/Qwen3-8B)")
    g_core.add_argument("out_pos", nargs="?", default=None, metavar="OUT",
                        help="Output FITQ 2.0 model folder (weights + tokenizer/configs)")
    g_adv = p.add_argument_group("Advanced")
    add_targeting_arguments(p, hw_group=g_core, opt_group=g_core, adv_group=g_adv, show_all=show_all)

    g_core.add_argument("--heal", action="store_true",
                        help="Run optional +0 B accuracy healing after conversion (off by default)")
    g_core.add_argument("--eval", action="store_true",
                        help="Auto-run held-out accuracy evaluation after conversion -> <out>/eval_report.json")
    g_core.add_argument("--calib", dest="text", action="append", default=None, metavar="FILE",
                        help="Custom general calibration data replacing the built-in 7-domain pack (repeatable)")
    p.add_argument("--text", dest="text", action="append", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g_core.add_argument("--gpus", default="auto", metavar="auto|IDS", action=_ExplicitFlagAction,
                        help="GPUs to use: auto (default: all visible GPUs) or comma-separated IDs (e.g. 0,1)")
    g_core.add_argument("-y", "--yes", action="store_true",
                        help="Skip confirmation prompt on > 1 hr runs (auto-skipped on non-TTY)")
    g_core.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)

    # Hidden positional aliases + Tier 2 Advanced flags
    p.add_argument("--model", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    g_adv.add_argument("--shard-gb", default="auto", metavar="auto|0|GIB",
                       help=H("Output sharding in GiB: auto (default: 4 GiB shards when > 8 GiB), 0 (single file), or GIB > 0"))
    g_adv.add_argument("--starts", type=int, default=None, choices=[1, 2, 4],
                       help=H("Cyclic multi-start count (default: 1; 2 or 4 opt-in)"))
    g_adv.add_argument("--head", default=None, metavar="int8|fq6|exact",
                       help=H("Output layer (lm_head) storage: int8, fq6, exact, or CODE[:EFFORT] (default: auto)"))
    p.add_argument("--mtp-code", default=None, help=argparse.SUPPRESS)
    g_adv.add_argument("--seed", type=int, default=0, action=_ExplicitFlagAction, metavar="N",
                       help=H("Random seed for sensitivity probes and rotation signs (default: 0)"))
    g_adv.add_argument("--width-map", default=None, help=H("Explicit mixed-width map JSON (from 'fitq plan --write-map')"))
    g_adv.add_argument("--hout", default=None, help=H("Precomputed H_out statistics dir (skips hout stage)"))
    g_adv.add_argument("--work", default=None, help=H("Work directory (default: <out>.work)"))
    g_adv.add_argument("--keep-work", action="store_true", help=H("Keep work directory after verified completion"))
    g_adv.add_argument("--low-disk-noresume", dest="low_disk", action="store_true",
                       help=H("Save disk by deleting copied layer checkpoints. An interrupted final assembly may require a restart."))
    g_adv.add_argument("--max-ram", "--max-host-ram", dest="max_host_ram", default=None, metavar="SIZE",
                       help=H("Optional host RAM ceiling (e.g. 64G, 48GiB)"))
    g_adv.add_argument("--device", default="auto", action=_ExplicitFlagAction,
                       help=H("Compute device: auto (default: cuda -> mps -> cpu), cuda, mps, or cpu"))
    g_adv.add_argument("--threads", type=int, default=6, help=H("CPU worker threads (default: 6)"))
    g_adv.add_argument("--calib-rows", type=int, default=None, help=H("Base calibration rows (default: auto)"))
    g_adv.add_argument("--coverage-rows", type=int, default=None, help=H("Extra MoE coverage rows (default: auto)"))
    g_adv.add_argument("--seq-len", default="2048", metavar="auto|N", help=H("Calibration sequence length (default: 2048)"))
    g_adv.add_argument("--long-calib-rows", type=int, default=None, metavar="N",
                       help=H("Extra long-context calibration rows (default: 16)"))
    g_adv.add_argument("--long-seq-len", type=int, default=text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN, metavar="N",
                       help=H(f"Long-context sequence length (default: {text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN})"))
    g_adv.add_argument("--domain-weights", default=None, metavar="CAT=W,...", help=H("Custom calibration domain weights"))
    g_adv.add_argument("--ad-cap", type=int, default=0, metavar="N",
                       help=H("Routed-expert Ad cap-once-warm threshold in routed tokens per expert (0 = off / unlimited)"))
    g_adv.add_argument("--trust-remote-code", action="store_true", help=H("Allow custom HF model/tokenizer code"))
    g_adv.add_argument("--dry-run", action="store_true", help=H("Validate inputs and print stage plan JSON without running"))

    # Quietly accepted internal / auto-tuned flags (kept working, omitted from --help)
    p.add_argument("--calib-bs", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--no-stitch", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-coverage-pad", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--effort", default=None, help=argparse.SUPPRESS)
    p.add_argument("--hout-segment", default=None, help=argparse.SUPPRESS)
    p.add_argument("--coverage", default=None, help=argparse.SUPPRESS)
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"], help=argparse.SUPPRESS)
    p.add_argument("--offload-expert-chunk", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--expert-source", default="auto", choices=("auto", "mmap", "copy"), help=argparse.SUPPRESS)
    p.add_argument("--write-procs", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--write-threads", type=int, default=None, help=argparse.SUPPRESS)
    return p
