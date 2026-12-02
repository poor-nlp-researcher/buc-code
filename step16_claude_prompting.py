#!/usr/bin/env python3
"""Prompting Claude Sonnet 5.5 and Claude Opus 5.5 through the Claude API on the 200-serial prompting subset.

Prompts, test items, retrieved examples, answer parsing and scoring come from step09_prompting.py, and results are
written in its format to <output-dir>/step5/<model>/<condition>/, so step 09 (--compare), step 13 and step 14 read
them like the open LLMs.

Conditions: id_bn-zs, id_bn-fsretr-k3, mt_t1-zs, mt_t1-fsretr-k3. Sonnet runs without thinking before the answer;
Opus always thinks and runs with effort "low". Neither model accepts temperature, top_p or top_k, so the API's
default sampling is used. Requests are sent with the Message Batches API.

Usage:
    python step16_claude_prompting.py --artifacts-dir outputs --dry-run
    python step16_claude_prompting.py --artifacts-dir outputs --model claude-sonnet-5-5 --pilot 20
    python step16_claude_prompting.py --artifacts-dir outputs --model claude-sonnet-5-5 --submit
    python step16_claude_prompting.py --artifacts-dir outputs --model claude-sonnet-5-5 --status
    python step16_claude_prompting.py --artifacts-dir outputs --model claude-sonnet-5-5 --collect
    python step16_claude_prompting.py --artifacts-dir outputs --model claude-sonnet-5-5 --retry-missing
Then the same with --model claude-opus-5-5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE / "requirements-api.txt"
sys.path.insert(0, str(HERE))
import step09_prompting as p9  # noqa: E402

log = logging.getLogger("buc")

# USD per million input / output tokens at standard rates (November 2026); the Batches API charges half.
CLAUDE = {
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, "effort": None, "max_tokens": 1024,
                          "usd_per_mtok": (2.0, 10.0), "setting": "no up-front thinking (between_tools), default effort"},
    "claude-opus-5-5": {"thinking": None, "effort": "low", "max_tokens": 4096,
                        "usd_per_mtok": (4.0, 20.0), "setting": "adaptive thinking (always on), effort low"},
}
BATCH_PRICE_FACTOR = 0.5
CONDITIONS = [("id_bn", "zs", 0), ("id_bn", "fsretr", 3), ("mt_t1", "zs", 0), ("mt_t1", "fsretr", 3)]
CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
SCRIPT_VERSION = "step16-v1"
FATAL_STATUS = (400, 401, 403, 404)

for _key in CLAUDE:
    p9.MODELS.setdefault(_key, {"chat": True})


def pinned() -> dict[str, str]:
    pins = {}
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, want = line.partition("==")
            pins[name] = want
    return pins


def mismatches(pins: dict[str, str]) -> dict:
    bad = {}
    for name, want in pins.items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = None
        if have != want:
            bad[name] = [want, have]
    return bad


def prepare_environment(no_install: bool) -> dict:
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"Python 3.12 required, found {sys.version.split()[0]}")
    if not REQUIREMENTS.exists():
        raise SystemExit(f"{REQUIREMENTS} not found")
    pins = pinned()
    bad = mismatches(pins)
    if bad and not no_install:
        log.info("installing %s (%d packages differ) ...", REQUIREMENTS.name, len(bad))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)], check=True)
        bad = mismatches(pins)
    if bad:
        log.warning("%d packages differ from %s: %s", len(bad), REQUIREMENTS.name, bad)
    return bad


def anthropic_client():
    try:
        import anthropic
    except ImportError:
        raise SystemExit(f"the anthropic package is missing: pip install -r {REQUIREMENTS.name}")
    if int(anthropic.__version__.split(".")[0]) < 2:
        raise SystemExit(f"anthropic {anthropic.__version__} is too old: pip install -r {REQUIREMENTS.name}")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
    headers = {"anthropic-workspace-id": ws} if ws else None
    return anthropic, anthropic.Anthropic(default_headers=headers)


def is_fatal(e) -> bool:
    return getattr(e, "status_code", None) in FATAL_STATUS


def api_hint(e) -> str:
    code, text = getattr(e, "status_code", None), str(e).lower()
    if "workspace" in text:
        return "The API key is not scoped to a workspace: use a workspace key or set ANTHROPIC_WORKSPACE_ID."
    if "credit" in text or "billing" in text:
        return "Add credits in the Claude Console, then run the same command again."
    if code == 401:
        return "The API key is wrong, deleted or expired."
    if code == 403:
        return "The API key has no permission for this request."
    if code == 404:
        return "Not found: check the model name, the workspace ID and the batch id."
    if code == 429:
        return "Rate limit reached: wait a few minutes and run the same command again."
    return ""


def confirm(text: str, yes: bool) -> None:
    if yes:
        return
    print(text)
    if input("Type yes to continue: ").strip().lower() != "yes":
        raise SystemExit("stopped, nothing was sent")


def cond_name(c) -> str:
    return p9.cond_name(*c)


def select_conditions(arg: str | None) -> list[tuple[str, str, int]]:
    if not arg:
        return list(CONDITIONS)
    names = [x.strip() for x in arg.split(",") if x.strip()]
    known = {cond_name(c): c for c in CONDITIONS}
    bad = [n for n in names if n not in known]
    if bad:
        raise SystemExit(f"unknown condition(s) {bad}; choose from {list(known)}")
    return [known[n] for n in names]


def params(model: str, prompt: str) -> dict:
    cfg = CLAUDE[model]
    p = {"model": model, "max_tokens": cfg["max_tokens"], "system": p9.SYSTEM,
         "messages": [{"role": "user", "content": prompt}]}
    if cfg["thinking"]:
        p["thinking"] = dict(cfg["thinking"])
    if cfg["effort"]:
        p["output_config"] = {"effort": cfg["effort"]}
    return p


def build_requests(model: str, cond, art, items, markers) -> list[tuple[str, dict, dict]]:
    """(custom_id, item, request params) for every item of one condition, in the item order of step 09."""
    task, regime, k = cond
    out = []
    for i, it in enumerate(p9.items_for(items, task, regime)):
        prompt, prefix = p9.build(art, it, task, regime, k, model, markers)
        if prefix:
            raise SystemExit("unexpected answer prefix for a chat model")
        cid = f"{cond_name(cond)}-{i:05d}"
        if not CUSTOM_ID.match(cid):
            raise SystemExit(f"invalid custom_id {cid}")
        out.append((cid, it, params(model, prompt)))
    return out


def message_text(msg) -> str:
    return "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", None) == "text").strip()


def record(cond, it: dict, msg) -> dict:
    """One output record in the format of step 09, plus the API fields."""
    task, regime, k = cond
    text = message_text(msg)
    parsed, valid = p9.parse_last(text)
    rec = {"id": it["id"], "condition": cond_name(cond), "valid_json": valid, "forced": False,
           "gen_tokens": msg.usage.output_tokens, "think_tokens": None, "raw": text[-2000:],
           "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
           "output_tokens": msg.usage.output_tokens, "api_model": msg.model}
    if task.startswith("id"):
        rec.update(label=it["label"], script=it["script"], pred=p9.id_pred(parsed))
    else:
        hyp = parsed.get("translation")
        rec.update(tier=it["tier"], src_field=it["src_field"], tgt_field=it["tgt_field"], src=it["src"],
                   ref=it["ref"], hyp=hyp if isinstance(hyp, str) else "")
    return rec


def cost(model: str, n_in: int, n_out: int, batch: bool) -> float:
    pin, pout = CLAUDE[model]["usd_per_mtok"]
    f = BATCH_PRICE_FACTOR if batch else 1.0
    return f * (n_in * pin + n_out * pout) / 1e6


def paths(out_dir: Path, model: str, cond) -> tuple[Path, Path]:
    """(results folder read by steps 09 and 14, folder with the batch state)."""
    name = cond_name(cond)
    return out_dir / "step5" / model / name, out_dir / "step16" / model / name


def read_jsonl(f: Path) -> list[dict]:
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []


def write_jsonl(f: Path, rows: list[dict]) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(f)


def finalize(model: str, cond, items, out_dir: Path, anthropic_version: str) -> bool:
    """Write metrics.json in the format of step 09 once every item of the condition has an output."""
    task, regime, k = cond
    res_dir, st_dir = paths(out_dir, model, cond)
    want = [it["id"] for it in p9.items_for(items, task, regime)]
    recs = read_jsonl(res_dir / "rank0.jsonl")
    have = {r["id"] for r in recs}
    missing = [i for i in want if i not in have]
    if missing:
        log.warning("%s %s: %d of %d items still missing; metrics not written (use --retry-missing)",
                    model, cond_name(cond), len(missing), len(want))
        return False
    state = json.loads((st_dir / "batch.json").read_text()) if (st_dir / "batch.json").exists() else {}
    m = {"status": "ok", "model": model, "condition": cond_name(cond), "task": task, "regime": regime, "k": k,
         "thinking": CLAUDE[model]["setting"], "minutes": None, "prompt_version": p9.PROMPT_VERSION_P5,
         "api": {"script": SCRIPT_VERSION, "anthropic_sdk": anthropic_version, "batch_id": state.get("batch_id"),
                 "request_settings": {k_: v for k_, v in params(model, "").items() if k_ not in ("messages",)},
                 "stop_reasons": dict(Counter(r.get("stop_reason") for r in recs)),
                 "input_tokens": sum(r.get("input_tokens") or 0 for r in recs),
                 "output_tokens": sum(r.get("output_tokens") or 0 for r in recs)},
         "full": p9.score_records(recs, task)}
    if task == "id_bn":
        m["sc_subset"] = p9.score_records(recs, task, items["sc_subset"])
    if task == "mt_t1":
        m["cot_subset"] = p9.score_records(recs, task, items["cot_subset"])
    (res_dir / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    f = m["full"]
    log.info("%s %s: %s, valid JSON %.1f%%, stop reasons %s", model, cond_name(cond),
             f"macro-F1 {f.get('macro_f1')}" if task.startswith("id") else f"Tier-1 chrF++ {f.get('chrfpp_mean')}",
             f.get("valid_rate", 0), m["api"]["stop_reasons"])
    return True


def dry_run(args, art, items, markers) -> None:
    for model in ([args.model] if args.model else list(CLAUDE)):
        total = 0
        for cond in select_conditions(args.conditions):
            reqs = build_requests(model, cond, art, items, markers)
            total += len(reqs)
            chars = [len(r[2]["messages"][0]["content"]) for r in reqs]
            log.info("%s %-16s %5d requests, prompt length %d-%d characters", model, cond_name(cond), len(reqs),
                     min(chars), max(chars))
        log.info("%s: %d requests in total", model, total)
    model = args.model or next(iter(CLAUDE))
    for cond in select_conditions(args.conditions):
        cid, it, p = build_requests(model, cond, art, items, markers)[0]
        log.info("---- example request %s (item %s):\n%s", cid, it["id"], json.dumps(p, ensure_ascii=False, indent=1))


def pilot(args, art, items, markers) -> None:
    """Direct requests at standard price for a few items per condition, with the projected cost of the full run."""
    anthropic, client = anthropic_client()
    model, n = args.model, args.pilot
    plan = []
    for cond in select_conditions(args.conditions):
        reqs = build_requests(model, cond, art, items, markers)
        pick = sorted(reqs, key=lambda r: hashlib.md5(r[1]["id"].encode()).hexdigest())[:n]
        plan.append((cond, reqs, pick))
    confirm(f"Pilot: {sum(len(p) for _, _, p in plan)} direct requests to {model} at standard price.", args.yes)
    out = args.output_dir / "step16" / model / "pilot"
    summary, grand_b, grand_s = {}, 0.0, 0.0
    for cond, reqs, pick in plan:
        rows = []
        for cid, it, p in pick:
            try:
                msg = client.messages.create(**p)
            except anthropic.APIError as e:
                if is_fatal(e):
                    raise
                log.error("%s: request failed: %s", cid, e)
                continue
            rows.append(record(cond, it, msg))
        write_jsonl(out / f"{cond_name(cond)}.jsonl", rows)
        if not rows:
            raise SystemExit("every pilot request failed")
        mi = sum(r["input_tokens"] for r in rows) / len(rows)
        mo = sum(r["output_tokens"] for r in rows) / len(rows)
        full_b = cost(model, mi * len(reqs), mo * len(reqs), batch=True)
        full_s = cost(model, mi * len(reqs), mo * len(reqs), batch=False)
        grand_b, grand_s = grand_b + full_b, grand_s + full_s
        summary[cond_name(cond)] = {"n": len(rows), "valid_rate": round(100 * sum(r["valid_json"] for r in rows) / len(rows), 1),
                                    "mean_input_tokens": round(mi, 1), "mean_output_tokens": round(mo, 1),
                                    "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
                                    "full_condition_items": len(reqs),
                                    "projected_usd_batch": round(full_b, 2), "projected_usd_standard": round(full_s, 2)}
        log.info("%s %s: valid JSON %.1f%%, mean %.0f input / %.0f output tokens, stop reasons %s; "
                 "projected cost of all %d items: $%.2f (batch), $%.2f (standard)",
                 model, cond_name(cond), summary[cond_name(cond)]["valid_rate"], mi, mo,
                 summary[cond_name(cond)]["stop_reasons"], len(reqs), full_b, full_s)
        log.info("  example answer (%s): %r", rows[0]["id"], rows[0]["raw"][:300])
    summary["_total"] = {"projected_usd_batch": round(grand_b, 2), "projected_usd_standard": round(grand_s, 2)}
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    log.info("projected cost for %s, all conditions: $%.2f (batch), $%.2f (standard); pilot outputs in %s",
             model, grand_b, grand_s, out)


def submit(args, art, items, markers) -> None:
    anthropic, client = anthropic_client()
    model = args.model
    todo = []
    for cond in select_conditions(args.conditions):
        _, st_dir = paths(args.output_dir, model, cond)
        if (st_dir / "batch.json").exists() and not args.resubmit:
            log.info("%s %s: already submitted (%s); skipped (--resubmit sends it again)", model,
                     cond_name(cond), json.loads((st_dir / "batch.json").read_text())["batch_id"])
            continue
        todo.append((cond, build_requests(model, cond, art, items, markers)))
    if not todo:
        return
    confirm(f"Submit {len(todo)} batch(es) with {sum(len(r) for _, r in todo)} requests to {model}.", args.yes)
    for cond, reqs in todo:
        _, st_dir = paths(args.output_dir, model, cond)
        st_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(st_dir / "index.jsonl", [{"custom_id": cid, "item_id": it["id"]} for cid, it, _ in reqs])
        batch = client.messages.batches.create(requests=[{"custom_id": cid, "params": p} for cid, _, p in reqs])
        state = {"batch_id": batch.id, "model": model, "condition": cond_name(cond), "n_requests": len(reqs),
                 "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "anthropic_sdk": anthropic.__version__, "script": SCRIPT_VERSION}
        (st_dir / "batch.json").write_text(json.dumps(state, indent=1))
        log.info("%s %s: batch %s submitted with %d requests", model, cond_name(cond), batch.id, len(reqs))


def status(args, art, items, markers) -> None:
    _, client = anthropic_client()
    for cond in select_conditions(args.conditions):
        _, st_dir = paths(args.output_dir, args.model, cond)
        if not (st_dir / "batch.json").exists():
            log.info("%s %s: not submitted", args.model, cond_name(cond))
            continue
        bid = json.loads((st_dir / "batch.json").read_text())["batch_id"]
        b = client.messages.batches.retrieve(bid)
        rc = b.request_counts
        log.info("%s %-16s %s: %s (processing %d, succeeded %d, errored %d, canceled %d, expired %d)",
                 args.model, cond_name(cond), bid, b.processing_status, rc.processing, rc.succeeded, rc.errored,
                 rc.canceled, rc.expired)


def collect(args, art, items, markers) -> None:
    anthropic, client = anthropic_client()
    model = args.model
    for cond in select_conditions(args.conditions):
        res_dir, st_dir = paths(args.output_dir, model, cond)
        if not (st_dir / "batch.json").exists():
            log.info("%s %s: not submitted", model, cond_name(cond))
            continue
        bid = json.loads((st_dir / "batch.json").read_text())["batch_id"]
        b = client.messages.batches.retrieve(bid)
        if b.processing_status != "ended":
            log.info("%s %s: batch %s is %s", model, cond_name(cond), bid, b.processing_status)
            continue
        by_cid = {r["custom_id"]: r["item_id"] for r in read_jsonl(st_dir / "index.jsonl")}
        task, regime, _ = cond
        its = {it["id"]: it for it in p9.items_for(items, task, regime)}
        recs = {r["id"]: r for r in read_jsonl(res_dir / "rank0.jsonl")}
        failed = {}
        for res in client.messages.batches.results(bid):
            item_id = by_cid.get(res.custom_id)
            if item_id is None:
                log.warning("unknown custom_id %s in batch %s", res.custom_id, bid)
                continue
            r = res.result
            if r.type == "succeeded":
                recs[item_id] = record(cond, its[item_id], r.message)
            elif item_id not in recs:
                failed[item_id] = {"type": r.type, "error": str(getattr(r, "error", ""))[:500]}
        write_jsonl(res_dir / "rank0.jsonl", [recs[i] for i in its if i in recs])
        (st_dir / "failed.json").write_text(json.dumps(failed, indent=1, ensure_ascii=False))
        n_in = sum(r.get("input_tokens") or 0 for r in recs.values())
        n_out = sum(r.get("output_tokens") or 0 for r in recs.values())
        log.info("%s %s: %d outputs, %d failed (%s); %d input + %d output tokens = $%.2f at batch price",
                 model, cond_name(cond), len(recs), len(failed), dict(Counter(v["type"] for v in failed.values())),
                 n_in, n_out, cost(model, n_in, n_out, batch=True))
        finalize(model, cond, items, args.output_dir, anthropic.__version__)


def retry_missing(args, art, items, markers) -> None:
    """Direct requests at standard price for items without an output (errored or expired batch requests)."""
    anthropic, client = anthropic_client()
    model = args.model
    plan, collected = [], []
    for cond in select_conditions(args.conditions):
        res_dir, st_dir = paths(args.output_dir, model, cond)
        if not (st_dir / "failed.json").exists():
            log.warning("%s %s: not collected yet (--submit, then --collect); skipped", model, cond_name(cond))
            continue
        collected.append(cond)
        have = {r["id"] for r in read_jsonl(res_dir / "rank0.jsonl")}
        reqs = [r for r in build_requests(model, cond, art, items, markers) if r[1]["id"] not in have]
        if reqs:
            plan.append((cond, reqs))
    if not plan:
        log.info("%s: nothing missing in the collected conditions", model)
        for cond in collected:
            finalize(model, cond, items, args.output_dir, anthropic.__version__)
        return
    confirm(f"Retry: {sum(len(r) for _, r in plan)} direct requests to {model} at standard price.", args.yes)
    for cond, reqs in plan:
        res_dir, _ = paths(args.output_dir, model, cond)
        task, regime, _ = cond
        order = [it["id"] for it in p9.items_for(items, task, regime)]
        recs = {r["id"]: r for r in read_jsonl(res_dir / "rank0.jsonl")}
        for cid, it, p in reqs:
            try:
                recs[it["id"]] = record(cond, it, client.messages.create(**p))
            except anthropic.APIError as e:
                if is_fatal(e):
                    raise
                log.error("%s: request failed again: %s", cid, e)
            if len(recs) % 50 == 0:
                write_jsonl(res_dir / "rank0.jsonl", [recs[i] for i in order if i in recs])
        write_jsonl(res_dir / "rank0.jsonl", [recs[i] for i in order if i in recs])
        finalize(model, cond, items, args.output_dir, anthropic.__version__)


def main() -> None:
    ap = argparse.ArgumentParser(description="BUC step 16: Claude Sonnet 5.5 and Opus 5.5 through the Claude API")
    ap.add_argument("--artifacts-dir", type=Path, help="step 02 'outputs' folder")
    ap.add_argument("--output-dir", default=Path("outputs_claude"), type=Path)
    ap.add_argument("--model", choices=list(CLAUDE))
    ap.add_argument("--conditions", help=f"comma-separated subset of {[cond_name(c) for c in CONDITIONS]}")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-env", action="store_true", help="check Python, the packages and the step-02 files")
    mode.add_argument("--dry-run", action="store_true", help="build and show the requests; sends nothing")
    mode.add_argument("--pilot", type=int, metavar="N", help="N direct requests per condition; projects the cost")
    mode.add_argument("--submit", action="store_true", help="send one batch per condition")
    mode.add_argument("--status", action="store_true", help="show the progress of the submitted batches")
    mode.add_argument("--collect", action="store_true", help="download finished batches and score them")
    mode.add_argument("--retry-missing", action="store_true", help="direct requests for items without output")
    ap.add_argument("--resubmit", action="store_true", help="with --submit: send a condition again")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation before sending")
    ap.add_argument("--no-install", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    prepare_environment(args.no_install)
    if args.check_env and args.artifacts_dir is None:
        return
    if args.artifacts_dir is None:
        raise SystemExit("--artifacts-dir is required (step 02 'outputs' folder)")
    if not args.check_env and not args.dry_run and not args.model:
        raise SystemExit("--model is required (claude-sonnet-5-5 or claude-opus-5-5)")
    if args.pilot is not None and args.pilot < 1:
        raise SystemExit("--pilot needs a number of items >= 1")
    root = args.artifacts_dir
    for f in ("data/aligned.parquet", "data/dd_pairs.json", "lexicon/lexicon_default.json",
              "data/eval/test_prompt/id.jsonl", "data/eval/test_prompt/mt.jsonl", "retrieval/own.npz",
              "retrieval/all_bn.npz", "retrieval/all_rom.npz"):
        if not (root / f).exists():
            raise SystemExit(f"{root / f} not found: --artifacts-dir must be the step 02 'outputs' folder")
    art, items, markers = p9.Artifacts(root), p9.load_items(root), p9.load_markers(root)
    if args.check_env:
        log.info("step 02 files found in %s: %s", root, ", ".join(
            f"{cond_name(c)} {len(p9.items_for(items, c[0], c[1]))} items" for c in CONDITIONS))
        return
    if args.dry_run:
        return dry_run(args, art, items, markers)
    run = (pilot if args.pilot is not None else submit if args.submit else status if args.status
           else collect if args.collect else retry_missing)
    try:
        run(args, art, items, markers)
    except Exception as e:
        if type(e).__module__.split(".")[0] != "anthropic":
            raise
        hint = api_hint(e)
        raise SystemExit(f"Claude API error ({type(e).__name__}): {e}" + (f"\n{hint}" if hint else ""))


if __name__ == "__main__":
    main()
