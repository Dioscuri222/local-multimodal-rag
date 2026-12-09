import datetime
import json
import logging
import logging.handlers
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "data" / "localrag.log.jsonl"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024  # 5 MB rotation cap

_SYSLOG_LOGGER: Optional[logging.Logger] = None


def _get_syslog_logger() -> Optional[logging.Logger]:
    """Optional UDP/TCP syslog emitter enabled only when LOCAL_RAG_SYSLOG_ADDR=host:port is set."""
    global _SYSLOG_LOGGER
    addr = os.environ.get("LOCAL_RAG_SYSLOG_ADDR", "").strip()
    if not addr:
        return None
    if _SYSLOG_LOGGER is not None:
        return _SYSLOG_LOGGER
    try:
        host, port_str = addr.rsplit(":", 1)
        logger = logging.getLogger("localrag.syslog")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = logging.handlers.SysLogHandler(address=(host, int(port_str)))
            handler.setFormatter(logging.Formatter("localrag: %(message)s"))
            logger.addHandler(handler)
        _SYSLOG_LOGGER = logger
        return logger
    except Exception:
        return None


def resolve_log_path(log_path: Optional[Path] = None) -> Optional[Path]:
    if log_path is not None:
        return Path(log_path)
    env_path = os.environ.get("LOCAL_RAG_LOG_PATH", "").strip()
    if env_path.lower() in {"off", "none", "null", "0"}:
        return None
    if env_path:
        return Path(env_path)
    return DEFAULT_LOG_PATH


def _rotate_if_needed(path: Path, max_bytes: int) -> None:
    try:
        if path.is_file() and path.stat().st_size >= max_bytes:
            # Keep the newest half of lines so recent bottleneck history is preserved
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            keep = lines[len(lines) // 2 :] if len(lines) > 1 else []
            path.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    except OSError:
        pass


def log_event(
    event: str,
    repo: str = "",
    stages_ms: Optional[Dict[str, float]] = None,
    meta: Optional[Dict[str, Any]] = None,
    log_path: Optional[Path] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Dict[str, Any]:
    """Append a structured JSONL performance/bottleneck record (and optional syslog line)."""
    clean_stages = {k: round(float(v), 2) for k, v in (stages_ms or {}).items()}
    total_ms = round(sum(clean_stages.values()), 2)
    bottleneck_stage = (
        max(clean_stages.items(), key=lambda kv: kv[1])[0] if clean_stages else None
    )
    entry: Dict[str, Any] = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "repo": Path(repo).name if repo else "",
        "total_ms": total_ms,
        "bottleneck_stage": bottleneck_stage,
        "stages_ms": clean_stages,
        "meta": meta or {},
    }

    target = resolve_log_path(log_path)
    if target is None:
        return entry
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _rotate_if_needed(target, max_bytes)
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass

    syslog_logger = _get_syslog_logger()
    if syslog_logger is not None:
        try:
            syslog_logger.info(json.dumps(entry, ensure_ascii=False))
        except Exception:
            pass

    return entry


def read_recent_events(
    limit: int = 50,
    event_filter: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    target = resolve_log_path(log_path)
    if target is None or not target.is_file():
        return []
    events: List[Dict[str, Any]] = []
    try:
        for raw in target.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if event_filter and obj.get("event") != event_filter:
                continue
            events.append(obj)
    except OSError:
        return []
    return events[-limit:] if limit > 0 else events


def summarize_bottlenecks(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate stage durations, dominant bottleneck, and fallback/warning frequencies."""
    stage_totals: Dict[str, float] = {}
    stage_counts: Dict[str, int] = {}
    bottleneck_hits: Dict[str, int] = {}
    fallback_counts: Dict[str, int] = {}
    backends: Dict[str, int] = {}

    for ev in events:
        bn = ev.get("bottleneck_stage")
        if bn:
            bottleneck_hits[bn] = bottleneck_hits.get(bn, 0) + 1
        for k, v in (ev.get("stages_ms") or {}).items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            stage_totals[k] = stage_totals.get(k, 0.0) + val
            stage_counts[k] = stage_counts.get(k, 0) + 1
        meta = ev.get("meta") or {}
        backend = meta.get("backend")
        if backend:
            backends[str(backend)] = backends.get(str(backend), 0) + 1
        for fb in meta.get("fallbacks") or []:
            fallback_counts[str(fb)] = fallback_counts.get(str(fb), 0) + 1

    avg_stage_ms = {
        k: round(stage_totals[k] / stage_counts[k], 2)
        for k in stage_totals
        if stage_counts.get(k, 0) > 0
    }
    top_bottleneck = (
        max(stage_totals.items(), key=lambda kv: kv[1])[0] if stage_totals else None
    )
    return {
        "total_events": len(events),
        "top_bottleneck": top_bottleneck,
        "bottleneck_hits": bottleneck_hits,
        "avg_stage_ms": avg_stage_ms,
        "total_stage_ms": {k: round(v, 2) for k, v in stage_totals.items()},
        "fallback_counts": fallback_counts,
        "backends": backends,
    }
