"""Chronicle box health for the LNQ Studio dashboard (no qt/slicer imports: testable in plain python).

The box writes `health:chronicle` into the `lnq-ops` database every 15 minutes
(SlicerLNQ-Chronicler/ops/lnq-backup/lnq_health.py): disk free, newest backup per database,
pending updates, reboot-required, services, and a list of warnings. `fetch_health` reads it
with the dashboard's admin session. `summarize` turns it into a badge label, color and tooltip.
"""
import datetime

HEALTH_DB = "lnq-ops"
HEALTH_DOC = "health:chronicle"
STALE_AFTER_S = 45 * 60          # the timer runs every 15 min; 3 missed runs = something's wrong

GRAY, GREEN, AMBER, RED = "gray", "#27ae60", "#f39c12", "#c0392b"


def fetch_health(session, base_url, timeout=8):
    """-> (doc or None, error string or None). Never raises. A missing database or document is
    (None, None): health reporting is simply not installed yet."""
    try:
        r = session.get(f"{base_url.rstrip('/')}/{HEALTH_DB}/{HEALTH_DOC.replace(':', '%3A')}", timeout=timeout)
    except Exception as exc:                       # network
        return None, str(exc)
    if r.status_code == 404:
        return None, None
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}"
    try:
        return r.json(), None
    except ValueError as exc:
        return None, f"bad JSON: {exc}"


def _parse(ts):
    try:
        t = datetime.datetime.fromisoformat(str(ts))
        return t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def _age(seconds):
    if seconds < 90:
        return f"{int(seconds)} s"
    if seconds < 90 * 60:
        return f"{int(seconds / 60)} min"
    if seconds < 48 * 3600:
        return f"{seconds / 3600:.0f} h"
    return f"{seconds / 86400:.0f} d"


def summarize(doc, error=None, now=None):
    """-> (label, color, tooltip). `doc` may be None (not installed) and `error` a fetch error."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if error:
        return "Chronicle: health check failed", RED, f"Could not read {HEALTH_DB}/{HEALTH_DOC}: {error}"
    if not doc:
        return ("Chronicle: no health data yet", GRAY,
                f"{HEALTH_DB}/{HEALTH_DOC} does not exist yet. It is written every 15 min by the lnq-health "
                "timer on the Chronicle box (SlicerLNQ-Chronicler/ops/lnq-backup).")
    root = (doc.get("disk") or {}).get("root") or {}
    backups = doc.get("backups") or {}
    ages = [b.get("age_h") for b in backups.values() if isinstance(b, dict) and b.get("ok") and b.get("age_h") is not None]
    updated = _parse(doc.get("updated_at"))
    stale_s = (now - updated).total_seconds() if updated else None
    # elapsed since the doc was written counts toward the backup age too
    oldest_backup_h = (max(ages) + (stale_s or 0) / 3600) if ages else None

    bits = []
    if root.get("free_pct") is not None:
        bits.append(f"disk {root['free_pct']:.0f}% free")
    if oldest_backup_h is not None:
        bits.append(f"backup {_age(oldest_backup_h * 3600)} ago")
    up = doc.get("updates") or {}
    if (doc.get("reboot") or {}).get("required"):
        bits.append("reboot needed")
    elif up.get("count"):
        bits.append(f"{up['count']} updates")

    warnings = list(doc.get("warnings") or [])
    if stale_s is None or stale_s > STALE_AFTER_S:
        label = f"Chronicle: health data stale ({_age(stale_s) if stale_s is not None else '?'})"
        color = AMBER
    elif warnings:
        label = f"Chronicle: ⚠ {warnings[0]}" + (f" (+{len(warnings) - 1})" if len(warnings) > 1 else "")
        color = RED if any(w.startswith(("root disk low", "CouchDB not", "no backup", "last backup"))
                           or "h old" in w for w in warnings) else AMBER
    else:
        label = "Chronicle: OK · " + " · ".join(bits) if bits else "Chronicle: OK"
        color = GREEN

    tip = [f"{doc.get('host', 'Chronicle box')} — reported {_age(stale_s) + ' ago' if stale_s is not None else '?'}"]
    if warnings:
        tip += ["", "Warnings:"] + [f"  ⚠ {w}" for w in warnings]
    tip += [""]
    for key, name in (("root", "Root disk (CouchDB data)"), ("backup_dest", "Backup share")):
        d = (doc.get("disk") or {}).get(key) or {}
        if "error" in d:
            tip.append(f"{name}: {d['error']}")
        elif d:
            tip.append(f"{name}: {d.get('free_gb')} GB free of {d.get('total_gb')} GB ({d.get('free_pct')}%)")
    for db, b in sorted(backups.items()):
        if not isinstance(b, dict):
            continue
        if b.get("missing"):
            tip.append(f"Backup {db}: none yet")
        elif b.get("ok"):
            tip.append(f"Backup {db}: {b.get('rows')} docs, {_age((b.get('age_h') or 0) * 3600)} before the report")
        else:
            tip.append(f"Backup {db}: FAILED or unreadable")
    if up:
        tip.append(f"Pending updates: {up.get('count')} ({up.get('security', 0)} security)")
    if (doc.get("reboot") or {}).get("required"):
        pk = (doc.get("reboot") or {}).get("packages") or []
        tip.append("Reboot required" + (f" ({', '.join(pk[:5])})" if pk else ""))
    if doc.get("uptime_s"):
        tip.append(f"Uptime: {_age(doc['uptime_s'])}")
    svc = doc.get("services") or {}
    tip.append("Services: " + ", ".join(f"{k} {'up' if v else ('DOWN' if v is False else 'n/a')}" for k, v in svc.items()))
    return label, color, "\n".join(tip)
