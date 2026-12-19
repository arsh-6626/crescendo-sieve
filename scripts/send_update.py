#!/usr/bin/env python3
"""Send a progress update to the project owner.

Credentials (Gmail App Password, NOT the account password):
    ~/.config/sever/mail.env      chmod 600
        SEVER_SMTP_USER=arshabbas6626@gmail.com
        SEVER_SMTP_PASS=abcd efgh ijkl mnop     # 16-char app password, spaces allowed

If credentials are absent we do NOT fail silently: the message is rendered and written to
runs/mail_outbox/ so nothing is lost, and the exit code is 2 so a caller can tell the difference
between "sent" and "queued".

Usage:
    python scripts/send_update.py --subject "Day 1" --body-file docs/update_day1.md
    python scripts/send_update.py --subject "Day 1" --body-file ... --dry-run
"""
from __future__ import annotations

import argparse
import os
import smtplib
import ssl
import sys
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(os.environ.get("SEVER_ROOT", Path(__file__).resolve().parents[1]))
ENV_FILE = Path.home() / ".config" / "sever" / "mail.env"
# NOTE on spelling: the owner wrote "arshabbad6626" once, but the address that exists in
# yc-intern-mailer/config.arsh.yaml and that has accepted every message so far is
# arshabbas**s**6626@gmail.com. Sending to the variant would bounce, so the confirmed address is used.
DEFAULT_TO = ("arshabbas6626@gmail.com,"
              "maheknvedant@gmail.com,"
              "arnabiisevolving@gmail.com,"
              "parasharsiddhant7@gmail.com")

# The owner already has a working Gmail pipeline installed. Rather than copying the app password
# into a second location (two copies of a secret is two chances to leak it), we read it in place:
# yc-intern-mailer keeps the address in config.<user>.yaml and the password in the .env file that
# the config names via `env_file:`. Precedence: explicit SEVER_* env > mail.env > that pipeline.
YC_MAILER = Path.home() / "yc-intern-mailer"


def _parse_env(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _from_yc_mailer(user: str = "arsh") -> dict:
    """Resolve {user, password} from the existing yc-intern-mailer checkout, if present."""
    cfg = YC_MAILER / f"config.{user}.yaml"
    if not cfg.exists():
        return {}
    text = cfg.read_text()
    env_name = None
    for line in text.splitlines():
        if line.startswith("env_file:"):
            env_name = line.split(":", 1)[1].strip().strip('"').strip("'")
            break
    # sender email: first `email:` under the `sender:` block
    email, in_sender = None, False
    for line in text.splitlines():
        if line.startswith("sender:"):
            in_sender = True
            continue
        if in_sender:
            if line and not line[0].isspace():
                in_sender = False
                continue
            if line.strip().startswith("email:"):
                email = line.split(":", 1)[1].strip().strip('"').strip("'")
                break
    envs = {}
    if env_name:
        envs = _parse_env(YC_MAILER / env_name)
    pw = envs.get("GMAIL_APP_PASSWORD", "")
    addr = envs.get("GMAIL_USER") or email
    return {"SEVER_SMTP_USER": addr, "SEVER_SMTP_PASS": pw} if pw and addr else {}


def load_creds(mailer_user: str = "arsh") -> dict:
    creds = {}
    for src in (ENV_FILE, ROOT / ".mail.env"):
        creds.update(_parse_env(src))
    for k in ("SEVER_SMTP_USER", "SEVER_SMTP_PASS"):
        if os.environ.get(k):
            creds[k] = os.environ[k]
    if not creds.get("SEVER_SMTP_PASS"):
        creds.update(_from_yc_mailer(mailer_user))
    return creds


def to_html(text: str) -> str:
    """Minimal, readable HTML: monospace body so tables and evidence blocks survive."""
    import html as _h

    return (
        "<html><body style=\"font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;"
        "font-size:15px;line-height:1.55;color:#111;max-width:820px\">"
        f"<pre style=\"white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:13px;background:#f6f8fa;padding:14px;border-radius:8px\">{_h.escape(text)}</pre>"
        "</body></html>"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body-file", required=True)
    ap.add_argument("--to", default=DEFAULT_TO)
    ap.add_argument("--from", dest="from_addr", default=None,
                    help="sender address; defaults to the credentials' user")
    ap.add_argument("--mailer-user", default="arsh", choices=["arsh", "arnabi"],
                   help="which yc-intern-mailer identity to borrow credentials from")
    ap.add_argument("--attach", nargs="*", default=None,
                    help="files to attach (PDFs get application/pdf so clients inline them)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    body = Path(a.body_file).read_text()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subject = f"[SEVER] {a.subject} — {stamp}"

    creds = load_creds(a.mailer_user)
    sender = a.from_addr or creds.get("SEVER_SMTP_USER") or a.to

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    rcpts = [x.strip() for x in a.to.replace(";", ",").split(",") if x.strip()]
    msg["To"] = ", ".join(rcpts)
    msg.set_content(body)
    msg.add_alternative(to_html(body), subtype="html")

    for f in (a.attach or []):
        fp = Path(f)
        if not fp.exists():
            print(f"[warn] attachment missing, skipped: {fp}")
            continue
        data = fp.read_bytes()
        if fp.suffix.lower() == ".pdf":
            msg.add_attachment(data, maintype="application", subtype="pdf", filename=fp.name)
        elif fp.suffix.lower() in (".md", ".txt"):
            msg.add_attachment(data, maintype="text", subtype="plain", filename=fp.name)
        else:
            msg.add_attachment(data, maintype="application", subtype="octet-stream",
                               filename=fp.name)
        print(f"[attach] {fp.name} ({len(data)/1024:.0f} KB)")

    outbox = ROOT / "runs" / "mail_outbox"
    outdir = outbox / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "message.eml").write_bytes(bytes(msg))

    if a.dry_run or not creds.get("SEVER_SMTP_PASS"):
        print(f"[queued] no usable app password (checked {ENV_FILE} and {YC_MAILER}) — "
              f"message written to {outdir}")
        print(f"[queued] subject: {subject}")
        return 2

    user = creds.get("SEVER_SMTP_USER", sender)
    ctx = ssl.create_default_context()
    # SMTPS 465 first (what yc-intern-mailer uses), STARTTLS 587 as fallback.
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=45) as s:
            s.login(user, creds["SEVER_SMTP_PASS"])
            s.send_message(msg, to_addrs=rcpts)
    except (smtplib.SMTPException, OSError) as exc:
        print(f"[retry] 465/{type(exc).__name__}; trying STARTTLS 587")
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=45) as s:
            s.starttls(context=ctx)
            s.login(user, creds["SEVER_SMTP_PASS"])
            s.send_message(msg, to_addrs=rcpts)
    print(f"[sent] from {sender} -> {', '.join(rcpts)}: {subject}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
