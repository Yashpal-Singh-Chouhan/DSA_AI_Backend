"""Outgoing email (password resets) over plain SMTP, standard library only.

Configure on the server:
  SMTP_HOST, SMTP_PORT (587 = STARTTLS, 465 = SSL), SMTP_USER, SMTP_PASSWORD, SMTP_FROM
  APP_URL: the frontend's public URL, used to build links in emails.
Gmail works with an "app password". Locally, with no SMTP configured, emails are printed to the
console instead so the reset flow can still be tested.
"""

import os
import smtplib
import ssl
from email.message import EmailMessage

SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587") or 587)
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER).strip()
APP_URL = os.getenv("APP_URL", "https://dsa-ai-ruddy.vercel.app").rstrip("/")

CONFIGURED = bool(SMTP_HOST and SMTP_FROM)
DEV_CONSOLE = not CONFIGURED and not os.getenv("RENDER")
ENABLED = CONFIGURED or DEV_CONSOLE


def send(to: str, subject: str, text: str) -> None:
    if DEV_CONSOLE:
        print(f"\n[mailer:dev] To: {to}\nSubject: {subject}\n\n{text}\n")
        return
    if not CONFIGURED:
        return
    msg = EmailMessage()
    msg["From"] = SMTP_FROM
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(text)
    context = ssl.create_default_context()
    try:
        if SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=context, timeout=20) as s:
                if SMTP_USER:
                    s.login(SMTP_USER, SMTP_PASSWORD)
                s.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as s:
                s.starttls(context=context)
                if SMTP_USER:
                    s.login(SMTP_USER, SMTP_PASSWORD)
                s.send_message(msg)
    except Exception as e:  # never surface mail failures to the requester (no account enumeration)
        print(f"[mailer] failed to send to {to}: {type(e).__name__}: {e}")


def send_password_reset(to: str, name: str, token: str) -> None:
    link = f"{APP_URL}/reset-password?token={token}"
    send(
        to,
        "Reset your DSA AI Coach password",
        f"Hi {name},\n\n"
        f"Someone (hopefully you) asked to reset your DSA AI Coach password.\n"
        f"Open this link within 30 minutes to choose a new one:\n\n{link}\n\n"
        f"If you didn't ask for this, you can ignore this email: your password stays the same.\n\n"
        f"- Madhav, your DSA mentor",
    )
