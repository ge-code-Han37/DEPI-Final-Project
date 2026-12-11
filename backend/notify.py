"""Transactional email for the SANO web app (SMTP, standard library only).

Configure delivery with environment variables::

    SANO_SMTP_HOST=smtp.example.com
    SANO_SMTP_PORT=587                # 465 enables implicit TLS
    SANO_SMTP_USER=apikey
    SANO_SMTP_PASSWORD=...
    SANO_SMTP_FROM="Sano <no-reply@example.com>"
    SANO_SMTP_TLS=0                   # optional: disable STARTTLS

Without a host configured the app stays fully usable: the reset link is
printed to the server console instead of being emailed, so the operator of a
local install can still complete a reset.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


def smtp_configured():
    return bool(os.environ.get("SANO_SMTP_HOST"))


def _sender():
    return os.environ.get("SANO_SMTP_FROM") or os.environ.get(
        "SANO_SMTP_USER"
    ) or "no-reply@sano.local"


def send_reset_email(to_email, reset_url, minutes=30):
    """Send the reset link. Returns True when the message was handed to SMTP."""
    host = os.environ.get("SANO_SMTP_HOST")
    if not host:
        return False
    port = int(os.environ.get("SANO_SMTP_PORT") or 587)
    user = os.environ.get("SANO_SMTP_USER") or ""
    password = os.environ.get("SANO_SMTP_PASSWORD") or ""

    message = EmailMessage()
    message["Subject"] = "Reset your Sano password"
    message["From"] = _sender()
    message["To"] = to_email
    message.set_content(
        "Someone asked to reset the password for your Sano account.\n\n"
        f"Open this link to choose a new password (valid {minutes} minutes):\n"
        f"{reset_url}\n\n"
        "If this was not you, you can ignore this message; your password "
        "has not changed.\n\n"
        "Sano is a supportive AI companion, not emergency care. If you are "
                "in crisis, call 16328 (mental health hotline) or 123 (ambulance), "
                "or your local emergency line."
    )

    context = ssl.create_default_context()
    if port == 465:
        smtp = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
    else:
        smtp = smtplib.SMTP(host, port, timeout=15)
    with smtp:
        if port != 465 and os.environ.get("SANO_SMTP_TLS", "1") != "0":
            smtp.starttls(context=context)
        if user:
            smtp.login(user, password)
        smtp.send_message(message)
    return True
