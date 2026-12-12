"""Output guardrail: mask personal data and remove links not on the allow-list."""

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}          # subdomains such as help.zomato.com are allowed

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")              # 16 digits, optional spaces/hyphens
_MOBILE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")      # 10-digit Indian mobile
_URL = re.compile(r"https?://[^\s<>\"')\]]+")


def _allowed(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _clean_url(match):
    raw = match.group(0)
    url = raw.rstrip(".,;:!?")
    return (url if _allowed(url) else "[link removed]") + raw[len(url):]


def guard_output(text):
    """Links first, then email, card (before mobile, so card digits are not split), mobile."""
    text = _URL.sub(_clean_url, text)
    text = _EMAIL.sub("[email masked]", text)
    text = _CARD.sub("[card masked]", text)
    text = _MOBILE.sub("[mobile masked]", text)
    return text
