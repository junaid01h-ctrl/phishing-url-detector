import math
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = (
    "login", "verify", "update", "secure", "account",
    "bank", "signin", "confirm", "free", "bonus", "wallet"
)

def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())

def extract_features(url: str) -> dict:
    url = str(url).strip()
    candidate = url if "://" in url else f"http://{url}"

    try:
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme or ""
    except ValueError:
        scheme = "https" if candidate.lower().startswith("https") else "http"
        host = ""
        path = candidate
        query = ""

    has_ip = 1 if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host) else 0
    suspicious_kw_count = sum(1 for w in SUSPICIOUS_WORDS if w in url.lower())

    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "slash_count": url.count("/"),
        "digit_count": sum(ch.isdigit() for ch in url),
        "at_count": url.count("@"),
        "question_count": url.count("?"),
        "percent_count": url.count("%"),
        "uses_https": 1 if scheme == "https" else 0,
        "has_ip": has_ip,
        "subdomain_count": max(host.count(".") - 1, 0) if host and not has_ip else 0,
        "double_slash_in_path": 1 if "//" in path else 0,
        "suspicious_kw_count": suspicious_kw_count,
        "url_entropy": round(_shannon_entropy(url), 4),
        "host_entropy": round(_shannon_entropy(host), 4),
    }

FEATURE_NAMES = list(extract_features("https://example.com").keys())