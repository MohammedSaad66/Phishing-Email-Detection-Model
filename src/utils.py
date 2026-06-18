import re
from urllib.parse import urlparse
import pandas as pd

SUSPICIOUS_KEYWORDS = [
    'verify', 'account', 'login', 'update', 'click', 'password', 'bank', 'security', 'urgent', 'confirm'
]

URL_REGEX = re.compile(r'https?://[^\s]+', re.IGNORECASE)
IP_REGEX = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')

def extract_url_list(text: str):
    if not isinstance(text, str):
        return []
    return URL_REGEX.findall(text)

def url_has_ip(url: str) -> bool:
    return bool(IP_REGEX.search(url))

def domain_from_url(url: str) -> str:
    try:
        p = urlparse(url)
        return p.netloc.lower()
    except Exception:
        return ''

def count_suspicious_tld(url: str) -> int:
    suspicious_extensions = ['.zip', '.exe', '.scr', '.rar']
    return sum(1 for t in suspicious_extensions if url.lower().endswith(t))

def count_suspicious_keywords(text: str) -> int:
    if not isinstance(text, str):
        return 0
    txt = text.lower()
    return sum(txt.count(k) for k in SUSPICIOUS_KEYWORDS)

def extract_url_features_from_text(text: str) -> dict:
    urls = extract_url_list(text)
    features = {
        'url_count': len(urls),
        'has_ip_in_url': 0,
        'num_unique_domains': 0,
        'suspicious_tld_count': 0,
        'has_at_symbol': 0,
        'suspicious_keyword_count': count_suspicious_keywords(text)
    }
    domains = set()
    for u in urls:
        if url_has_ip(u):
            features['has_ip_in_url'] = 1
        d = domain_from_url(u)
        if d:
            domains.add(d)
        features['suspicious_tld_count'] += count_suspicious_tld(u)
        if '@' in u:
            features['has_at_symbol'] = 1
    features['num_unique_domains'] = len(domains)
    return features

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.strip() for c in df.columns})
    if 'label' not in df.columns or 'text' not in df.columns:
        raise ValueError("CSV must contain 'label' and 'text' columns")
    return df
