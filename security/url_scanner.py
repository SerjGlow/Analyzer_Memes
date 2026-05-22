import re


SUSPICIOUS_PATTERNS = [
    # Сервисы сокращения ссылок
    r'bit\.ly|tinyurl|goo\.gl|short\.link|is\.gd|ow\.ly|buff\.ly',
    # Подозрительные домены
    r'(-|\.)xyz|\.top|\.club|\.work|\.click|\.download|\.zip|\.tk|\.ml',
    # URL-кодирование (обфускация)
    r'%[0-9A-Fa-f]{2}',
    # Фишинговые ключевые слова
    r'login|verify|secure|account|update|confirm|signin|auth',
    # Крипто-мошенничество
    r'bitcoin|wallet|crypto|mining|airdrop|giveaway|free',
    # Подозрительные параметры
    r'redirect=|next=|return=|callback=|callback='
]


def check_url_safety(url):
    url_lower = url.lower()
    matched = []
    
    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, url_lower, re.IGNORECASE):
            matched.append(pattern)
    
    return len(matched) > 0, matched


def extract_urls_from_text(text, limit=10):
    url_pattern = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+(?:/[^\s<>"\']*)?'
    urls = re.findall(url_pattern, text, re.IGNORECASE)
    urls = list(dict.fromkeys(urls))[:limit]
    
    results = []
    for url in urls:
        is_suspicious, patterns = check_url_safety(url)
        results.append({
            "url": url[:150],
            "is_suspicious": is_suspicious,
            "suspicious_patterns": patterns[:3] if patterns else []
        })
    
    return results