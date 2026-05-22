import re
import requests
from bs4 import BeautifulSoup


def scan_webpage(url, timeout=10):

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        links = []
        for a in soup.find_all('a', href=True)[:20]:
            href = a['href']
            if href.startswith(('http://', 'https://')):
                links.append({
                    "url": href[:150],
                    "text": a.get_text(strip=True)[:100]
                })
        
        iframes = [
            iframe.get('src', '')[:150]
            for iframe in soup.find_all('iframe')
            if iframe.get('src')
        ][:5]
        
        external_scripts = []
        for script in soup.find_all('script', src=True)[:10]:
            src = script['src']
            if src.startswith(('http://', 'https://')):
                external_scripts.append(src[:150])
        
        meta_refresh = soup.find('meta', attrs={'http-equiv': 'refresh'})
        has_redirect = meta_refresh is not None
        
        is_suspicious = len(iframes) > 0 or len(external_scripts) > 5 or has_redirect
        
        return {
            "title": soup.title.string if soup.title and soup.title.string else "Нет заголовка",
            "links_count": len(links),
            "links_sample": links[:10],
            "has_iframes": len(iframes) > 0,
            "iframes": iframes,
            "external_scripts": external_scripts,
            "has_redirect": has_redirect,
            "is_suspicious": is_suspicious,
            "status": "success"
        }
        
    except requests.exceptions.Timeout:
        return {"error": "Timeout - страница не отвечает", "status": "failed"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Ошибка запроса: {str(e)[:100]}", "status": "failed"}
    except Exception as e:
        return {"error": f"Ошибка: {str(e)[:100]}", "status": "failed"}