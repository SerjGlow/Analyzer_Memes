import numpy as np
import cv2
from .utils import calculate_smoothness, flip_lsb, flip_lsb_safe


def flip_lsb_positive(value):

    if value % 2 == 0:
        return min(value + 1, 255)

    return value - 1

def flip_lsb_negative(value):

    if value % 2 == 0:
        return max(value - 1, 0)

    return min(value + 1, 255)

def apply_mask(group, mask):

    transformed = group.copy()

    for i, m in enumerate(mask):

        if m == 1:
            transformed[i] = flip_lsb_positive(
                transformed[i]
            )

        elif m == -1:
            transformed[i] = flip_lsb_negative(
                transformed[i]
            )

    return transformed

def discrimination(group):

    total = 0

    for i in range(len(group) - 1):
        total += abs(
            int(group[i]) -
            int(group[i + 1])
        )

    return total

def classify_group(group, mask):

    original = discrimination(group)

    flipped = discrimination(
        apply_mask(group, mask)
    )

    if flipped > original:
        return "R"

    if flipped < original:
        return "S"

    return "U"

def calculate_rs_statistics(image_path, mask=None, group_size=4, use_safe_flip=False):
    if mask is None:
        mask = [1, 0, 0, 1]
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    max_size = 300
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        gray = cv2.resize(gray, (new_w, new_h))
        h, w = gray.shape
    
    flip_func = flip_lsb_safe if use_safe_flip else flip_lsb
    
    count_R = 0
    count_S = 0
    count_U = 0
    total_groups = 0
    
    max_groups = 1000
    step = group_size
    groups_collected = 0
    
    groups = []
    for y in range(0, h, step):
        for x in range(0, w - group_size, step):
            block = gray[y:y+group_size, x:x+group_size].flatten()
            if len(block) >= len(mask):
                groups.append(block[:len(mask)])
                groups_collected += 1
                if groups_collected >= max_groups:
                    break
        if groups_collected >= max_groups:
            break
    
    for original_block in groups:
        modified_block = original_block.copy()
        for i in range(len(mask)):
            if mask[i] == 1:
                modified_block[i] = flip_func(modified_block[i])
        
        f_original = calculate_smoothness(original_block)
        f_modified = calculate_smoothness(modified_block)
        
        if f_modified > f_original:
            count_S += 1
        elif f_modified < f_original:
            count_R += 1
        else:
            count_U += 1
        
        total_groups += 1
    
    if total_groups == 0:
        return None
    
    return {
        "regular": round((count_R / total_groups) * 100, 2),
        "singular": round((count_S / total_groups) * 100, 2),
        "unusable": round((count_U / total_groups) * 100, 2),
        "r_minus_s": round((count_R - count_S) / total_groups * 100, 2),
        "total_groups": total_groups
    }


def estimate_hidden_message_length(rm, sm, rm_inv, sm_inv):
    """Оценка длины скрытого сообщения"""
    d0 = (rm - sm)
    d1 = (rm_inv - sm_inv)
    
    if abs(d0 - d1) > 0.001:
        estimated = max(0, min(1, (d0 - d1) / (2 * d0 - 2 * d1 + 0.001)))
    else:
        estimated = 0
    
    return round(estimated, 4)


def rs_analysis(image_path, use_negative_mask=True):
    """
    Полный RS-анализ - БЫСТРАЯ ВЕРСИЯ
    """
    print("  RS-анализ: начало")
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        max_size = 200
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h))
            print(f"  RS-анализ: размер {new_w}x{new_h}")
        
        total_pixels = gray.size
        sample_size = min(total_pixels, 20000)
        indices = np.random.choice(total_pixels, sample_size, replace=False)
        channel = gray.flatten()[indices]
        
        mask = [1, 0, 0, 1]
        
        groups = []
        for i in range(0, len(channel) - 3, 4):
            if i + 3 < len(channel):
                groups.append(channel[i:i+4])
                if len(groups) >= 500: 
                    break
        
        print(f"  RS-анализ: анализируем {len(groups)} групп")
        
        rm, sm = 0, 0
        
        for group in groups:
            if len(group) != 4:
                continue
            
            mod_group = group.copy()
            for i in range(4):
                if mask[i] == 1:
                    mod_group[i] = flip_lsb_safe(mod_group[i])
            
            f_orig = calculate_smoothness(group)
            f_mod = calculate_smoothness(mod_group)
            
            if f_mod < f_orig:
                rm += 1
            elif f_mod > f_orig:
                sm += 1
        
        total = len(groups)
        if total == 0:
            return None
            
        rm = rm / total
        sm = sm / total
        
        rm_inv, sm_inv = 0, 0
        
        for group in groups:
            inv_group = np.array([flip_lsb_safe(int(x)) for x in group])
            
            mod_inv_group = inv_group.copy()
            for i in range(4):
                if mask[i] == 1:
                    mod_inv_group[i] = flip_lsb_safe(mod_inv_group[i])
            
            f_orig_inv = calculate_smoothness(inv_group)
            f_mod_inv = calculate_smoothness(mod_inv_group)
            
            if f_mod_inv < f_orig_inv:
                rm_inv += 1
            elif f_mod_inv > f_orig_inv:
                sm_inv += 1
        
        rm_inv = rm_inv / total
        sm_inv = sm_inv / total
        
        estimated = estimate_hidden_message_length(rm, sm, rm_inv, sm_inv)
        r_minus_s = (rm - sm) * 100
        
        print(f"  RS-анализ: скрытых данных {estimated*100:.1f}%")
        
        return {
            "average_hidden_ratio": estimated,
            "hidden_data_detected": estimated > 0.05,
            "regular_percent": round(rm * 100, 2),
            "singular_percent": round(sm * 100, 2),
            "r_minus_s": round(r_minus_s, 2),
            "overall_verdict": "⚠️ Обнаружены признаки стенографии" if estimated > 0.05 else "✅ Аномалий не обнаружено",
            "channels": {
                "gray": {
                    "regular_m": round(rm * 100, 2),
                    "singular_m": round(sm * 100, 2),
                    "estimated_length": estimated,
                    "has_hidden_data": estimated > 0.05,
                    "simple_verdict": "⚠️ Подозрение на стенографию" if abs(r_minus_s) < 5 else "✅ Вероятно чистое изображение" if r_minus_s > 15 else "⚡ Требуется дополнительный анализ"
                }
            }
        }
        
    except Exception as e:
        print(f"  RS-анализ ошибка: {e}")
        return {
            "average_hidden_ratio": 0,
            "hidden_data_detected": False,
            "error": str(e),
            "overall_verdict": "❌ Ошибка при выполнении RS-анализа"
        }


def simple_rs_check(image_path):
    try:
        stats = calculate_rs_statistics(image_path, mask=[1, 0, 0, 1], use_safe_flip=False)
        
        if stats is None:
            return None
        
        r_minus_s = stats["r_minus_s"]
        
        if abs(r_minus_s) < 5:
            verdict = "⚠️ Высокая вероятность наличия скрытых данных"
            risk = "high"
        elif r_minus_s > 15:
            verdict = "✅ Изображение выглядит чистым"
            risk = "low"
        else:
            verdict = "⚡ Результат неоднозначный, требуется детальный анализ"
            risk = "medium"
        
        return {
            "regular_percent": stats["regular"],
            "singular_percent": stats["singular"],
            "r_minus_s": r_minus_s,
            "verdict": verdict,
            "risk_level": risk
        }
    except Exception as e:
        print(f"Simple RS check error: {e}")
        return {
            "regular_percent": 0,
            "singular_percent": 0,
            "r_minus_s": 0,
            "verdict": "❌ Ошибка анализа",
            "risk_level": "unknown"
        }


def get_rs_verdict(r_minus_s):
    if abs(r_minus_s) < 5:
        return {
            "verdict": "⚠️ Высокая вероятность наличия скрытых данных",
            "risk_level": "high",
            "color": "danger"
        }
    elif r_minus_s > 15:
        return {
            "verdict": "✅ Изображение выглядит чистым",
            "risk_level": "low",
            "color": "success"
        }
    else:
        return {
            "verdict": "⚡ Результат неоднозначный, требуется детальный анализ",
            "risk_level": "medium",
            "color": "warning"
        }