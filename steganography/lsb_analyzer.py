"""LSB-анализ для обнаружения скрытых данных"""

import numpy as np
import cv2
import random
from .utils import calculate_lsb_distribution
from .rs_analyzer import simple_rs_check, rs_analysis
from .chi_square import chi_square_attack


def generate_recommendation(risk_score, chi_square_results, rs_results):
    """Генерация рекомендаций на основе анализа"""
    recommendations = []
    
    if risk_score > 0.5:
        recommendations.append("⚠️ Высокая вероятность наличия скрытых данных")
    
    if chi_square_results and chi_square_results.get("overall_p_value", 0) > 0.7:
        recommendations.append("📊 χ²-тест показал статистически значимые аномалии в распределении цветов")
    
    if rs_results and rs_results.get("hidden_data_detected"):
        hidden_ratio = rs_results.get("average_hidden_ratio", 0)
        recommendations.append(f"🔍 RS-анализ детектирует скрытое сообщение (оценка: {hidden_ratio*100:.1f}% от вместимости)")
    
    if not recommendations:
        recommendations.append("✅ Статистических аномалий не обнаружено")
    
    return recommendations


def extract_lsb_text(image_path, use_random_sampling=False, max_samples=30000):
    """
    Извлечение скрытого текста из LSB изображения.
    
    Args:
        image_path: путь к изображению
        use_random_sampling: использовать ли случайную выборку (для RandomLSB)
        max_samples: максимальное количество пикселей для анализа
    
    Returns:
        str: извлеченный текст или None
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    height, width, channels = img.shape
    total_pixels = height * width * channels
    
    max_samples = min(total_pixels, max_samples)
    
    if use_random_sampling:
        random.seed(42)
        pixel_indices = list(range(total_pixels))
        random.shuffle(pixel_indices)
        pixel_indices = pixel_indices[:max_samples]
    else:
        pixel_indices = range(max_samples)
    
    binary_data = ""
    extracted_chars = []
    
    for idx in pixel_indices:
        pixel_idx = idx // channels
        ch = idx % channels
        row = pixel_idx // width
        col = pixel_idx % width
        
        if row >= height or col >= width:
            continue
        
        pixel_value = int(img[row, col, ch])
        lsb = pixel_value & 1
        binary_data += str(lsb)
        
        if len(binary_data) == 8:
            try:
                char_code = int(binary_data, 2)
                if char_code == 0:  # Конец сообщения
                    break
                if 32 <= char_code <= 126:  # Печатные ASCII символы
                    extracted_chars.append(chr(char_code))
            except:
                pass
            binary_data = ""
        
        if len(extracted_chars) > 500:  # Ограничиваем длину
            break
    
    extracted_text = ''.join(extracted_chars)
    return extracted_text if extracted_text else None


def analyze_lsb_anomalies(image_path):
    """
    Комплексный анализ LSB-аномалий.
    Объединяет базовый LSB-анализ, χ²-тест и RS-анализ.
    
    Args:
        image_path: путь к изображению
    
    Returns:
        dict: результаты анализа
    """
    img = cv2.imread(image_path)
    if img is None:
        return {"anomaly_detected": False, "message": "Не удалось загрузить изображение"}
    
    # 1. Базовый анализ распределения LSB
    lsb_dist = calculate_lsb_distribution(img)
    avg_ones = np.mean(list(lsb_dist.values()))
    distance_from_random = abs(avg_ones - 0.5)

    # Чем БЛИЖЕ к 50%, тем подозрительнее для LSB-стеганографии
    basic_anomaly_score = max(
        0,
        1 - (distance_from_random * 20)
    )
    basic_anomaly_score = min(1.0, basic_anomaly_score)
        
    # 2. Упрощенный RS-анализ (быстрый)
    rs_simple = simple_rs_check(image_path)
    
    # 3. Полный RS-анализ
    rs_full = rs_analysis(image_path)
    
    # 4. χ²-тест
    chi_sq = chi_square_attack(image_path)
    
    # Комбинированная оценка риска
    risk_score = basic_anomaly_score
    
    if chi_sq and chi_sq.get("overall_suspicious"):
        risk_score += 0.3
    
    if rs_full and rs_full.get("hidden_data_detected"):
        risk_score += 0.4
    
    final_score = min(1.0, risk_score)
    
    # Генерация вердикта
    if final_score > 0.6:
        verdict_level = "danger"
        verdict_text = "⚠️ ВЫСОКАЯ ВЕРОЯТНОСТЬ стенографии!"
    elif final_score > 0.3:
        verdict_level = "warning"
        verdict_text = "⚡ Обнаружены признаки скрытых данных"
    else:
        verdict_level = "safe"
        verdict_text = "✅ Серьезных аномалий не обнаружено"
    
    return {
        "anomaly_detected": final_score > 0.3,
        "risk_score": round(final_score, 3),
        "basic_anomaly": round(basic_anomaly_score, 3),
        "lsb_distribution": lsb_dist,
        "rs_simple": rs_simple,
        "rs_full": rs_full,
        "chi_square": chi_sq,
        "verdict_level": verdict_level,
        "verdict_text": verdict_text,
        "recommendation": generate_recommendation(final_score, chi_sq, rs_full)
    }