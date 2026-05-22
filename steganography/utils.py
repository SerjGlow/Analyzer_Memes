"""Вспомогательные функции для стегоанализа"""

import numpy as np
#import cv2


def calculate_smoothness(group):
    """
    Вычисляет 'шумность' (вариацию) группы пикселей.
    Чем больше вариация, тем более 'шумной' считается группа.
    
    Args:
        group: массив значений пикселей
    
    Returns:
        float: значение вариации
    """
    return np.sum(np.abs(np.diff(group)))


def flip_lsb(val):
    """
    Инвертирует наименее значащий бит значения (функция F1 в RS-анализе).
    Используется для модификации пикселей при анализе.
    
    Args:
        val: значение пикселя (0-255)
    
    Returns:
        int: значение с инвертированным LSB
    """
    return val ^ 1  # XOR с 1 инвертирует последний бит


def flip_lsb_safe(val, invert=False):
    """
    Безопасная инверсия LSB с учётом граничных значений (0 и 255).
    Используется для ±1 кодирования.
    
    Args:
        val: значение пикселя (0-255)
        invert: флаг обратной инверсии
    
    Returns:
        int: модифицированное значение
    """
    if val == 0:
        return 1
    if val == 255:
        return 254
    if invert:
        return val - 1 if val & 1 else val + 1
    return val + 1 if val & 1 else val - 1


def calculate_lsb_distribution(img):
    """
    Вычисляет распределение LSB по цветовым каналам.
    
    Args:
        img: изображение в формате OpenCV (BGR)
    
    Returns:
        dict: распределение LSB по каналам
    """
    lsb_distribution = []
    for ch in range(3):
        channel = img[:, :, ch]
        lsb_channel = channel & 1
        ones_ratio = float(np.sum(lsb_channel)) / lsb_channel.size
        lsb_distribution.append(ones_ratio)
    
    return {
        "red": round(float(lsb_distribution[2]), 3),
        "green": round(float(lsb_distribution[1]), 3),
        "blue": round(float(lsb_distribution[0]), 3)
    }