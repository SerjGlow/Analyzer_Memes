import numpy as np
import cv2
from scipy.stats import chi2


def chi_square_attack(image_path):

    img = cv2.imread(image_path)
    if img is None:
        return None
    
    results = {}
    channel_names = ['blue', 'green', 'red']
    
    for ch_idx, ch_name in enumerate(channel_names):
        channel = img[:, :, ch_idx].flatten()
        
        hist = np.bincount(channel, minlength=256)
        
        chi_square_values = []
        
        for k in range(128):
            observed = hist[2 * k]
            expected = (hist[2 * k] + hist[2 * k + 1]) / 2
            
            if expected > 0:
                chi_square = ((observed - expected) ** 2) / expected
                chi_square_values.append(chi_square)
        
        total_chi_square = sum(chi_square_values)
        degrees_freedom = len(chi_square_values) - 1 if len(chi_square_values) > 1 else 1
        total_p_value = 1 - chi2.cdf(total_chi_square, degrees_freedom) if total_chi_square > 0 else 1

        is_suspicious = total_p_value > 0.7
        
        results[ch_name] = {
            "chi_square": round(total_chi_square, 3),
            "p_value": round(total_p_value, 3),
            "is_suspicious": is_suspicious,
            "degree_of_freedom": degrees_freedom,
            "interpretation": "Подозрение на стенографию" if is_suspicious else "Статистически нормально"
        }
    
    p_values = [r["p_value"] for r in results.values()]
    avg_p_value = np.mean(p_values)
    suspicious_channels = sum(
        1 for p in p_values if p > 0.8
    )
    overall_suspicious = suspicious_channels >= 2
    
    return {
        "channels": results,
        "overall_p_value": round(avg_p_value, 3),
        "overall_suspicious": overall_suspicious,
        "interpretation": "⚠️ Статистические аномалии обнаружены" if overall_suspicious else "✅ Статистических аномалий нет"
    }