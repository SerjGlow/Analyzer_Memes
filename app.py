import os
import re
import hashlib
import time
import threading
import requests
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from steganography.lsb_analyzer import analyze_lsb_anomalies, extract_lsb_text
from steganography.rs_analyzer import rs_analysis, simple_rs_check
from steganography.chi_square import chi_square_attack
from ocr.easyocr_engine import extract_text_from_image, is_ocr_available
from security.url_scanner import extract_urls_from_text
from security.web_scanner import scan_webpage

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['SECRET_KEY'] = 'meme-analyzer-secret-key-2024'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

scan_status = {}

def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(element) for element in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    else:
        return obj

def extract_hidden_messages(image_path):
    """Извлечение скрытых сообщений из LSB"""
    hidden_seq = extract_lsb_text(image_path, use_random_sampling=False)
    hidden_rand = extract_lsb_text(image_path, use_random_sampling=True)
    
    result = {}
    if hidden_seq:
        result["sequential"] = hidden_seq[:500]
    if hidden_rand and hidden_rand != hidden_seq:
        result["random_lsb"] = hidden_rand[:500]
    
    return result


def generate_final_verdict(lsb_results, rs_results, chi_sq_results, hidden_messages, suspicious_urls):
    """Генерация итогового вердикта"""
    risk_score = 0
    warnings = []
    
    lsb_score = lsb_results.get("risk_score", 0)

    if lsb_score > 0.7:
        risk_score += 20
        warnings.append("🔴 LSB-анализ выявил статистические аномалии")

    elif lsb_score > 0.4:
        risk_score += 10
        warnings.append("⚡ LSB-анализ показывает подозрительное распределение")

    if rs_results and rs_results.get("hidden_data_detected"):

        hidden_ratio = rs_results.get("average_hidden_ratio", 0)

        if hidden_ratio > 0.25:
            risk_score += 35
        elif hidden_ratio > 0.1:
            risk_score += 20
        else:
            risk_score += 10

        warnings.append(
            f"🔬 RS-анализ: предполагаемый объём скрытых данных {hidden_ratio*100:.1f}%"
        )

    if chi_sq_results and chi_sq_results.get("overall_suspicious"):
        risk_score += 20
        warnings.append("📈 χ²-тест выявил аномальное распределение LSB")

    if hidden_messages:

        text_length = sum(len(v) for v in hidden_messages.values())

        if text_length > 50:
            risk_score += 35
        elif text_length > 10:
            risk_score += 20
        else:
            risk_score += 10

        warnings.append("📨 Обнаружены потенциальные скрытые сообщения")

    if suspicious_urls:
        risk_score += min(15, len(suspicious_urls) * 5)

        warnings.append(
            f"🔗 Найдено подозрительных URL: {len(suspicious_urls)}"
        )
    
    if risk_score >= 60:
        verdict_type = "danger"
        verdict_text = "⚠️ ВЫСОКИЙ РИСК: Обнаружены множественные признаки стенографии!"
    elif risk_score >= 30:
        verdict_type = "warning"
        verdict_text = "⚡ СРЕДНИЙ РИСК: Есть подозрения на скрытые данные"
    else:
        verdict_type = "safe"
        verdict_text = "✅ НИЗКИЙ РИСК: Серьезных аномалий не обнаружено"

    risk_score = min(100, max(0, risk_score))

    return {
        "type": verdict_type,
        "text": verdict_text,
        "risk_score": risk_score,
        "warnings": warnings
    }


def run_analysis(scan_id, saved_path, scan_social, image_url):
    print(f"🔥 run_analysis ВЫЗВАНА для {scan_id}")
    
    scan_status[scan_id] = {
        "percent": 0,
        "current_stage": "Запуск анализа...",
        "completed": False
    }
    print(f"   Начальный статус установлен")
    
    try:
        stages = [
            {"name": "Загрузка и подготовка изображения", "weight": 5, "status": "pending"},
            {"name": "LSB-анализ", "weight": 20, "status": "pending"},
            {"name": "χ²-тест (хи-квадрат)", "weight": 20, "status": "pending"},
            {"name": "RS-стегоанализ", "weight": 25, "status": "pending"},
            {"name": "OCR извлечение текста", "weight": 20, "status": "pending"},
            {"name": "Сканирование URL и ссылок", "weight": 10, "status": "pending"}
        ]
        
        total_weight = sum(s["weight"] for s in stages)
        completed_weight = 0
        results = {}
        
        start_time = time.time()
        

        def update_progress(stage_index, status):
            nonlocal completed_weight
            stages[stage_index]["status"] = status
            
            if status == "completed":
                completed_weight += stages[stage_index]["weight"]
            
            percent = (completed_weight / total_weight) * 100

            print(f"📊 ПРОГРЕСС: {percent:.1f}% - {stages[stage_index]['name']} - {status}")
            
            scan_status[scan_id] = {
                "percent": round(percent, 1),
                "current_stage": stages[stage_index]["name"],
                "stage_index": stage_index,
                "total_stages": len(stages),
                "stages": stages.copy(),
                "eta": "0 сек",
                "elapsed": round(time.time() - start_time, 1)
            }

            print(f"   scan_status[{scan_id}] обновлен: {scan_status[scan_id]['percent']}%")
            
            elapsed = time.time() - start_time
            if completed_weight > 0:
                time_per_percent = elapsed / completed_weight
                remaining_seconds = time_per_percent * (total_weight - completed_weight)
                remaining_minutes = int(remaining_seconds // 60)
                remaining_seconds = int(remaining_seconds % 60)
                eta_text = f"{remaining_minutes} мин {remaining_seconds} сек"
            else:
                eta_text = "Ожидание..."
            
            scan_status[scan_id] = {
                "percent": round(percent, 1),
                "current_stage": stages[stage_index]["name"],
                "stage_index": stage_index,
                "total_stages": len(stages),
                "stages": stages.copy(),
                "eta": eta_text,
                "elapsed": round(elapsed, 1)
            }
        
        update_progress(0, "running")
        time.sleep(0.3)
        update_progress(0, "completed")
        
        update_progress(1, "running")
        results["lsb_analysis"] = analyze_lsb_anomalies(saved_path)
        results["hidden_messages"] = extract_hidden_messages(saved_path)
        update_progress(1, "completed")
        
        update_progress(2, "running")
        results["chi_square_analysis"] = chi_square_attack(saved_path)
        update_progress(2, "completed")
        
        update_progress(3, "running")
        try:
            print("Запуск RS-стегоанализа...")
            results["rs_analysis"] = rs_analysis(saved_path)
            print(f"RS-анализ завершен: скрытые данные = {results['rs_analysis'].get('hidden_data_detected', False)}")
        except Exception as e:
            print(f"Ошибка RS-стегоанализа: {e}")
            results["rs_analysis"] = {
                "average_hidden_ratio": 0,
                "hidden_data_detected": False,
                "error": str(e),
                "overall_verdict": "❌ Ошибка при выполнении RS-анализа"
            }
        update_progress(3, "completed")
        
        update_progress(4, "running")
        try:
            print("Запуск OCR...")
            results["ocr_texts"] = extract_text_from_image(saved_path, timeout_seconds=30)
            print(f"OCR завершен: найдено {len(results['ocr_texts'])} текстов")
        except Exception as e:
            print(f"Ошибка OCR: {e}")
            results["ocr_texts"] = []
        update_progress(4, "completed")
        
        update_progress(5, "running")
        all_text = " ".join([item["text"] for item in results.get("ocr_texts", [])])
        results["hidden_urls"] = extract_urls_from_text(all_text, limit=10)
        
        if scan_social and image_url:
            base_url = re.match(r'https?://[^/]+', image_url)
            if base_url:
                results["source_url_scan"] = scan_webpage(base_url.group(0))
        
        update_progress(5, "completed")
        
        suspicious_urls = [u for u in results.get("hidden_urls", []) if u.get("is_suspicious")]
        results["verdict"] = generate_final_verdict(
            results.get("lsb_analysis", {}),
            results.get("rs_analysis", {}),
            results.get("chi_square_analysis", {}),
            results.get("hidden_messages", {}),
            suspicious_urls
        )
        
        filename_only = os.path.basename(saved_path)
        results["image_path"] = f"/uploads/{filename_only}"
        
        results["hidden_message_sequential"] = results.get("hidden_messages", {}).get("sequential")
        results["hidden_message_random_lsb"] = results.get("hidden_messages", {}).get("random_lsb")
        
        scan_status[scan_id] = {
            "percent": 100,
            "current_stage": "Анализ завершен",
            "stage_index": len(stages),
            "total_stages": len(stages),
            "stages": stages,
            "eta": "0 сек",
            "elapsed": round(time.time() - start_time, 1),
            "results": results,
            "completed": True
        }
        
    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()
        scan_status[scan_id] = {
            "percent": 0,
            "error": str(e),
            "completed": False
        }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/analyze', methods=['POST'])
def analyze():
    image_file = request.files.get('image')
    image_url = request.form.get('image_url')
    scan_social = request.form.get('scan_social') == 'on'
    
    scan_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:16]
    saved_path = None
    
    if image_file and image_file.filename:
        filename = secure_filename(image_file.filename)
        name, ext = os.path.splitext(filename)
        unique_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        filename = f"{name}_{unique_id}{ext}"
        saved_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image_file.save(saved_path)
        
    elif image_url and image_url.strip():
        try:
            response = requests.get(image_url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
            if response.status_code == 200:
                content_type = response.headers.get("Content-Type", "").lower()

                if "png" in content_type:
                    ext = ".png"
                elif "webp" in content_type:
                    ext = ".webp"
                elif "gif" in content_type:
                    ext = ".gif"
                else:
                    ext = ".jpg"

                filename = hashlib.md5(image_url.encode()).hexdigest() + ext

                saved_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                with open(saved_path, 'wb') as f:
                    f.write(response.content)
        except Exception as e:
            return render_template('result.html', error=f"Ошибка загрузки: {str(e)}")
    
    if not saved_path or not os.path.exists(saved_path):
        return render_template('result.html', error="Необходимо загрузить изображение или указать URL")
    
    thread = threading.Thread(target=run_analysis, args=(scan_id, saved_path, scan_social, image_url))
    thread.daemon = True
    thread.start()
    
    return render_template('progress.html', scan_id=scan_id)


@app.route('/progress/<scan_id>')
def get_progress(scan_id):
    print(f"🔍 Запрос прогресса для {scan_id}")
    status = scan_status.get(scan_id, {"percent": 0, "current_stage": "Инициализация..."})
    print(f"   Статус: {status.get('percent')}%, completed={status.get('completed')}")
    status_clean = convert_numpy_types(status)
    return jsonify(status_clean)



@app.route('/result/<scan_id>')
def get_result(scan_id):
    status = scan_status.get(scan_id, {})
    if status.get("completed") and status.get("results"):
        return render_template('result.html', result=status["results"], image_path=status["results"].get("image_path"))
    elif status.get("error"):
        return render_template('result.html', error=status["error"])
    else:
        return render_template('progress.html', scan_id=scan_id)


if __name__ == '__main__':

    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        print("\n" + "="*60)
        print("🚀 Meme Analyzer v3.0 - Расширенный стегоанализ")
        print("="*60)
        print(f"📁 Загрузки: {app.config['UPLOAD_FOLDER']}")
        print(f"🌐 Откройте: http://127.0.0.1:5000")
        print("="*60 + "\n")
        print("Доступные методы анализа:")
        print("  • LSB-анализ (распределение НЗБ)")
        print("  • χ²-тест (хи-квадрат)")
        print("  • RS-стегоанализ (Regular/Singular)")
        print("  • OCR извлечение текста")
        print("  • Сканирование вредоносных URL")
        print("="*60 + "\n")

    app.run(debug=True, host='127.0.0.1', port=5000)