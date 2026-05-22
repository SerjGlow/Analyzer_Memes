import os
import threading
import time
import cv2
import sys

# Глобальный экземпляр reader
_reader = None
_loading = False
_loading_lock = threading.Lock()


def get_reader():
    global _reader, _loading
    
    if _reader is not None:
        return _reader
    
    with _loading_lock:
        if _loading:
            print("Ожидание завершения загрузки моделей...")
            return None
        
        if _reader is None:
            _loading = True
            print("=" * 50)
            print("🔄 Загрузка моделей TorchfreeEasyOCR...")
            print("=" * 50)
            
            try:
                import torchfree_ocr as easyocr
                _reader = easyocr.Reader(['ru', 'en'])
                print("✅ TorchfreeEasyOCR модели успешно загружены!")
            except ImportError as e:
                print(f"❌ Ошибка импорта: {e}")
                print("Установите: pip install torchfree-ocr")
                _reader = None
            except Exception as e:
                print(f"❌ Ошибка загрузки моделей: {e}")
                _reader = None
            finally:
                _loading = False
    
    return _reader


def resize_image_for_ocr(image_path, max_size=800):
    img = cv2.imread(image_path)
    if img is None:
        return image_path
    
    height, width = img.shape[:2]
    
    if max(height, width) > max_size:
        scale = max_size / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        temp_path = image_path.replace('.', f'_resized_{max_size}.')
        cv2.imwrite(temp_path, resized)
        print(f"Изображение уменьшено: {width}x{height} -> {new_width}x{new_height}")
        return temp_path
    
    return image_path


def extract_text_from_image(image_path, timeout_seconds=10):
    if not os.path.exists(image_path):
        print(f"Файл не найден: {image_path}")
        return []
    
    try:
        file_size = os.path.getsize(image_path) / (1024 * 1024)
        if file_size > 5:
            print(f"Файл слишком большой ({file_size:.1f}MB), пропускаем OCR")
            return []
    except Exception as e:
        print(f"Ошибка проверки размера: {e}")
        return []
    
    reader = get_reader()
    if reader is None:
        print("OCR reader не инициализирован, пропускаем OCR")
        return []
    
    start_time = time.time()
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            print("Не удалось прочитать изображение")
            return []
        
        height, width = img.shape[:2]
        if max(height, width) > 600:
            scale = 600 / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            print(f"Изображение уменьшено: {width}x{height} -> {new_width}x{new_height}")
        
        result = []
        
        def run_ocr():
            nonlocal result
            try:
                result = reader.readtext(img, detail=0, paragraph=False)
            except Exception as e:
                print(f"TorchfreeEasyOCR ошибка: {e}")
                result = []
        
        print("Запуск OCR...")
        thread = threading.Thread(target=run_ocr)
        thread.daemon = True
        thread.start()
        thread.join(timeout=timeout_seconds)
        
        if thread.is_alive():
            print(f"OCR timeout после {timeout_seconds} секунд")
            return []
        
        elapsed = time.time() - start_time
        print(f"OCR завершен за {elapsed:.1f} секунд")
        
        extracted_texts = []
        seen_texts = set()
        
        if result and isinstance(result, list):
            for text in result:
                if text and isinstance(text, str):
                    clean_text = ' '.join(text.split())
                    if clean_text not in seen_texts and len(clean_text) > 2:
                        seen_texts.add(clean_text)
                        extracted_texts.append({
                            "text": clean_text[:200],
                            "confidence": 0.8
                        })
        
        print(f"Найдено {len(extracted_texts)} текстовых блоков")
        return extracted_texts[:15]
        
    except Exception as e:
        print(f"OCR Critical Error: {e}")
        return []


def quick_text_detection(image_path, timeout_seconds=5):

    reader = get_reader()
    if reader is None:
        return False
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False
        
        height, width = img.shape[:2]
        if max(height, width) > 400:
            scale = 400 / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height))
        
        result = []
        
        def run():
            nonlocal result
            try:
                result = reader.readtext(img, detail=0, paragraph=False)
            except:
                result = []
        
        thread = threading.Thread(target=run)
        thread.daemon = True
        thread.start()
        thread.join(timeout=timeout_seconds)
        
        return len(result) > 0
        
    except Exception as e:
        print(f"Quick detection error: {e}")
        return False


def is_ocr_available():
    try:
        import importlib.util
        return importlib.util.find_spec("torchfree_ocr") is not None
    except:
        return False


# Для тестирования
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        print(f"Тестирование OCR на файле: {sys.argv[1]}")
        texts = extract_text_from_image(sys.argv[1], timeout_seconds=20)
        for i, t in enumerate(texts):
            print(f"{i+1}. {t['text']}")
    else:
        print("Использование: python easyocr_engine.py <путь_к_изображению>")