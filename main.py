import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from scipy.spatial import KDTree
import math
from dmc_colors import DMC_COLORS;
import os


class CrossStitchConverter:
    def __init__(self, dmc_db):
        self.dmc_db = dmc_db
        # Подготовка данных для быстрого поиска ближайшего цвета
        self.dmc_codes = list(dmc_db.keys())
        self.dmc_rgb = list(dmc_db.values())
        self.kdtree = KDTree(self.dmc_rgb) # Используем KDTree для быстрого поиска
        
        # Символы для схемы
        self.symbols = list("XO+*#@%&=$?ABCEHIKMOPTW") 

    def process(self, image_path, max_colors, max_dimension, output_path="pattern.png"):
        print(f"--- Обработка {image_path} ---")
        
        # Загрузка и ресайз
        original_img = Image.open(image_path).convert("RGB")
        w, h = original_img.size
        
        # Вычисляем новый размер, сохраняя пропорции
        scale = max_dimension / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Используем BOX для усреднения цвета области
        img_resized = original_img.resize((new_w, new_h), resample=Image.BOX)
        pixels = np.array(img_resized)
        
        print(f"Размер схемы: {new_w}x{new_h} крестиков")

        # Кластеризация цветов
        # Превращаем матрицу пикселей в список (N, 3)
        pixels_flat = pixels.reshape(-1, 3)
        
        print("Кластеризация цветов...")
        kmeans = KMeans(n_clusters=max_colors, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels_flat)
        centers = kmeans.cluster_centers_.astype(int) # Основные цвета

        # Сопоставление с палитрой DMC
        print("Подбор ниток DMC...")
        mapped_colors = []      # RGB значения DMC
        mapped_codes = []       # Коды ниток
        
        for center_color in centers:
            # Ищем ближайший цвет в палитре DMC
            dist, index = self.kdtree.query(center_color)
            code = self.dmc_codes[index]
            rgb = self.dmc_rgb[index]
            mapped_colors.append(rgb)
            mapped_codes.append(code)

        # Генерация схемы
        # Каждому кластеру назначаем символ
        cluster_to_symbol = {i: self.symbols[i % len(self.symbols)] for i in range(len(centers))}
        
        # Восстанавливаем 2D массив индексов кластеров
        labels_img = labels.reshape((new_h, new_w))
        
        self._draw_schema(labels_img, mapped_colors, mapped_codes, cluster_to_symbol, output_path)

    def _draw_schema(self, labels_matrix, palette_rgb, palette_codes, symbols_map, filename):
        h, w = labels_matrix.shape
        cell_size = 20  # Размер одной клетки в пикселях
        legend_width = 300 # Место под легенду справа
        
        # Итоговые размеры изображения
        img_w = w * cell_size + legend_width
        img_h = max(h * cell_size, len(palette_rgb) * 30 + 50)
        
        output_img = Image.new("RGB", (img_w, img_h), "white")
        draw = ImageDraw.Draw(output_img)
        
        # Пытаемся загрузить шрифт, иначе дефолтный
        try:
            font = ImageFont.truetype("arial.ttf", 12)
            legend_font = ImageFont.truetype("arial.ttf", 14)
        except IOError:
            font = ImageFont.load_default()
            legend_font = ImageFont.load_default()

        print("Отрисовка схемы...")

        # Рисуем клетки
        for y in range(h):
            for x in range(w):
                cluster_id = labels_matrix[y, x]
                color = palette_rgb[cluster_id]
                symbol = symbols_map[cluster_id]
                
                # Координаты клетки
                x0, y0 = x * cell_size, y * cell_size
                x1, y1 = x0 + cell_size, y0 + cell_size
                
                # Заливка цветом
                draw.rectangle([x0, y0, x1, y1], fill=color)
                
                # Отрисовка символа контрастным цветом
                # Если цвет темный, шрифт белый
                luminance = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
                text_color = "white" if luminance < 128 else "black"
                
                # Примерное центрирование текста
                # bbox = draw.textbbox((0, 0), symbol, font=font)
                # text_w = bbox[2] - bbox[0]
                # text_h = bbox[3] - bbox[1]
                draw.text((x0 + 6, y0 + 3), symbol, fill=text_color, font=font)

        # Рисуем сетку
        # Тонкие линии каждые 1 клетку
        for x in range(w + 1):
            width = 3 if x % 10 == 0 else 1 # Жирная линия каждые 10 клеток
            draw.line([(x * cell_size, 0), (x * cell_size, h * cell_size)], fill=(50, 50, 50), width=width)
            
        for y in range(h + 1):
            width = 3 if y % 10 == 0 else 1
            draw.line([(0, y * cell_size), (w * cell_size, y * cell_size)], fill=(50, 50, 50), width=width)

        # --- Рисуем Легенду ---
        legend_x = w * cell_size + 20
        draw.text((legend_x, 10), "Legend (DMC):", fill="black", font=legend_font)
        
        unique_clusters = np.unique(labels_matrix)
        for i, cluster_id in enumerate(unique_clusters):
            y_pos = 40 + i * 30
            
            color = palette_rgb[cluster_id]
            code = palette_codes[cluster_id]
            symbol = symbols_map[cluster_id]
            
            # Иконка цвета
            draw.rectangle([legend_x, y_pos, legend_x + 20, y_pos + 20], fill=color, outline="black")
            # Символ внутри
            luminance = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
            text_c = "white" if luminance < 128 else "black"
            draw.text((legend_x + 6, y_pos + 3), symbol, fill=text_c, font=font)
            
            # Текст описания
            draw.text((legend_x + 30, y_pos), f"DMC {code}", fill="black", font=legend_font)

        output_img.save(filename)

def select_file_from_folder():
    """Сканирует папку на наличие изображений и предлагает выбор"""
    # Поддерживаемые форматы
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    # Получаем список файлов в InputImages директории
    files = [f for f in os.listdir('./InputImages') if os.path.splitext(f)[1].lower() in valid_extensions]
    files.sort()
    
    if not files:
        print("В текущей папке не найдено изображений")
        return None

    print(f"\nДоступные изображения")
    for i, filename in enumerate(files, 1):
        print(f"{i}. {filename}")
    
    while True:
        try:
            choice = input("\nВведите номер файла: ")
            index = int(choice) - 1
            if 0 <= index < len(files):
                return files[index]
            else:
                print(f"Пожалуйста, введите число от 1 до {len(files)}")
        except ValueError:
            print("Ошибка: введите корректное число")

def get_user_input():
    """Ввод параметров схемы"""
    # Выбор файла
    filename = select_file_from_folder()
    if not filename:
        return

    print(f"\nВыбран файл: {filename}")

    # Ввод количества цветов
    while True:
        try:
            colors_str = input("Введите макс. количество цветов (рек. 10/30/70/90): ")
            max_colors = int(colors_str)
            if 2 <= max_colors <= 200:
                break
            print("Число должно быть от 2 до 200")
        except ValueError:
            print("Введите целое число")

    # 3. Ввод размера
    while True:
        try:
            size_str = input("Введите макс. размер схемы в крестиках (например, 80): ")
            max_dim = int(size_str)
            if 10 <= max_dim <= 1000:
                break
            print("Размер должен быть разумным (от 10 до 1000)")
        except ValueError:
            print("Введите целое число")

    return filename, max_colors, max_dim

# ЗАПУСК 
if __name__ == "__main__":
    print("Генератор схем для вышивки")
    
    INPUT_FOLDER = "InputImages"
    OUTPUT_FOLDER = "OutputImages"
    
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"Создана папка для результатов: {OUTPUT_FOLDER}")
    
    user_data = get_user_input()
    
    if user_data:
        img_file, colors, dimension = user_data
        
        full_input_path = os.path.join(INPUT_FOLDER,img_file)
        
        # Генерируем имя выходного файла
        name, _ = os.path.splitext(img_file)
        output_filename = f"schema_{name}.png"
        full_output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        
        converter = CrossStitchConverter(DMC_COLORS)
        
        try:
            converter.process(
                image_path=full_input_path, 
                max_colors=colors, 
                max_dimension=dimension, 
                output_path=full_output_path
            )
            print(f"\nГотово! Результат сохранен в '{full_output_path}'")
            try:
                # Windows
                if os.name == 'nt':
                    os.startfile(full_output_path)
                # macOS/Linux
                else:
                    import subprocess
                    opener = "open" if sys.platform == "darwin" else "xdg-open"
                    subprocess.call([opener, full_output_path])
            except:
                pass 
                
        except Exception as e:
            print(f"\nОшибка при обработке: {e}")
            import traceback
            traceback.print_exc()
    
    input("\nНажмите Enter, чтобы выйти...")
