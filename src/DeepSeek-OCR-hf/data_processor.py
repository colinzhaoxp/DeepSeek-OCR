import os
import json
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFont

# --- 1. 数据加载类 (保持不变) ---
class FormalGeo7K(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, 'diagrams')
        self.problems_dir = os.path.join(data_dir, 'problems')

        self.transform = transform
        # 容错处理
        if os.path.exists(self.problems_dir):
            self.problems_files = sorted(
                [f for f in os.listdir(self.problems_dir) if f.endswith('.json')], 
                key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else 0
            )
        else:
            self.problems_files = []
            
        if os.path.exists(self.image_dir):
            self.image_files = {os.path.basename(f): f for f in os.listdir(self.image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))}
        else:
            self.image_files = {}

    def __len__(self):
        return len(self.problems_files)

    def __getitem__(self, idx):
        json_filename = self.problems_files[idx]
        with open(os.path.join(self.problems_dir, json_filename), 'r', encoding='utf-8') as f:
            problem = json.load(f)

        img_name = problem.get('problem_img')
        if img_name:
            img_path = os.path.join(self.image_dir, img_name)
        else:
            img_path = None
        
        return problem, img_path, json_filename

# --- 2. 图像处理核心逻辑 (已优化) ---

def get_font(size=24):
    """加载字体"""
    try:
        # 优先尝试 Arial, 若无则尝试 DejaVu (Linux), 最后回退默认
        return ImageFont.truetype("arial.ttf", size) 
    except IOError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except:
            return ImageFont.load_default()

def wrap_text_pixel(text, font, max_pixel_width):
    """
    核心修改：根据文字实际的【像素宽度】进行换行，而不是字符数。
    这样可以精准控制右侧边距。
    """
    if not text:
        return []
    
    lines = []
    # 处理原文本中已有的换行符
    paragraphs = text.split('\n')
    
    for paragraph in paragraphs:
        words = paragraph.split() # 按空格拆分单词
        if not words:
            continue
            
        current_line = words[0]
        
        for word in words[1:]:
            # 尝试拼接下一个词
            test_line = current_line + " " + word
            
            # 获取该行文字在当前字体下的像素宽度
            # 兼容性写法: Pillow >= 9.2 使用 getlength, 旧版使用 getsize
            if hasattr(font, 'getlength'):
                w = font.getlength(test_line)
            else:
                w = font.getsize(test_line)[0]
            
            # 如果宽度小于最大限制，就确认拼接；否则换行
            if w <= max_pixel_width:
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word # 新的一行从当前词开始
        
        lines.append(current_line) # 把最后一行加上
        
    return lines

def create_combined_image(problem_text, img_path, output_path, font_size=24, left_padding=30, right_padding=30, max_width=800):
    """
    padding: 画布四周的留白 (左、右、上、下)
    max_width: 限制画布的最小宽度（如果原图很小，画布也会至少这么宽，保证文字一行能写长一点）
    """
    # 1. 加载原始图片
    try:
        if img_path and os.path.exists(img_path):
            orig_image = Image.open(img_path).convert("RGB")
        else:
            orig_image = Image.new('RGB', (200, 200), color='lightgray')
    except Exception as e:
        print(f"Error opening image {img_path}: {e}")
        return

    orig_w, orig_h = orig_image.size
    
    # 2. 确定画布宽度
    # 画布宽度 = 图片宽度 + 左右padding，但不能小于 max_width
    canvas_width = max(orig_w + left_padding + right_padding, max_width)
    
    # 3. 计算用于文字显示的实际最大宽度
    # 这一点非常关键：文字宽度 = 画布宽度 - 左边距 - 右边距
    text_max_pixel_width = canvas_width - (left_padding + right_padding)
    
    font = get_font(font_size)
    
    # 4. 使用基于像素的换行函数
    lines = wrap_text_pixel(problem_text, font, text_max_pixel_width)

    # 5. 计算文字区域高度
    # 获取单行文字高度
    if hasattr(font, 'getbbox'):
        # Pillow >= 8.0.0
        left, top, right, bottom = font.getbbox("Ay")
        text_height = bottom - top
    else:
        # 旧版
        text_height = font.getsize("Ay")[1]
    
    line_spacing = 10 # 行间距
    total_text_height = len(lines) * (text_height + line_spacing)
    
    # 6. 计算画布总高度 (上边距 + 文字区域 + 中间间距 + 图片高度 + 下边距)
    # 如果没有文字，中间间距也可以省去
    middle_spacing = 15 if lines else 0
    canvas_height = left_padding + total_text_height + middle_spacing + orig_h + right_padding
    
    # 7. 创建新画布
    new_image = Image.new('RGB', (canvas_width, canvas_height), color='white')
    draw = ImageDraw.Draw(new_image)
    
    # 8. 绘制文字
    current_y = left_padding
    for line in lines:
        draw.text((left_padding, current_y), line, font=font, fill='black')
        current_y += (text_height + line_spacing)
        
    # 9. 粘贴图片
    # 此时 current_y 已经在文字下方了，再加一点间距
    img_paste_y = current_y + middle_spacing - line_spacing # 减去最后一次循环多加的line_spacing
    
    # 图片居中计算
    img_paste_x = (canvas_width - orig_w) // 2
    
    new_image.paste(orig_image, (img_paste_x, img_paste_y))
    
    # 10. 保存
    new_image.save(output_path)

# --- 3. 主程序 (保持不变) ---

def main():
    data_dir = './formalgeo7k_v2'  # 请确认路径
    output_dir = './combined_output_v2'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    dataset = FormalGeo7K(data_dir)
    print(f"Found {len(dataset)} problems.")

    for i in range(len(dataset)):
        try:
            problem_data, img_path, json_filename = dataset[i]
            text_en = problem_data.get('problem_text_en', '')
            
            output_filename = json_filename.replace('.json', '.png')
            output_full_path = os.path.join(output_dir, output_filename)
            
            create_combined_image(
                problem_text=text_en,
                img_path=img_path,
                output_path=output_full_path,
                font_size=64,
                left_padding=30,  # 这里可以调整边距大小
                right_padding=10
            )
            
            # if i % 100 == 0:
            print(f"Processed {i+1}: {output_filename}")
                
        except Exception as e:
            print(f"Error processing index {i}: {e}")

        if i > 10:
            break

if __name__ == "__main__":
    main()