from PIL import Image
import argparse

def resize_image(input_path, output_path, target_size=(1024, 1024)):
    """
    将图片调整为指定尺寸（默认 1024x1024）
    注意：这可能会改变图片的宽高比导致变形
    """
    with Image.open(input_path) as img:
        # 使用高质量的重采样滤波器
        resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
        resized_img.save(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='调整图片尺寸为 1024x1024')
    parser.add_argument('input', help='输入图片路径')
    parser.add_argument('output', help='输出图片路径')
    args = parser.parse_args()
    
    resize_image(args.input, args.output, (1024, 1024))