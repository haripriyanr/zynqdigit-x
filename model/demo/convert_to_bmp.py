import os
from PIL import Image

src_base = os.path.join(os.getcwd(), 'MNIST Dataset JPG format')
dst_base = os.path.join(os.getcwd(), 'MNIST Dataset BMP format')

if not os.path.exists(dst_base):
    os.makedirs(dst_base)

def convert_dir(src, dst):
    for entry in os.listdir(src):
        src_path = os.path.join(src, entry)
        dst_path = os.path.join(dst, entry)
        
        if os.path.isdir(src_path):
            if not os.path.exists(dst_path):
                os.makedirs(dst_path)
            convert_dir(src_path, dst_path)
        elif entry.lower().endswith('.jpg'):
            dst_name = os.path.splitext(entry)[0] + '.bmp'
            dst_file = os.path.join(dst, dst_name)
            
            if not os.path.exists(dst_file):
                try:
                    with Image.open(src_path) as img:
                        img = img.convert('L')
                        img.save(dst_file)
                except Exception as e:
                    print(f"Error converting {src_path}: {e}")

print("Starting conversion from JPG to BMP...")
convert_dir(src_base, dst_base)
print("Finished!")
