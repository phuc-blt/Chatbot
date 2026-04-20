from pdf2image import convert_from_path
import easyocr
import numpy as np
from PIL import Image
from typing import List
import torch

def check_gpu_available() -> bool:
    """
    Kiểm tra xem GPU (CUDA) có khả dụng không.
    """
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        print(f"✅ GPU khả dụng: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ GPU không khả dụng. Sẽ chạy trên CPU.")
    return gpu_available

def pdf_to_images(pdf_path: str, dpi: int = 300) -> List[Image.Image]:
    """
    Chuyển PDF thành danh sách ảnh bằng pdf2image.
    """
    try:
        print(f"📄 Đang convert PDF -> ảnh: {pdf_path}")
        images = convert_from_path(pdf_path, dpi=dpi)
        if not images:
            raise ValueError("❌ Không tìm thấy trang nào trong PDF.")
        print(f"✅ Đã convert {len(images)} trang PDF thành ảnh.")
        return images
    except Exception as e:
        raise RuntimeError(f"⚠️ Lỗi khi chuyển PDF sang ảnh: {e}")

def image_to_text_easyocr(image: Image.Image, reader: easyocr.Reader) -> str:
    """
    Dùng EasyOCR để nhận dạng văn bản từ ảnh.
    """
    try:
        result = reader.readtext(np.array(image), detail=0, paragraph=True)
        return "\n".join(result).strip()
    except Exception as e:
        raise RuntimeError(f"⚠️ Lỗi khi OCR ảnh bằng EasyOCR: {e}")

def ocr_pdf_to_text(pdf_path: str, dpi: int = 300) -> str:
    """
    OCR toàn bộ PDF thành văn bản bằng EasyOCR.
    """
    use_gpu = check_gpu_available()
    print(f"🧠 Đang load EasyOCR (gpu={use_gpu})...")
    reader = easyocr.Reader(['en', 'vi'], gpu=use_gpu)

    images = pdf_to_images(pdf_path, dpi=dpi)
    full_text = ""

    for i, img in enumerate(images):
        try:
            print(f"🔠 OCR trang {i + 1}/{len(images)}...")
            text = image_to_text_easyocr(img, reader)
            full_text += text + "\n\n"
        except Exception as e:
            print(f"⚠️ Lỗi khi OCR trang {i + 1}: {e}")

    print("✅ OCR PDF hoàn tất.")
    return full_text.strip()


if __name__ == "__main__":
    # 🔥 Thay đường dẫn PDF của bạn tại đây
    pdf_file = "data/pdf/THONG TIN TUYEN SINH 2025.pdf"
    try:
        result_text = ocr_pdf_to_text(pdf_file)
        print("\n=== 📄 KẾT QUẢ OCR ===\n")
        print(result_text)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
