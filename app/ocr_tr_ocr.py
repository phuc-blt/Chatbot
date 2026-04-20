import easyocr
from pdf2image import convert_from_path
from PIL import Image
import numpy as np
from typing import List
import os
import shutil


def get_poppler_path() -> str:
    """
    Tự động tìm đường dẫn poppler trong môi trường Conda.
    """
    pdftoppm_path = shutil.which("pdftoppm")
    if pdftoppm_path:
        return os.path.dirname(pdftoppm_path)
    raise RuntimeError("❌ Không tìm thấy pdftoppm. Hãy cài Poppler hoặc Conda poppler.")


def pdf_to_images(pdf_path: str, dpi: int = 300) -> List[Image.Image]:
    """
    Chuyển PDF thành danh sách ảnh (mỗi trang là một ảnh).
    """
    try:
        poppler_path = get_poppler_path()
        images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
        if not images:
            raise ValueError("❌ PDF không có trang nào.")
        return images
    except Exception as e:
        raise RuntimeError(f"⚠️ Lỗi khi chuyển PDF sang ảnh: {e}")


def ocr_pdf_to_text(pdf_path: str, dpi: int = 300) -> str:
    """
    OCR toàn bộ PDF thành văn bản tiếng Việt bằng EasyOCR.
    """
    reader = easyocr.Reader(['vi'], gpu=False)  # ⚠️ GPU=True nếu bạn muốn dùng GPU

    images = pdf_to_images(pdf_path, dpi=dpi)
    full_text = ""

    for i, image in enumerate(images):
        print(f"🔠 OCR trang {i + 1}/{len(images)}...")
        img_np = np.array(image)
        results = reader.readtext(img_np, detail=0)  # detail=0 chỉ lấy text
        page_text = "\n".join(results).strip()
        full_text += page_text + "\n\n"

    return full_text.strip()
