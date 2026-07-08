import io
import os
import numpy as np
from PIL import Image
from torchvision import transforms

# Preprocessing transforms (identical to test_transform in the notebook)
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def tensor_to_rgb(t, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Convert (C,H,W) normalised PyTorch tensor to (H,W,3) uint8 RGB numpy array."""
    img = t.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

def validate_image_file(file_path: str, max_size_bytes: int = 15 * 1024 * 1024) -> str:
    """
    Validates an image file's existence, size, extension, and integrity.
    Returns None if valid, or an error message if invalid.
    """
    if not os.path.exists(file_path):
        return "File does not exist."

    # Check size
    file_size = os.path.getsize(file_path)
    if file_size > max_size_bytes:
        return f"File size exceeds the limit of {max_size_bytes / (1024*1024):.1f}MB."

    # Check extension
    allowed_extensions = {".jpg", ".jpeg", ".png"}
    _, ext = os.path.splitext(file_path.lower())
    if ext not in allowed_extensions:
        return f"Unsupported file type '{ext}'. Only JPG, JPEG, and PNG are allowed."

    # Check corruption
    try:
        with Image.open(file_path) as img:
            img.verify()
    except Exception:
        return "Uploaded image file is corrupted or unreadable."

    # Test loadability
    try:
        with Image.open(file_path) as img:
            img.convert("RGB")
    except Exception:
        return "Unable to decode image content. The file may be corrupt."

    return None
