import torch
from PIL import Image
from backend.model_loader import model_manager
from backend.utils import test_transform

# Class mappings identical to the notebook
IDX_TO_CLASS = {0: 'Normal', 1: 'Pneumonia'}
POSITIVE_CLASS_IDX = 1  # 1 corresponds to Pneumonia

def detect_disease(image_pil: Image.Image):
    """
    Agent 1 - Disease Detection.
    Runs Chest X-ray classification to detect Pneumonia.
    
    Args:
        image_pil (PIL.Image): PIL Image object of the chest X-ray.
    Returns:
        logits (torch.Tensor): Raw logits from the DenseNet121 classifier.
        raw_probs (torch.Tensor): Unscaled softmax probabilities.
        predicted_label (int): Predicted index (0 for Normal, 1 for Pneumonia).
        raw_confidence (float): Raw probability of the predicted class.
        predicted_class (str): Readable prediction string ('Normal' or 'Pneumonia').
    """
    if not model_manager.loaded:
        raise RuntimeError("Disease detection model not initialized. Please load models first.")

    # 1. Preprocess
    inp = test_transform(image_pil).unsqueeze(0).to(model_manager.device)

    # 2. Run inference
    with torch.no_grad():
        logits = model_manager.disease_model(inp)
        raw_probs = torch.softmax(logits, dim=1)

    # 3. Compute predictions
    predicted_label = int(torch.argmax(raw_probs, dim=1).item())
    raw_confidence = float(raw_probs[0, predicted_label].item())
    predicted_class = IDX_TO_CLASS.get(predicted_label, "Unknown")

    return logits, raw_probs, predicted_label, raw_confidence, predicted_class
