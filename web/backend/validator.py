import torch
from PIL import Image
from backend.model_loader import model_manager
from backend.utils import test_transform

def run_validation(image_pil: Image.Image):
    """
    Agent 0 - Input Validation.
    Classifies the input image into 'chest' vs 'non_chest' to ensure it's a Chest X-ray.
    
    Args:
        image_pil (PIL.Image): PIL Image object to validate.
    Returns:
        v_pred_label (str): Predicted class label ('chest' or 'non_chest').
        v_confidence (float): Confidence score of the validation prediction.
    """
    if not model_manager.loaded:
        raise RuntimeError("Validator model not initialized. Please load models first.")

    # 1. Preprocess the PIL image and move to target device
    inp = test_transform(image_pil).unsqueeze(0).to(model_manager.device)

    # 2. Run inference
    with torch.no_grad():
        v_logits = model_manager.validator_model(inp)
        v_probs = torch.softmax(v_logits, dim=1)

    # 3. Process outputs
    v_pred_idx = int(torch.argmax(v_probs, dim=1).item())
    
    # Safely get the predicted class label
    if v_pred_idx < len(model_manager.validator_class_names):
        v_pred_label = model_manager.validator_class_names[v_pred_idx]
    else:
        v_pred_label = "non_chest"  # Fallback
        
    v_confidence = float(v_probs[0, v_pred_idx].item())

    return v_pred_label, v_confidence
