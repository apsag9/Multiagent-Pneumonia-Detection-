import torch
import torch.nn as nn

class TemperatureScaler(nn.Module):
    """
    Temperature scaling module for logit calibration.
    Scales logits by a learned temperature parameter.
    """
    def __init__(self):
        super().__init__()
        # Initialize temperature parameter. Value is overridden by the saved state dict.
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        temperature = torch.clamp(self.temperature, min=1e-6)
        return logits / temperature

def confidence_level(calibrated_prob: float) -> str:
    """
    Categorizes the calibrated confidence of the prediction.
    Looks at the max probability (i.e. confidence in the predicted class).
    """
    conf = max(calibrated_prob, 1 - calibrated_prob)
    if conf >= 0.85:
        return "High"
    elif conf >= 0.60:
        return "Medium"
    return "Low"

def calibrate_logits(logits, temp_scaler):
    """
    Agent 2 - Confidence Calibration.
    Scales the raw logits using the temperature scaler and calculates calibrated probabilities.
    """
    import torch
    with torch.no_grad():
        calibrated_logits = temp_scaler(logits)
        calibrated_probs = torch.softmax(calibrated_logits, dim=1)
    return calibrated_logits, calibrated_probs

