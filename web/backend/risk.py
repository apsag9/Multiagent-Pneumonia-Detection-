# Thresholds (matching the notebook architecture diagram)
P_LOW      = 0.40
P_HIGH     = 0.70
ACT_THRESH = 0.40
W_PROB     = 0.70   # weight for calibrated probability
W_ACT      = 0.30   # weight for activation score

IDX_TO_CLASS = {0: 'Normal', 1: 'Pneumonia'}

def assign_risk_tier(cal_prob: float, act_score: float):
    """
    Returns (risk_score, risk_tier, clinical_recommendation).
    
    Tier logic:
      High   : P > P_HIGH  AND  activation > ACT_THRESH
      Low    : P < P_LOW   AND  activation <= ACT_THRESH
      Medium : all other cases
    """
    risk_score = W_PROB * cal_prob + W_ACT * act_score

    if cal_prob > P_HIGH and act_score > ACT_THRESH:
        tier = "High"
        rec  = ("IMMEDIATE ACTION required. High-probability pneumonia with "
                "strong radiological evidence. Urgent clinical assessment and "
                "antibiotic therapy initiation recommended.")
    elif cal_prob < P_LOW and act_score <= ACT_THRESH:
        tier = "Low"
        rec  = ("Routine follow-up. Low pneumonia probability with minimal "
                "activation. Standard monitoring; repeat imaging if clinical "
                "symptoms persist beyond 5-7 days.")
    else:
        tier = "Medium"
        rec  = ("Radiologist review recommended. Moderate probability or "
                "notable focal activation detected. Clinical correlation "
                "with patient history required before treatment decision.")

    return round(risk_score, 5), tier, rec

def explain_region(activation_score: float, predicted_label: int) -> str:
    """
    Generates a natural-language description of the Grad-CAM activation intensity.
    """
    label = IDX_TO_CLASS.get(predicted_label, "Unknown")
    if activation_score >= 0.70:
        intensity = "a strong, focal"
    elif activation_score >= 0.40:
        intensity = "a moderate"
    else:
        intensity = "a diffuse, low-intensity"

    if label == "Pneumonia":
        return (f"Grad-CAM highlights {intensity} activation region, consistent "
                f"with the predicted opacity pattern associated with pneumonia.")
    return (f"Grad-CAM shows {intensity} activation with no dominant "
            f"consolidation pattern, consistent with a Normal prediction.")
