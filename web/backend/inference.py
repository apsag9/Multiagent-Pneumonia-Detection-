import os
import uuid
from PIL import Image
from backend.model_loader import model_manager
from backend.validator import run_validation
from backend.disease_detector import detect_disease
from backend.calibration import calibrate_logits, confidence_level
from backend.gradcam import generate_explainability_maps
from backend.risk import assign_risk_tier
from backend.report_generator import ReportGenerationAgent

def run_diagnostic_pipeline(image_path: str, patient_id: str = None) -> dict:
    """
    Orchestrates the entire Multi-Agent Diagnostic Pipeline:
    Agent 0 (Validation) -> Agent 1 (Detection) -> Agent 2 (Calibration) ->
    Agent 3 (Explainability) -> Agent 4 (Risk Intelligence) -> Agent 5 (Report).
    
    Args:
        image_path (str): Local filesystem path to the uploaded image.
        patient_id (str, optional): Explicit patient ID. If none, one will be generated.
    Returns:
        dict: A structured dictionary containing validation results or complete diagnostic summaries.
    """
    # Load and decode image
    image_pil = Image.open(image_path).convert("RGB")
    
    # 0. Set or generate patient/analysis unique ID
    if not patient_id:
        patient_id = f"PT-{uuid.uuid4().hex[:8].upper()}"

    # 1. Agent 0 - Input Validation
    v_label, v_conf = run_validation(image_pil)
    
    # Check if the validation failed
    if v_label.strip().lower() != "chest":
        return {
            "status": "rejected",
            "message": "Invalid input detected. Please upload a valid Chest X-ray image. This system supports Chest X-ray images only.",
            "patient_id": patient_id,
            "validation_prediction": v_label,
            "validation_confidence": round(v_conf, 4)
        }

    # 2. Agent 1 - Disease Detection
    logits, raw_probs, pred_label_idx, raw_conf, pred_class = detect_disease(image_pil)

    # 3. Agent 2 - Confidence Calibration
    _, calibrated_probs = calibrate_logits(logits, model_manager.temp_scaler)
    calibrated_conf = float(calibrated_probs[0, pred_label_idx].item())
    
    # Use calibrated positive class (Pneumonia) probability for confidence bucketing, matching the notebook
    calibrated_prob_pneumonia = float(calibrated_probs[0, 1].item())
    conf_level = confidence_level(calibrated_prob_pneumonia)

    # 4. Agent 3 - Explainability (Grad-CAM and Grad-CAM++)
    # We pass the input tensor to Grad-CAM hooks
    from backend.utils import test_transform
    inp_tensor = test_transform(image_pil).unsqueeze(0).to(model_manager.device)
    
    gradcam_dir = os.path.join("static", "results", "gradcam")
    act_score, p_orig, p_heat, p_over, p_gcpp = generate_explainability_maps(
        model=model_manager.disease_model,
        inp_tensor=inp_tensor,
        output_dir=gradcam_dir,
        file_id=patient_id
    )

    # 5. Agent 4 - Risk Intelligence
    risk_score, risk_tier, clinical_rec = assign_risk_tier(calibrated_prob_pneumonia, act_score)

    # 6. Agent 5 - Report Generation
    record = {
        "image_path": image_path,
        "predicted_label": pred_label_idx,
        "raw_prob": raw_conf,
        "calibrated_prob": calibrated_prob_pneumonia,
        "activation_score": act_score,
        "overlay_path": p_over,
        "overlay_pp_path": p_gcpp,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "clinical_recommendation": clinical_rec
    }
    
    report_agent = ReportGenerationAgent()
    report, report_paths = report_agent.run(
        record,
        patient_id=patient_id,
        learned_temperature=model_manager.learned_temperature,
        force=True
    )

    # Convert paths to relative web urls (replacing backslashes for Windows)
    def to_web_path(local_path):
        return local_path.replace("\\", "/")

    return {
        "status": "accepted",
        "patient_id": patient_id,
        "prediction": pred_class,
        "raw_confidence": round(raw_conf, 4),
        "calibrated_confidence": round(calibrated_conf, 4),
        "confidence_level": conf_level,
        "activation_score": round(act_score, 4),
        "risk_score": round(risk_score, 4),
        "risk_category": risk_tier,
        "clinical_recommendation": clinical_rec,
        "original_image_path": to_web_path(p_orig),
        "heatmap_image_path": to_web_path(p_heat),
        "overlay_image_path": to_web_path(p_over),
        "overlay_pp_image_path": to_web_path(p_gcpp),
        "reports": {
            "pdf": to_web_path(report_paths["pdf"]),
            "json": to_web_path(report_paths["json"]),
            "csv": to_web_path(report_paths["csv"]),
        }
    }
