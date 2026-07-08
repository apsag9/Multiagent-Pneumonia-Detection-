import os
import csv
import json
import uuid
from datetime import datetime
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from backend.calibration import confidence_level
from backend.risk import explain_region, IDX_TO_CLASS

DEFAULT_REPORTS_DIR = os.path.join("static", "reports")
DEFAULT_CSV_PATH = os.path.join(DEFAULT_REPORTS_DIR, "diagnostic_summary.csv")

DISCLAIMER = ("This report is AI-generated and intended only for clinical "
              "decision support. Final diagnosis should always be made by "
              "a qualified radiologist.")

class ReportGenerationAgent:
    """
    Agent 5 — Report Generation.
    Aggregates diagnostic results and outputs JSON, PDF, and CSV reports.
    """
    def __init__(self, reports_dir=DEFAULT_REPORTS_DIR, csv_path=DEFAULT_CSV_PATH):
        self.reports_dir = reports_dir
        self.csv_path = csv_path
        os.makedirs(self.reports_dir, exist_ok=True)

    def _patient_id(self, record):
        if isinstance(record.get("idx"), int):
            return f"PT-{record['idx']:05d}"
        return f"PT-{uuid.uuid4().hex[:8].upper()}"

    def build_report(self, record: dict, patient_id: str = None,
                      learned_temperature: float = None) -> dict:
        """Assemble structured report dictionary from execution results."""
        predicted_label = record["predicted_label"]
        predicted_class = IDX_TO_CLASS.get(predicted_label, "Unknown")
        raw_conf = float(record.get("raw_prob", record["calibrated_prob"]))
        cal_conf = float(record["calibrated_prob"])
        conf_level = confidence_level(cal_conf)

        pid = patient_id or self._patient_id(record)
        now = datetime.now()

        report = {
            "patient_information": {
                "patient_id": pid,
                "date_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "image_filename": os.path.basename(record["image_path"]),
            },
            "model_information": {
                "model": "DenseNet121",
                "transfer_learning": "ImageNet-pretrained backbone, fine-tuned for binary classification",
                "confidence_calibration": "Temperature Scaling"
                    + (f" (T={learned_temperature:.4f})" if learned_temperature else ""),
                "explainability": "Grad-CAM / Grad-CAM++",
                "risk_assessment": "Risk Intelligence Agent",
            },
            "prediction": {
                "predicted_class": predicted_class,
                "raw_confidence": round(raw_conf, 4),
                "calibrated_confidence": round(cal_conf, 4),
                "confidence_level": conf_level,
            },
            "explainability": {
                "gradcam_overlay_path": record.get("overlay_path"),
                "gradcam_pp_overlay_path": record.get("overlay_pp_path"),
                "activation_score": round(float(record["activation_score"]), 4),
                "explanation": explain_region(record["activation_score"], predicted_label),
            },
            "risk_assessment": {
                "risk_score": round(float(record["risk_score"]), 4),
                "risk_category": record["risk_tier"],
                "clinical_recommendation": record["clinical_recommendation"],
            },
        }

        report["conclusion"] = self._conclusion(report)
        return report

    def _conclusion(self, report: dict) -> str:
        pred = report["prediction"]["predicted_class"]
        conf_level = report["prediction"]["confidence_level"].lower()
        tier = report["risk_assessment"]["risk_category"]
        action = {
            "High": "Immediate clinical review is recommended.",
            "Medium": "Radiologist correlation is advised.",
            "Low": "Routine monitoring is sufficient.",
        }.get(tier, "Clinical correlation is advised.")

        return (f"Chest X-ray analysis indicates {pred} with {conf_level} calibrated confidence. "
                f"{report['explainability']['explanation']} "
                f"Overall risk is categorized as {tier}. {action}")

    def _section_header(self, pdf: "FPDF", text: str):
        pdf.ln(2)
        pdf.set_fill_color(230, 230, 230)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, text, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)

    def _kv_table(self, pdf: "FPDF", rows):
        label_w = 55
        value_w = pdf.epw - label_w
        for k, v in rows:
            x_start = pdf.get_x()
            y_start = pdf.get_y()

            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(label_w, 6, str(k), new_x=XPos.RIGHT, new_y=YPos.TOP)

            pdf.set_xy(x_start + label_w, y_start)
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(value_w, 6, str(v), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def generate_pdf(self, report: dict) -> str:
        pdf = FPDF(unit="mm", format="A4")
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Multi-Agent Explainable AI Diagnostic Report",
                 align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, "Pneumonia Detection from Chest X-ray Imaging",
                 align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        pi = report["patient_information"]
        self._section_header(pdf, "Patient Information")
        self._kv_table(pdf, [
            ("Patient ID", pi["patient_id"]),
            ("Date / Time", pi["date_time"]),
            ("Image Filename", pi["image_filename"]),
        ])

        mi = report["model_information"]
        self._section_header(pdf, "Model Information")
        self._kv_table(pdf, [
            ("Model", mi["model"]),
            ("Transfer Learning", mi["transfer_learning"]),
            ("Confidence Calibration", mi["confidence_calibration"]),
            ("Explainability", mi["explainability"]),
            ("Risk Assessment", mi["risk_assessment"]),
        ])

        pr = report["prediction"]
        self._section_header(pdf, "Prediction")
        self._kv_table(pdf, [
            ("Predicted Class", pr["predicted_class"]),
            ("Raw Confidence", f"{pr['raw_confidence']:.4f}"),
            ("Calibrated Confidence", f"{pr['calibrated_confidence']:.4f}"),
            ("Confidence Level", pr["confidence_level"]),
        ])

        ex = report["explainability"]
        self._section_header(pdf, "Explainability")
        overlay = ex.get("gradcam_overlay_path")
        if overlay and os.path.exists(overlay):
            # Scale image inside PDF page
            pdf.image(overlay, w=80)
            pdf.ln(2)
        self._kv_table(pdf, [("Activation Score", f"{ex['activation_score']:.4f}")])
        pdf.set_font("Helvetica", "I", 9)
        pdf.multi_cell(0, 5, ex["explanation"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        ra = report["risk_assessment"]
        self._section_header(pdf, "Risk Assessment")
        self._kv_table(pdf, [
            ("Risk Score", f"{ra['risk_score']:.4f}"),
            ("Risk Category", ra["risk_category"]),
        ])
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, f"Clinical Recommendation: {ra['clinical_recommendation']}",
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        self._section_header(pdf, "Conclusion")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, report["conclusion"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(6)

        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 4, DISCLAIMER, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf_path = os.path.join(self.reports_dir, f"{pi['patient_id']}_report.pdf")
        pdf.output(pdf_path)
        return pdf_path

    def generate_json(self, report: dict) -> str:
        pid = report["patient_information"]["patient_id"]
        json_path = os.path.join(self.reports_dir, f"{pid}_report.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)
        return json_path

    def generate_csv(self, report: dict) -> str:
        """Generates a downloadable single-patient CSV report."""
        pi, pr, ra = report["patient_information"], report["prediction"], report["risk_assessment"]
        pid = pi["patient_id"]
        csv_path = os.path.join(self.reports_dir, f"{pid}_report.csv")
        row = {
            "patient_id": pi["patient_id"],
            "date_time": pi["date_time"],
            "image_filename": pi["image_filename"],
            "predicted_class": pr["predicted_class"],
            "raw_confidence": pr["raw_confidence"],
            "calibrated_confidence": pr["calibrated_confidence"],
            "confidence_level": pr["confidence_level"],
            "activation_score": report["explainability"]["activation_score"],
            "risk_score": ra["risk_score"],
            "risk_category": ra["risk_category"],
        }
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return csv_path

    def append_csv(self, report: dict):
        """Appends the diagnostic record to the master CSV diagnostic log."""
        pi, pr, ra = report["patient_information"], report["prediction"], report["risk_assessment"]
        row = {
            "patient_id": pi["patient_id"],
            "date_time": pi["date_time"],
            "image_filename": pi["image_filename"],
            "predicted_class": pr["predicted_class"],
            "raw_confidence": pr["raw_confidence"],
            "calibrated_confidence": pr["calibrated_confidence"],
            "confidence_level": pr["confidence_level"],
            "activation_score": report["explainability"]["activation_score"],
            "risk_score": ra["risk_score"],
            "risk_category": ra["risk_category"],
        }
        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def run(self, record: dict, patient_id: str = None, learned_temperature: float = None, force: bool = False):
        """Run report generation for a single analysis record."""
        pid = patient_id or self._patient_id(record)
        existing_json = os.path.join(self.reports_dir, f"{pid}_report.json")

        if os.path.exists(existing_json) and not force:
            with open(existing_json) as f:
                report = json.load(f)
            return report, {
                "json": existing_json,
                "pdf": existing_json.replace("_report.json", "_report.pdf"),
                "csv": existing_json.replace("_report.json", "_report.csv")
            }

        report = self.build_report(record, patient_id=pid, learned_temperature=learned_temperature)

        paths = {}
        paths["json"] = self.generate_json(report)
        paths["pdf"] = self.generate_pdf(report)
        paths["csv"] = self.generate_csv(report)
        self.append_csv(report)

        return report, paths
