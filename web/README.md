# MedAI-X: Multi-Agent Explainable AI Chest Diagnostic System

A professional, clinical decision-support web application for Pneumonia Detection and Risk Assessment using Chest X-ray radiographs. This system refactors a Google Colab prototype into a modular, production-ready web application using **FastAPI** on the backend and a high-fidelity responsive single-page web dashboard on the frontend.

---

## 🌟 Key Features & Pipeline Workflow

MedAI-X runs a sequenced **6-Agent Pipeline** to analyze incoming chest radiographs:

```
                  Uploaded Image
                        │
                        ▼
                [Agent 0: Validation]  (Filters non-chest inputs using ResNet18)
                        │
         ┌──────────────┴──────────────┐
     [Rejected]                    [Accepted]
         │                             │
         ▼                             ▼
   Pipeline Stops            [Agent 1: Detection]  (Predicts Normal vs Pneumonia using DenseNet121)
   Return Error Msg                    │
                                       ▼
                             [Agent 2: Calibration]  (Scales raw logits with learned Temperature Parameters)
                                       │
                                       ▼
                            [Agent 3: Explainability] (Computes Grad-CAM & Grad-CAM++ overlays)
                                       │
                                       ▼
                             [Agent 4: Risk Intelligence] (Combines probability and spatial activations)
                                       │
                                       ▼
                             [Agent 5: Report Compiler] (Generates PDF, JSON, & CSV summaries)
```

1. **Agent 0 (Input Validation)**: Employs ResNet18 binary classification (`chest` vs. `non_chest`) to validate input radiograph alignment and reject non-lung structures.
2. **Agent 1 (Disease Detection)**: Infers raw logits for binary classification (`Normal` vs. `Pneumonia`) using a fine-tuned DenseNet121 backbone.
3. **Agent 2 (Confidence Calibration)**: Evaluates calibrated class probabilities by adjusting raw logits using a pre-calculated Temperature scaling coefficient ($T = 1.2609$).
4. **Agent 3 (Explainability)**: Registers forward and full backward hooks on the last DenseNet convolutional layer to generate Grad-CAM and Grad-CAM++ spatial overlays, computing the numerical *activation intensity score*.
5. **Agent 4 (Risk Intelligence)**: Computes a clinical risk index ($0.7 \times P_{cal} + 0.3 \times \text{Activation}$) and routes results into `Low`, `Medium`, or `High` risk categories with corresponding radiological guidance.
6. **Agent 5 (Report Generation)**: Aggregates clinical telemetry and exports individual PDF charts, JSON summaries, and single-patient CSV matrices, while logging summaries to a master CSV database.

---

## 📁 Project Directory Structure

The repository is structured as follows:

```
web/
  ├── backend/
  │    ├── __init__.py
  │    ├── main.py             # FastAPI App router & endpoints
  │    ├── model_loader.py     # Singleton loader for PyTorch model checkpoints
  │    ├── validator.py        # Agent 0 implementation (ResNet18)
  │    ├── disease_detector.py # Agent 1 implementation (DenseNet121)
  │    ├── calibration.py      # Agent 2 implementation (Temperature Scaling)
  │    ├── gradcam.py          # Agent 3 implementation (Grad-CAM maps & overlays)
  │    ├── risk.py             # Agent 4 implementation (Risk Intelligence)
  │    ├── report_generator.py # Agent 5 implementation (PDF/JSON/CSV report compiler)
  │    └── utils.py            # Preprocessing transforms, file checks, integrity validators
  ├── frontend/
  │    ├── index.html          # Clinical SPA markup
  │    ├── style.css           # Premium Dark Mode CSS
  │    └── app.js              # State controls, drag-and-drop, server fetch API
  ├── models/
  │    ├── best_validator.pth        # ResNet18 input validator weights
  │    ├── best_densenet121.pth      # DenseNet121 disease classification weights
  │    └── temperature_scaler.pth    # Learned Temperature Calibration metadata
  ├── uploads/                       # Temporary folder for uploads
  ├── static/
  │    ├── results/
  │    │    └── gradcam/             # Output overlays and original images
  │    └── reports/                  # Generated PDF, JSON, and CSV reports
  ├── requirements.txt               # Backend library dependencies
  └── README.md                      # Documentation & guides
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Python 3.10 or higher
- PyTorch and Torchvision (Supports CUDA GPU acceleration or falls back to CPU automatically)

### 2. Install Dependencies
Run the package installer from the project root directory:
```powershell
pip install -r requirements.txt
```

---

## 🚀 Running the Web Application

To launch the FastAPI backend server and serve the frontend dashboard, run:
```powershell
python -m uvicorn backend.main:app --reload --port 8000
```

Once started:
1. Open your browser and navigate to: **`http://localhost:8000`**
2. The homepage provides an overview of the multi-agent system.
3. Switch to the **Diagnostic Console** page, drop or select a frontal chest X-ray image, and click **Run Diagnostics Pipeline**.
4. Check the real-time processing logs and step indicators in the console.
5. Review the comprehensive diagnosis, Grad-CAM visualizations, and download diagnostic audit logs from the **Analysis Results** screen.

---

## 🌐 Rest API Specifications

The FastAPI server exposes the following REST endpoints:

- **`GET /health`**: Returns model status and target processing device.
- **`POST /upload`**: Receives, validates, and stores a raw image. Returns a unique file ID.
- **`POST /analyze`**: Runs the 6-agent diagnostic workflow. Accepts direct file upload or image reference.
- **`GET /report/pdf/{id}`**: Serves the compiled PDF diagnostic report for download.
- **`GET /report/json/{id}`**: Serves the JSON diagnostic summary data.
- **`GET /report/csv/{id}`**: Serves the single-row CSV telemetry log.
- **`GET /gradcam/{id}`**: Serves the Grad-CAM activation heatmap overlay.
