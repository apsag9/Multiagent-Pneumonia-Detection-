import os
import shutil
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from backend.model_loader import model_manager
from backend.utils import validate_image_file
from backend.inference import run_diagnostic_pipeline

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan manager to load PyTorch checkpoints once during startup."""
    print("Initializing Multi-Agent AI System...")
    try:
        model_manager.load_models()
        print("All models successfully loaded and ready.")
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load models on startup: {e}")
    yield
    print("Shutting down server...")

# Initialize FastAPI App
app = FastAPI(
    title="Multi-Agent Explainable AI Diagnostic System",
    description="Clinical Decision Support System for Pneumonia Detection, logit calibration, and Grad-CAM visualization.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure required runtime directories exist
os.makedirs("uploads", exist_ok=True)
os.makedirs(os.path.join("static", "results", "gradcam"), exist_ok=True)
os.makedirs(os.path.join("static", "reports"), exist_ok=True)

# Mount static directories
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

# Pydantic schema for reference analysis
class AnalyzeRequest(BaseModel):
    image_id: str = None
    filepath: str = None

@app.get("/")
async def serve_homepage():
    """Serves the main medical dashboard frontend."""
    index_path = os.path.join("frontend", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h3>Error: Frontend index.html not found. Check project structure.</h3>", status_code=404)
    return FileResponse(index_path)

@app.get("/health")
async def health_check():
    """Returns the initialization status of the backend and PyTorch models."""
    return {
        "status": "healthy" if model_manager.loaded else "degraded/loading",
        "models_loaded": model_manager.loaded,
        "device": str(model_manager.device) if model_manager.loaded else "none"
    }

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Receives an image upload, validates its extension, size, and integrity,
    and stores it in the temporary uploads directory.
    """
    os.makedirs("uploads", exist_ok=True)
    
    # 1. Generate unique file ID and save temporarily
    file_id = f"IMG-{uuid.uuid4().hex[:8].upper()}"
    _, ext = os.path.splitext(file.filename)
    if not ext:
        ext = ".jpg"
    temp_filename = f"{file_id}{ext}"
    temp_path = os.path.join("uploads", temp_filename)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write upload file: {str(e)}")

    # 2. Run file checks (size, extension, corruption)
    error_msg = validate_image_file(temp_path)
    if error_msg:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=400, detail=error_msg)

    return {
        "status": "success",
        "image_id": file_id,
        "filename": file.filename,
        "filepath": temp_path.replace("\\", "/")
    }

@app.post("/analyze")
async def analyze_image(
    request: AnalyzeRequest
):
    """
    Orchestrates the diagnostic analysis on a previously uploaded file
    referenced by image_id or filepath.
    """
    target_path = None

    if request.filepath:
        target_path = request.filepath
    elif request.image_id:
        uploads_dir = "uploads"
        found = False
        if os.path.exists(uploads_dir):
            for f in os.listdir(uploads_dir):
                if f.startswith(request.image_id):
                    target_path = os.path.join(uploads_dir, f)
                    found = True
                    break
        if not found:
            raise HTTPException(status_code=404, detail="Referenced image ID not found in uploads.")
    else:
        raise HTTPException(status_code=400, detail="Must provide either a filepath or image_id in the JSON body.")

    # Execute the clinical diagnostic pipeline
    try:
        result = run_diagnostic_pipeline(target_path)
        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Diagnostic pipeline execution error: {str(e)}")


@app.get("/report/pdf/{id}")
async def download_pdf_report(id: str):
    """Serves the generated PDF diagnostic report."""
    pdf_path = os.path.join("static", "reports", f"{id}_report.pdf")
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"PDF report not found for Patient ID: {id}")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"{id}_diagnostic_report.pdf"
    )

@app.get("/report/json/{id}")
async def download_json_report(id: str):
    """Serves the generated JSON diagnostic summary report."""
    json_path = os.path.join("static", "reports", f"{id}_report.json")
    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail=f"JSON report not found for Patient ID: {id}")
    return FileResponse(
        json_path,
        media_type="application/json",
        filename=f"{id}_diagnostic_report.json"
    )

@app.get("/report/csv/{id}")
async def download_csv_report(id: str):
    """Serves the single-patient diagnostic CSV summary report."""
    csv_path = os.path.join("static", "reports", f"{id}_report.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail=f"CSV report not found for Patient ID: {id}")
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"{id}_diagnostic_summary.csv"
    )

@app.get("/gradcam/{id}")
async def download_gradcam_overlay(id: str):
    """Serves the Grad-CAM activation heatmap overlay."""
    overlay_path = os.path.join("static", "results", "gradcam", f"{id}_overlay.jpg")
    if not os.path.exists(overlay_path):
        raise HTTPException(status_code=404, detail=f"Grad-CAM overlay image not found for Patient ID: {id}")
    return FileResponse(
        overlay_path,
        media_type="image/jpeg",
        filename=f"{id}_gradcam_overlay.jpg"
    )
