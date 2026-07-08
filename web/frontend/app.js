// ==========================================================================
// STATE MANAGEMENT & CONSTANTS
// ==========================================================================
let selectedFile = null;
let currentResults = null;
let activeImageTab = 'orig';

// SVG Circular Progress Ring constants
const RING_CIRCUMFERENCE = 2 * Math.PI * 45; // SVG radius = 45

// ==========================================================================
// INITIALIZATION
// ==========================================================================
document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initDragAndDrop();
    initActionButtons();
    checkHealth();
    initSmoothScroll();
    animateStatistics();
});

// ==========================================================================
// NAVIGATION & SMOOTH SCROLLING
// ==========================================================================
function initNavigation() {
    const navLinks = document.querySelectorAll(".nav-link");
    navLinks.forEach(link => {
        link.addEventListener("click", (e) => {
            const href = link.getAttribute("href");
            if (href && href.startsWith("#")) {
                e.preventDefault();
                updateActiveNavLink(link);
                const targetId = href.substring(1);
                const targetElement = document.getElementById(targetId);
                if (targetElement) {
                    targetElement.scrollIntoView({ behavior: 'smooth' });
                }
            }
        });
    });
}

function initSmoothScroll() {
    // Add smooth scroll listener for navigation highlighting
    window.addEventListener('scroll', updateNavOnScroll);
}

function updateNavOnScroll() {
    const sections = document.querySelectorAll('section[id]');
    const scrollPosition = window.scrollY + 100;

    sections.forEach(section => {
        const sectionTop = section.offsetTop;
        const sectionHeight = section.offsetHeight;

        if (scrollPosition >= sectionTop && scrollPosition < sectionTop + sectionHeight) {
            const navLinks = document.querySelectorAll('.nav-link');
            navLinks.forEach(link => link.classList.remove('active'));
            const activeLink = document.querySelector(`.nav-link[href="#${section.id}"]`);
            if (activeLink) activeLink.classList.add('active');
        }
    });
}

function updateActiveNavLink(activeLink) {
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });
    activeLink.classList.add('active');
}

function scrollToAnalyzer() {
    const analyzerSection = document.getElementById('analyzer');
    analyzerSection.scrollIntoView({ behavior: 'smooth' });
}

function toggleMobileMenu() {
    const navMenu = document.querySelector('.nav-menu');
    navMenu.classList.toggle('active');
}

// ==========================================================================
// DRAG & DROP FILE HANDLING
// ==========================================================================
function initDragAndDrop() {
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");

    if (!dropZone || !fileInput) return;

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add('drag-over');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove('drag-over');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });
}

function handleFileSelect(file) {
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!allowedTypes.includes(file.type)) {
        showError("Unsupported File Type", "Please upload a valid image file (JPG, JPEG, or PNG).");
        return;
    }

    selectedFile = file;
    
    const previewContainer = document.getElementById("preview-container");
    const uploadPrompt = document.getElementById("upload-prompt");
    const imagePreview = document.getElementById("image-preview");
    const filenameText = document.getElementById("preview-filename");
    const runBtn = document.getElementById("btn-run-analysis");

    filenameText.innerText = file.name;
    imagePreview.src = URL.createObjectURL(file);
    
    uploadPrompt.style.display = "none";
    previewContainer.style.display = "block";
    runBtn.removeAttribute("disabled");

    document.getElementById("error-banner").style.display = "none";
}

function clearImage() {
    selectedFile = null;
    document.getElementById("file-input").value = "";
    document.getElementById("upload-prompt").style.display = "block";
    document.getElementById("preview-container").style.display = "none";
    document.getElementById("image-preview").src = "#";
    document.getElementById("btn-run-analysis").setAttribute("disabled", "true");
    document.getElementById("error-banner").style.display = "none";
}

function resetAnalyzer() {
    clearImage();
    document.getElementById("analyzer").scrollIntoView({ behavior: 'smooth' });
    document.getElementById("results-section").style.display = "none";
}

// ==========================================================================
// ACTION BUTTONS
// ==========================================================================
function initActionButtons() {
    const clearBtn = document.getElementById("btn-clear-image");
    const runBtn = document.getElementById("btn-run-analysis");
    
    if (clearBtn) clearBtn.addEventListener("click", clearImage);
    if (runBtn) runBtn.addEventListener("click", runDiagnosticsPipeline);
}

// ==========================================================================
// DIAGNOSTICS PIPELINE
// ==========================================================================
async function runDiagnosticsPipeline() {
    if (!selectedFile) return;

    const runBtn = document.getElementById("btn-run-analysis");
    const clearBtn = document.getElementById("btn-clear-image");
    const loaderPanel = document.getElementById("loader-panel");
    const errorBanner = document.getElementById("error-banner");
    const logBox = document.getElementById("console-logs");
    
    runBtn.setAttribute("disabled", "true");
    clearBtn.setAttribute("disabled", "true");
    loaderPanel.style.display = "block";
    errorBanner.style.display = "none";
    logBox.innerHTML = "";

    writeLog("Initializing diagnostics session...", "info");
    
    try {
        writeLog("Uploading Chest radiograph to server...", "info");
        updateProgressSteps(0);

        const formData = new FormData();
        formData.append("file", selectedFile);

        const uploadResponse = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        if (!uploadResponse.ok) {
            const errData = await uploadResponse.json();
            throw new Error(errData.detail || "File upload failed.");
        }

        const uploadResult = await uploadResponse.json();
        writeLog(`Upload complete. Processing image...`, "success");

        writeLog("Agent 0: Running Input Validation...", "info");
        updateProgressSteps(1);

        const analyzeResponse = await fetch("/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filepath: uploadResult.filepath })
        });

        if (!analyzeResponse.ok) {
            const errData = await analyzeResponse.json();
            throw new Error(errData.detail || "Analysis execution failed.");
        }

        const analysisResult = await analyzeResponse.json();

        if (analysisResult.status === "rejected") {
            writeLog(`Agent 0 Validation REJECTED: ${analysisResult.validation_prediction}`, "danger");
            throw new Error(analysisResult.message);
        }

        writeLog(`Agent 0 Validation ACCEPTED - Chest radiograph confirmed.`, "success");
        updateProgressSteps(2);

        await sleep(300);
        writeLog(`Agent 1: Pneumonia Detection (DenseNet121)...`, "info");
        updateProgressSteps(3);
        writeLog(`Agent 1 Complete. Prediction: ${analysisResult.prediction}`, "success");

        await sleep(300);
        writeLog(`Agent 2: Confidence Calibration (Temperature Scaling)...`, "info");
        updateProgressSteps(4);
        writeLog(`Agent 2 Complete. Calibrated confidence: ${(analysisResult.calibrated_confidence * 100).toFixed(2)}%`, "success");

        await sleep(300);
        writeLog(`Agent 3: Grad-CAM Explainability...`, "info");
        updateProgressSteps(5);
        writeLog(`Agent 3 Complete. Heatmaps generated.`, "success");

        await sleep(300);
        writeLog(`Agent 4 & 5: Risk Intelligence & Report Generation...`, "info");
        updateProgressSteps(6);
        writeLog(`Pipeline Complete. Risk Score: ${analysisResult.risk_score.toFixed(2)}`, "success");

        await sleep(400);
        writeLog("Results ready. Displaying analysis...", "success");
        
        currentResults = analysisResult;
        renderResults(analysisResult);
        
        await sleep(400);
        document.getElementById("results-section").style.display = "block";
        document.getElementById("results-section").scrollIntoView({ behavior: 'smooth' });
        
    } catch (error) {
        showError("Pipeline Execution Halted", error.message);
        writeLog(`ERROR: ${error.message}`, "danger");
    } finally {
        runBtn.removeAttribute("disabled");
        clearBtn.removeAttribute("disabled");
        loaderPanel.style.display = "none";
    }
}

// ==========================================================================
// RESULTS RENDERING
// ==========================================================================
function renderResults(res) {
    // Diagnosis Badge
    const diagnosisBadge = document.getElementById("diagnosis-badge");
    const diagnosisRisk = document.getElementById("diagnosis-risk");
    
    diagnosisBadge.innerText = res.prediction;
    diagnosisBadge.className = `diagnosis-badge ${res.prediction.toLowerCase()}`;
    
    diagnosisRisk.innerText = `${res.risk_category} Risk`;
    diagnosisRisk.className = `diagnosis-risk ${res.risk_category.toLowerCase()}`;

    // Timestamp
    const now = new Date();
    document.getElementById("analysis-timestamp").innerText = now.toLocaleString();

    // Metrics
    document.getElementById("val-raw-prob").innerText = `${(res.raw_confidence * 100).toFixed(2)}%`;
    document.getElementById("val-calibrated-prob").innerText = `${(res.calibrated_confidence * 100).toFixed(2)}%`;
    document.getElementById("val-conf-level").innerText = res.confidence_level;
    document.getElementById("val-act-score").innerText = res.activation_score.toFixed(4);

    // Risk Score Circle
    document.getElementById("risk-score-display").innerText = res.risk_score.toFixed(2);
    const riskCircleFill = document.querySelector('.risk-circle .fill');
    if (riskCircleFill) {
        riskCircleFill.style.strokeDasharray = RING_CIRCUMFERENCE;
        const offset = RING_CIRCUMFERENCE - (res.risk_score * RING_CIRCUMFERENCE);
        riskCircleFill.style.strokeDashoffset = offset;
    }

    // Clinical Recommendation
    document.getElementById("txt-clinical-rec").innerText = res.clinical_recommendation;
    document.getElementById("txt-ai-conclusion").innerText = res.conclusion || `${res.prediction} detected with ${res.confidence_level.toLowerCase()} calibrated confidence. ${res.clinical_recommendation}`;

    // Image tabs
    activeImageTab = 'orig';
    switchImgTab('orig');

    // Download links
    document.getElementById("link-download-pdf").href = `/${res.reports.pdf}`;
    document.getElementById("link-download-json").href = `/${res.reports.json}`;
    document.getElementById("link-download-csv").href = `/${res.reports.csv}`;
}

function switchImgTab(type) {
    if (!currentResults) return;
    
    activeImageTab = type;
    
    document.querySelectorAll(".img-tab").forEach(tab => {
        tab.classList.remove("active");
    });
    
    const activeBtn = document.getElementById(`btn-img-${type}`);
    if (activeBtn) activeBtn.classList.add("active");
    
    let imgPath = "";
    if (type === 'orig') imgPath = `/${currentResults.original_image_path}`;
    else if (type === 'gc') imgPath = `/${currentResults.overlay_image_path}`;
    else if (type === 'gcpp') imgPath = `/${currentResults.overlay_pp_image_path}`;
    else if (type === 'heat') imgPath = `/${currentResults.heatmap_image_path}`;
    
    document.getElementById("result-view-img").src = `${imgPath}?t=${new Date().getTime()}`;
}

// ==========================================================================
// UTILITY FUNCTIONS
// ==========================================================================
function updateProgressSteps(step) {
    const steps = document.querySelectorAll('.progress-step .step-circle');
    steps.forEach((s, i) => {
        if (i < step) {
            s.classList.add('completed');
            s.style.background = 'var(--success-green)';
        } else if (i === step) {
            s.classList.add('active');
            s.style.background = 'var(--primary-green-dark)';
        } else {
            s.style.background = 'var(--border-gray)';
        }
    });
}

function writeLog(text, className = "") {
    const logBox = document.getElementById("console-logs");
    const line = document.createElement("div");
    line.className = `log-line`;
    line.style.color = className === 'success' ? '#66BB6A' : className === 'danger' ? '#EF5350' : '#FFF';
    line.innerText = `> ${text}`;
    logBox.appendChild(line);
    logBox.scrollTop = logBox.scrollHeight;
}

function showError(title, message) {
    const banner = document.getElementById("error-banner");
    document.getElementById("error-title").innerText = title;
    document.getElementById("error-message").innerText = message;
    banner.style.display = "flex";
    banner.scrollIntoView({ behavior: 'smooth' });
}

async function checkHealth() {
    try {
        const response = await fetch("/health");
        const data = await response.json();
        
        if (data.status === "healthy") {
            // System is online, updates can be made if needed
        }
    } catch (e) {
        // Handle offline state silently
    }
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// ==========================================================================
// STATISTICS ANIMATION
// ==========================================================================
function animateStatistics() {
    const stats = document.querySelectorAll('[data-target]');
    stats.forEach(stat => {
        const target = parseInt(stat.getAttribute('data-target'));
        animateCounter(stat, target);
    });
}

function animateCounter(element, target) {
    let current = 0;
    const increment = target / 50;
    const interval = setInterval(() => {
        current += increment;
        if (current >= target) {
            element.innerText = target;
            clearInterval(interval);
        } else {
            element.innerText = Math.floor(current);
        }
    }, 30);
}

// Intersection Observer for scroll animations
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.animation = 'fadeIn 0.6s ease forwards';
            observer.unobserve(entry.target);
        }
    });
}, observerOptions);

document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('section').forEach(section => {
        section.style.opacity = '0';
        observer.observe(section);
    });
});

