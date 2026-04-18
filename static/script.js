/* ============================================================
   script.js — X-Ray AI Diagnosis | Grad-CAM++ Platform
   ============================================================ */

"use strict";

// ── State ──────────────────────────────────────────────────────
let selectedFile    = null;
let originalDataURL = null;   // base64 of original X-ray (from FileReader)

// ── DOM refs ───────────────────────────────────────────────────
const uploadZone     = document.getElementById("uploadZone");
const fileInput      = document.getElementById("fileInput");
const analyzeBtn     = document.getElementById("analyzeBtn");
const downloadPdfBtn = document.getElementById("downloadPdfBtn");
const compareCard    = document.getElementById("compareCard");
const imgOriginal    = document.getElementById("imgOriginal");
const imgGradcam     = document.getElementById("imgGradcam");
const loadingCard    = document.getElementById("loadingCard");
const loadingMsg     = document.getElementById("loadingMsg");
const errorBox       = document.getElementById("errorBox");
const resultsCard    = document.getElementById("resultsCard");
const apiStatus      = document.getElementById("apiStatus");

// ── Upload zone ─────────────────────────────────────────────────
uploadZone.addEventListener("click", () => fileInput.click());

uploadZone.addEventListener("dragover", e => {
    e.preventDefault();
    uploadZone.classList.add("drag-over");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
});

fileInput.addEventListener("change", e => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
});

function handleFile(file) {
    if (file.size > 50 * 1024 * 1024) { showError("File too large (max 50 MB)."); return; }
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = e => {
        originalDataURL = e.target.result;

        // Show original image immediately in compare panel
        imgOriginal.src = originalDataURL;
        imgGradcam.src  = "";
        compareCard.style.display = "block";
        compareCard.querySelector(".gcam-label").textContent = "Grad-CAM++ — waiting for analysis";

        hideError();
        resultsCard.style.display = "none";
        loadingCard.style.display = "none";
        downloadPdfBtn.disabled = true;
    };
    reader.readAsDataURL(file);
}

// ── Analyse ─────────────────────────────────────────────────────
function analyzeImage() {
    if (!selectedFile) { showError("Please select an X-ray image first."); return; }

    const formData = new FormData();
    formData.append("image",      selectedFile);
    formData.append("patient_id", document.getElementById("patientId").value || "Unknown");
    formData.append("age",        document.getElementById("age").value        || "N/A");
    formData.append("gender",     document.getElementById("gender").value     || "N/A");

    // ── Phase 1: show loading ──
    setLoading(true, "Generating SmoothGrad-CAM++ heatmap…");
    hideError();
    resultsCard.style.display = "none";

    fetch("/api/predict", { method: "POST", body: formData })
        .then(r => r.json())
        .then(data => {
            if (!data.success) {
                setLoading(false);
                showError(data.error || "Analysis failed.");
                return;
            }

            // ── Phase 2: show heatmap immediately, keep spinner ──
            if (data.gradcam_image) {
                imgGradcam.src = "data:image/jpeg;base64," + data.gradcam_image;
                compareCard.querySelector(".gcam-label").textContent = "Grad-CAM++ Heatmap";
            }
            if (data.original_image) {
                imgOriginal.src = "data:image/jpeg;base64," + data.original_image;
            }

            setLoading(true, "Analysing pathological regions…");

            // ── Phase 3: reveal results after brief pause ──
            setTimeout(() => {
                setLoading(false);
                renderResults(data);
                downloadPdfBtn.disabled = false;
            }, 1400);
        })
        .catch(err => {
            setLoading(false);
            showError("Network error: " + err.message);
        });
}

// ── Render results ──────────────────────────────────────────────
function renderResults(data) {
    const pred  = data.prediction;
    const conf  = parseFloat(pred.confidence) > 1
                  ? parseFloat(pred.confidence)
                  : parseFloat(pred.confidence) * 100;

    const tier = conf > 80 ? "high" : conf > 65 ? "med" : "low";

    // Header
    document.getElementById("resultHeader").innerHTML = `
        <div class="diag-label">Primary Diagnosis</div>
        <div class="diag-name ${tier}">${pred.disease}</div>
        <div class="diag-interp">${pred.interpretation || ""}</div>
    `;
    document.getElementById("resultHeader").className = "result-header " + tier;

    // Confidence bar
    document.getElementById("confBar").style.width   = Math.min(conf, 100) + "%";
    document.getElementById("confLabel").textContent = conf.toFixed(1) + "%";

    // All predictions
    const preds = data.all_predictions || [];
    document.getElementById("allPreds").innerHTML = preds.map(p => `
        <div class="pred-row" style="animation-delay:${preds.indexOf(p) * 60}ms">
            <span class="pred-name">${p.disease}</span>
            <div class="pred-mini-bar">
                <div class="pred-mini-fill" style="width:${Math.min(p.percentage,100)}%"></div>
            </div>
            <span class="pred-pct">${p.percentage.toFixed(1)}%</span>
        </div>
    `).join("") || "<p style='color:var(--text-dim);font-size:.86rem;'>No predictions above threshold.</p>";

    // Heatmap metrics
    const metrics = data.metrics || {};
    const chips = [
        { label: "Top-10% Energy", val: metrics.TopK_Energy_Ratio != null ? metrics.TopK_Energy_Ratio.toFixed(4) : "—" },
        { label: "Sparsity",       val: metrics.Sparsity          != null ? metrics.Sparsity.toFixed(4)          : "—" },
        { label: "IoU",            val: metrics.IoU               != null ? metrics.IoU.toFixed(4)               : "N/A*" },
        { label: "Dice",           val: metrics.Dice              != null ? metrics.Dice.toFixed(4)              : "N/A*" },
        { label: "Pointing Game",  val: metrics.PointingGame      != null ? (metrics.PointingGame ? "Hit ✓" : "Miss ✗") : "N/A*" },
    ];
    document.getElementById("metricsGrid").innerHTML = chips.map(c => `
        <div class="metric-chip">
            <div class="metric-chip-label">${c.label}</div>
            <div class="metric-chip-val">${c.val}</div>
        </div>
    `).join("");

    resultsCard.style.display = "block";
    resultsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── PDF ─────────────────────────────────────────────────────────
function downloadPdf() {
    alert("PDF download coming soon.\nUse the integrated_system.py script to generate full PDF reports.");
}

// ── Helpers ─────────────────────────────────────────────────────
function setLoading(show, msg = "") {
    loadingCard.style.display = show ? "block" : "none";
    if (msg) loadingMsg.textContent = msg;
}

function showError(msg) {
    errorBox.textContent = "⚠ " + msg;
    errorBox.style.display = "block";
}

function hideError() {
    errorBox.style.display = "none";
}

// ── Health check ────────────────────────────────────────────────
window.addEventListener("load", () => {
    fetch("/api/health")
        .then(r => r.json())
        .then(() => {
            apiStatus.textContent = "✓ API Connected";
            apiStatus.className   = "header-badge ok";
        })
        .catch(() => {
            apiStatus.textContent = "✗ API Offline";
            apiStatus.className   = "header-badge err";
        });
});
