/**
 * script.js  –  Air-Writing Digit Recognition  |  Frontend Logic
 * ================================================================
 * Responsibilities:
 *   • Poll /get_canvas every 150ms to display the live drawing
 *   • Call /predict when user clicks "Predict Digit"
 *   • Call /clear when user clicks "Clear Canvas"
 *   • Update the status bar, confidence bar, probability heatmap,
 *     and the large digit display
 */

"use strict";

/* ── DOM refs ──────────────────────────────────────────────────────────────── */
const videoFeed      = document.getElementById("videoFeed");
const canvasPreview  = document.getElementById("canvasPreview");
const canvasEmpty    = document.getElementById("canvasEmpty");
const digitPlaceholder = document.getElementById("digitPlaceholder");
const digitValue     = document.getElementById("digitValue");
const confFill       = document.getElementById("confFill");
const confPct        = document.getElementById("confPct");
const confidenceRow  = document.getElementById("confidenceRow");
const probGrid       = document.getElementById("probGrid");
const resultMessage  = document.getElementById("resultMessage");
const loader         = document.getElementById("loader");
const statusDot      = document.getElementById("statusDot");
const statusText     = document.getElementById("statusText");
const btnPredict     = document.getElementById("btnPredict");
const btnClear       = document.getElementById("btnClear");
const videoOverlay   = document.getElementById("videoOverlay");
const livePill       = document.getElementById("livePill");

/* ── State ─────────────────────────────────────────────────────────────────── */
let canvasPollInterval = null;
let isCanvasEmpty       = true;
let isPredicting        = false;

/* ═══════════════════════════════════════════════════════════════════════════
   STATUS BAR HELPERS
   ═══════════════════════════════════════════════════════════════════════════ */
function setStatus(text, state = "online") {
  statusText.textContent = text;
  statusDot.className    = "status-dot " + state;
}

/* ═══════════════════════════════════════════════════════════════════════════
   VIDEO FEED ERROR
   ═══════════════════════════════════════════════════════════════════════════ */
function handleVideoError() {
  videoOverlay.classList.add("show");
  videoOverlay.innerHTML = `
    <span class="overlay-icon">⚠️</span>
    <span>Cannot reach webcam stream.<br>Ensure Flask is running on port 5000.</span>`;
  setStatus("Video stream error – check Flask server", "error");
}

videoFeed.addEventListener("load", () => {
  videoOverlay.classList.remove("show");
  setStatus("Camera active – raise your index finger to draw", "online");
});

/* ═══════════════════════════════════════════════════════════════════════════
   CANVAS POLLING  (every 150ms)
   ═══════════════════════════════════════════════════════════════════════════ */
function startCanvasPolling() {
  if (canvasPollInterval) clearInterval(canvasPollInterval);

  canvasPollInterval = setInterval(async () => {
    try {
      const res  = await fetch("/get_canvas");
      const data = await res.json();

      if (data.canvas_image) {
        const src = "data:image/png;base64," + data.canvas_image;

        // Check if canvas has any content by creating an offscreen image
        const tempImg = new Image();
        tempImg.onload = () => {
          // Draw on offscreen canvas to check for non-black pixels
          const offC = document.createElement("canvas");
          offC.width  = tempImg.width;
          offC.height = tempImg.height;
          const ctx = offC.getContext("2d");
          ctx.drawImage(tempImg, 0, 0);
          const pixels = ctx.getImageData(0, 0, offC.width, offC.height).data;
          let hasContent = false;
          for (let i = 0; i < pixels.length; i += 4) {
            if (pixels[i] > 10 || pixels[i+1] > 10 || pixels[i+2] > 10) {
              hasContent = true; break;
            }
          }

          isCanvasEmpty = !hasContent;
          canvasEmpty.classList.toggle("hidden", !isCanvasEmpty);
          canvasPreview.src = src;
        };
        tempImg.src = src;
      }
    } catch (_) {
      /* silent – server may not be ready yet */
    }
  }, 40);
}

/* ═══════════════════════════════════════════════════════════════════════════
   PREDICT
   ═══════════════════════════════════════════════════════════════════════════ */
async function predictDigit() {
  if (isPredicting) return;

  /* Guard: nothing drawn yet */
  if (isCanvasEmpty) {
    showResultMessage("Draw a digit on the virtual canvas first ✍️", "warning");
    shakeBtn(btnPredict);
    return;
  }

  isPredicting = true;
  btnPredict.disabled = true;
  setStatus("Running CNN inference…", "loading");
  showLoader(true);

  try {
    const res  = await fetch("/predict", { method: "POST" });
    const data = await res.json();

    if (data.success) {
      displayResult(data);
      setStatus(
        `Predicted digit: ${data.digit}  |  Confidence: ${data.confidence}%`,
        "online"
      );
    } else {
      clearResult();
      showResultMessage(data.message || "Prediction failed.", "error");
      setStatus("Prediction error – " + (data.message || "unknown"), "error");
    }

    /* Update canvas preview with the snapshot used for prediction */
    if (data.canvas_image) {
      canvasPreview.src = "data:image/png;base64," + data.canvas_image;
    }

  } catch (err) {
    clearResult();
    showResultMessage("Network error – is Flask running?", "error");
    setStatus("Network error", "error");
  } finally {
    isPredicting = false;
    btnPredict.disabled = false;
    showLoader(false);
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   CLEAR CANVAS
   ═══════════════════════════════════════════════════════════════════════════ */
async function clearCanvas() {
  btnClear.disabled = true;

  try {
    const res  = await fetch("/clear", { method: "POST" });
    const data = await res.json();

    if (data.success) {
      canvasPreview.src = "";
      isCanvasEmpty     = true;
      canvasEmpty.classList.remove("hidden");
      clearResult();
      showResultMessage("Canvas cleared – start drawing again 🎨", "success");
      setStatus("Canvas cleared – raise index finger to draw again", "online");
    }
  } catch (_) {
    showResultMessage("Could not reach server to clear canvas.", "error");
  } finally {
    btnClear.disabled = false;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   RESULT DISPLAY HELPERS
   ═══════════════════════════════════════════════════════════════════════════ */
function displayResult(data) {
  /* Large digit */
  digitPlaceholder.hidden = true;
  digitValue.hidden        = false;
  digitValue.textContent   = data.digit;

  /* Re-trigger animation */
  digitValue.style.animation = "none";
  void digitValue.offsetWidth;                 // reflow
  digitValue.style.animation = "";

  /* Confidence bar */
  confidenceRow.hidden   = false;
  confFill.style.width   = data.confidence + "%";
  confPct.textContent    = data.confidence + "%";

  /* Set bar colour based on confidence */
  if (data.confidence >= 80) {
    confFill.style.background = "linear-gradient(90deg, #6c63ff, #00d4aa)";
  } else if (data.confidence >= 50) {
    confFill.style.background = "linear-gradient(90deg, #ffd166, #ff9f43)";
  } else {
    confFill.style.background = "linear-gradient(90deg, #ff6b6b, #ee5a24)";
  }

  /* Probability heatmap */
  renderProbGrid(data.probabilities, data.digit);

  /* Message */
  const emoji = data.confidence >= 85 ? "🎯" : data.confidence >= 60 ? "✅" : "🤔";
  showResultMessage(
    `${emoji}  Digit <strong>${data.digit}</strong> detected with <strong>${data.confidence}%</strong> confidence`,
    "success"
  );
}

function clearResult() {
  digitPlaceholder.hidden = false;
  digitValue.hidden        = true;
  confidenceRow.hidden     = true;
  confFill.style.width     = "0%";
  probGrid.innerHTML       = "";
}

function renderProbGrid(probs, predictedDigit) {
  probGrid.innerHTML = "";

  probs.forEach((p, digit) => {
    const cell = document.createElement("div");
    cell.className = "prob-cell" + (digit === predictedDigit ? " highlight" : "");

    const barWidth = Math.max(0, Math.min(100, p)).toFixed(1);

    cell.innerHTML = `
      <span class="prob-digit">${digit}</span>
      <div class="prob-mini-bar">
        <div class="prob-mini-fill" style="width:${barWidth}%"></div>
      </div>
      <span class="prob-pct">${barWidth}%</span>
    `;
    probGrid.appendChild(cell);
  });
}

function showResultMessage(html, type = "") {
  resultMessage.innerHTML   = html;
  resultMessage.className   = "result-message " + type;
}

function showLoader(visible) {
  loader.hidden = !visible;
}

/* ═══════════════════════════════════════════════════════════════════════════
   MICRO ANIMATIONS
   ═══════════════════════════════════════════════════════════════════════════ */
function shakeBtn(btn) {
  btn.style.animation = "none";
  void btn.offsetWidth;
  btn.style.animation = "shake 0.35s ease";
  btn.addEventListener("animationend", () => { btn.style.animation = ""; }, { once: true });
}

/* Inject shake keyframes dynamically */
const shakeStyle = document.createElement("style");
shakeStyle.textContent = `
  @keyframes shake {
    0%,100% { transform: translateX(0); }
    20%     { transform: translateX(-6px); }
    40%     { transform: translateX(6px); }
    60%     { transform: translateX(-4px); }
    80%     { transform: translateX(4px); }
  }
`;
document.head.appendChild(shakeStyle);

/* ═══════════════════════════════════════════════════════════════════════════
   KEYBOARD SHORTCUTS
   ═══════════════════════════════════════════════════════════════════════════ */
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    predictDigit();
  }
  if (e.key.toLowerCase() === "c") {
    clearCanvas();
  }
});

/* ═══════════════════════════════════════════════════════════════════════════
   INITIALISE
   ═══════════════════════════════════════════════════════════════════════════ */
(function init() {
  /* Build empty probability grid (0-9 cells at 0%) */
  const zeros = Array(10).fill(0);
  renderProbGrid(zeros, -1);

  /* Start polling the server-side canvas */
  startCanvasPolling();

  setStatus("Connecting to camera stream…", "loading");
})();
