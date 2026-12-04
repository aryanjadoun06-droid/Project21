"use strict";

/**
 * Core application navigation, live health polling, and shared UI helpers.
 */
window.PillVision = window.PillVision || {};

const COMPONENT_LABELS = {
    api: "FastAPI Server",
    vision_model: "YOLO ONNX Model",
    drug_database: "SQLite Drug Database",
    interaction_store: "Interaction Dataset",
    ollama_slm: "Local Ollama SLM",
};

const VIEW_TITLES = {
    overview: "Safety Overview",
    scan: "New Pill Scan & Audit",
    history: "Medication History",
    reports: "Safety Reports",
    database: "Local Drug Database",
    settings: "System Settings & Status",
};

function formatStatusLabel(status) {
    return String(status || "unknown")
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

window.PillVision.showToast = function showToast(message) {
    const toast = document.getElementById("global-toast");
    if (!toast) return;
    toast.textContent = message;
    toast.classList.remove("hidden");
    setTimeout(() => {
        toast.classList.add("hidden");
    }, 4000);
};

window.PillVision.switchView = function switchView(viewName) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view-section").forEach((section) => {
        section.classList.toggle("active", section.id === `view-${viewName}`);
    });
    const titleEl = document.getElementById("page-title");
    if (titleEl && VIEW_TITLES[viewName]) {
        titleEl.textContent = VIEW_TITLES[viewName];
    }
    const sidebar = document.getElementById("sidebar");
    if (sidebar) {
        sidebar.classList.remove("open");
    }

    if (viewName === "overview" || viewName === "history" || viewName === "reports") {
        if (typeof window.PillVision.loadHistoryAndOverview === "function") {
            window.PillVision.loadHistoryAndOverview();
        }
    }
    if (viewName === "database" && typeof window.PillVision.loadDrugDatabase === "function") {
        window.PillVision.loadDrugDatabase();
    }
};

window.PillVision.loadSystemHealth = async function loadSystemHealth() {
    const overallBadge = document.getElementById("overall-status-badge");
    const modelPill = document.getElementById("model-availability-pill");
    const grid = document.getElementById("components-grid");
    const errorEl = document.getElementById("health-error");

    if (errorEl) {
        errorEl.classList.add("hidden");
        errorEl.textContent = "";
    }

    try {
        const response = await fetch("/api/health", { cache: "no-store" });
        if (!response.ok) {
            throw new Error(`Health endpoint returned HTTP ${response.status}`);
        }
        const data = await response.json();
        window.PillVision.healthData = data;

        const isOk = data.status === "ok";
        if (overallBadge) {
            overallBadge.textContent = isOk ? "All Subsystems Ready" : "Local Core Ready";
            overallBadge.className = `badge ${isOk ? "badge-ok" : "badge-local"}`;
        }

        const vision = data.components?.vision_model;
        if (modelPill && vision) {
            modelPill.textContent = vision.available
                ? "YOLO ONNX Ready"
                : "best.onnx Missing (Demo Mode Optional)";
            modelPill.className = `badge ${vision.available ? "badge-ok" : "badge-warn"}`;
        }

        if (grid) {
            grid.innerHTML = "";
            for (const [key, info] of Object.entries(data.components || {})) {
                const tile = document.createElement("article");
                tile.className = "component-tile";

                const top = document.createElement("div");
                top.className = "component-top";

                const name = document.createElement("strong");
                name.textContent = COMPONENT_LABELS[key] || key;

                const statusBadge = document.createElement("span");
                statusBadge.className = `badge ${info.available ? "badge-ok" : "badge-warn"}`;
                statusBadge.textContent = formatStatusLabel(info.status);

                const detail = document.createElement("p");
                detail.className = "muted-text";
                detail.textContent = info.detail;

                top.append(name, statusBadge);
                tile.append(top, detail);
                grid.appendChild(tile);
            }
        }
    } catch (error) {
        if (overallBadge) {
            overallBadge.textContent = "Backend Unreachable";
            overallBadge.className = "badge badge-err";
        }
        if (errorEl) {
            errorEl.textContent = `Unable to fetch system status: ${error.message}`;
            errorEl.classList.remove("hidden");
        }
    }
};

document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".nav-item").forEach((btn) => {
        btn.addEventListener("click", () => {
            window.PillVision.switchView(btn.dataset.view);
        });
    });

    const mobileMenuBtn = document.getElementById("mobile-menu-btn");
    const sidebar = document.getElementById("sidebar");
    if (mobileMenuBtn && sidebar) {
        mobileMenuBtn.addEventListener("click", () => {
            sidebar.classList.toggle("open");
        });
    }

    const refreshHealthBtn = document.getElementById("refresh-health-btn");
    if (refreshHealthBtn) {
        refreshHealthBtn.addEventListener("click", window.PillVision.loadSystemHealth);
    }

    window.PillVision.loadSystemHealth();
});
