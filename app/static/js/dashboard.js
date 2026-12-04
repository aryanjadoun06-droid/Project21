"use strict";

/**
 * Interactive workflow controller for PillVision AI:
 * Overview stats, image upload/preview, detection, manual confirmation,
 * medication safety audit, PDF download, offline TTS, history, and drug DB.
 */
(() => {
    const state = {
        selectedFile: null,
        selectedPreviewUrl: null,
        currentScanId: null,
        allDrugs: [],
        detectionRows: [], // [{ detection_id, predicted_class, confidence, drug_id, caregiver_confirmed, schedule_slot }]
        lastAudit: null,
    };

    function escapeHtml(str) {
        return String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function riskBadgeClass(risk) {
        if (risk === "High" || risk === "Severe") return "badge-err";
        if (risk === "Moderate" || risk === "Requires Verification") return "badge-warn";
        if (risk === "Low") return "badge-ok";
        return "badge-neutral";
    }

    async function ensureDrugCatalogueLoaded() {
        if (state.allDrugs.length > 0) return state.allDrugs;
        const res = await fetch("/api/drugs?limit=200", { cache: "no-store" });
        if (!res.ok) throw new Error("Failed to load local drug catalogue.");
        const data = await res.json();
        state.allDrugs = data.drugs || [];
        return state.allDrugs;
    }

    // --- Overview, History & Reports ---
    async function loadHistoryAndOverview() {
        try {
            const res = await fetch("/api/history?limit=25", { cache: "no-store" });
            if (!res.ok) return;
            const data = await res.json();
            const stats = data.stats || {};

            document.getElementById("kpi-total-scans").textContent = stats.total_scans ?? 0;
            document.getElementById("kpi-pills-detected").textContent = stats.pills_detected ?? 0;
            document.getElementById("kpi-safety-alerts").textContent = stats.safety_alerts ?? 0;
            document.getElementById("kpi-reports-count").textContent = stats.reports_generated ?? 0;

            renderRecentScans(data.recent_scans || []);
            renderHistoryTable(data.recent_scans || []);
            renderReportsList(data.reports || []);
        } catch (err) {
            console.error("Failed to load history:", err);
        }
    }

    function renderRecentScans(scans) {
        const container = document.getElementById("overview-recent-scans");
        if (!container) return;
        if (!scans.length) {
            container.innerHTML = `<p class="muted-text">No scans recorded yet. Start a scan to see results here.</p>`;
            return;
        }
        container.innerHTML = scans
            .slice(0, 5)
            .map((scan) => {
                const meds = (scan.medications || []).join(", ") || "Pending confirmation";
                return `
                    <div class="list-row">
                        <div>
                            <strong>${escapeHtml(scan.scan_id)}</strong>
                            <div class="muted-text">${escapeHtml(meds)}</div>
                        </div>
                        <div class="metrics-inline">
                            <span class="badge ${riskBadgeClass(scan.risk_level)}">${escapeHtml(scan.risk_level)}</span>
                            ${
                                scan.report_id
                                    ? `<a class="btn btn-sm btn-secondary" href="/api/report/${encodeURIComponent(scan.report_id)}">PDF</a>`
                                    : ""
                            }
                        </div>
                    </div>
                `;
            })
            .join("");
    }

    function renderHistoryTable(scans) {
        const container = document.getElementById("history-table-wrap");
        if (!container) return;
        if (!scans.length) {
            container.innerHTML = `<p class="muted-text">No scan history yet.</p>`;
            return;
        }
        container.innerHTML = scans
            .map((scan) => {
                const meds = (scan.medications || []).join(", ") || "No confirmed medications saved";
                const dt = new Date(scan.created_at).toLocaleString();
                return `
                    <div class="list-row">
                        <div>
                            <strong>${escapeHtml(scan.scan_id)}</strong> · <span class="muted-text">${escapeHtml(dt)}</span>
                            <div class="muted-text">Pills: ${scan.pill_count} | Confirmed: ${scan.confirmed_count} | Meds: ${escapeHtml(meds)}</div>
                        </div>
                        <div class="metrics-inline">
                            <span class="badge ${riskBadgeClass(scan.risk_level)}">${escapeHtml(scan.risk_level)}</span>
                            ${
                                scan.report_id
                                    ? `<a class="btn btn-sm btn-primary" href="/api/report/${encodeURIComponent(scan.report_id)}">Download PDF</a>`
                                    : ""
                            }
                        </div>
                    </div>
                `;
            })
            .join("");
    }

    function renderReportsList(reports) {
        const container = document.getElementById("reports-list-wrap");
        if (!container) return;
        if (!reports.length) {
            container.innerHTML = `<p class="muted-text">No PDF safety reports generated yet.</p>`;
            return;
        }
        container.innerHTML = reports
            .map((rep) => {
                const dt = new Date(rep.created_at).toLocaleString();
                return `
                    <div class="list-row">
                        <div>
                            <strong>${escapeHtml(rep.report_id)}</strong> · <span class="muted-text">Scan ${escapeHtml(rep.scan_id)} (${escapeHtml(dt)})</span>
                        </div>
                        <div class="metrics-inline">
                            <span class="badge ${riskBadgeClass(rep.risk_level)}">${escapeHtml(rep.risk_level)}</span>
                            <a class="btn btn-sm btn-primary" href="/api/report/${encodeURIComponent(rep.report_id)}">Download PDF</a>
                        </div>
                    </div>
                `;
            })
            .join("");
    }

    // --- Drug Database View ---
    async function loadDrugDatabase(query = "") {
        const wrap = document.getElementById("drug-table-wrap");
        if (!wrap) return;
        try {
            const url = query
                ? `/api/drugs?q=${encodeURIComponent(query)}&limit=100`
                : "/api/drugs?limit=100";
            const res = await fetch(url, { cache: "no-store" });
            const data = await res.json();
            const drugs = data.drugs || [];
            if (!query && drugs.length) {
                state.allDrugs = drugs;
            }
            if (!drugs.length) {
                wrap.innerHTML = `<p class="muted-text">No medications matched "${escapeHtml(query)}".</p>`;
                return;
            }
            wrap.innerHTML = "";
            drugs.forEach((drug) => {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "drug-card";
                btn.innerHTML = `
                    <strong>${escapeHtml(drug.generic_name)}</strong>
                    <div class="muted-text">${escapeHtml(drug.brand_name || "Generic")} · ${escapeHtml(drug.strength)}</div>
                    <div class="muted-text">${escapeHtml(drug.pill_color)} · ${escapeHtml(drug.pill_shape)} · Imprint: ${escapeHtml(drug.imprint)}</div>
                `;
                btn.addEventListener("click", () => loadDrugDetail(drug.drug_id));
                wrap.appendChild(btn);
            });
        } catch (err) {
            wrap.innerHTML = `<p class="alert alert-error">Failed to load drug catalogue: ${escapeHtml(err.message)}</p>`;
        }
    }

    async function loadDrugDetail(drugId) {
        const panel = document.getElementById("drug-detail-panel");
        if (!panel) return;
        const res = await fetch(`/api/drugs/${encodeURIComponent(drugId)}`);
        if (!res.ok) return;
        const d = await res.json();
        panel.innerHTML = `
            <h4>${escapeHtml(d.generic_name)} (${escapeHtml(d.strength)})</h4>
            <p class="muted-text"><strong>Brand:</strong> ${escapeHtml(d.brand_name || "N/A")}</p>
            <p class="muted-text"><strong>Active Ingredient:</strong> ${escapeHtml(d.active_ingredient)}</p>
            <p class="muted-text"><strong>Drug Class:</strong> ${escapeHtml(d.drug_class)}</p>
            <p class="muted-text"><strong>Appearance:</strong> ${escapeHtml(d.pill_color)}, ${escapeHtml(d.pill_shape)}, Imprint <code>${escapeHtml(d.imprint)}</code></p>
            <p class="muted-text"><strong>YOLO Class Key:</strong> <code>${escapeHtml(d.yolo_class_label)}</code></p>
            <p class="muted-text"><strong>Timing Guidance:</strong> ${escapeHtml(d.timing_guidance || "Follow prescription label.")}</p>
            <p class="muted-text"><strong>Source:</strong> ${escapeHtml(d.identification_reference)}</p>
        `;
    }

    // --- Image Upload & Preview ---
    function setSelectedFile(file) {
        if (!file) return;
        const allowed = ["image/jpeg", "image/png", "image/jpg"];
        const ext = file.name.toLowerCase().split(".").pop();
        if (!allowed.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
            showScanError("Unsupported format. Please select a JPG, JPEG, or PNG photograph.");
            return;
        }
        clearScanError();
        if (state.selectedPreviewUrl) {
            URL.revokeObjectURL(state.selectedPreviewUrl);
        }
        state.selectedFile = file;
        state.selectedPreviewUrl = URL.createObjectURL(file);

        document.getElementById("image-preview").src = state.selectedPreviewUrl;
        document.getElementById("preview-filename").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        document.getElementById("drop-zone-empty").classList.add("hidden");
        document.getElementById("preview-wrapper").classList.remove("hidden");
        document.getElementById("analyze-photo-btn").disabled = false;
    }

    function clearSelectedFile() {
        state.selectedFile = null;
        if (state.selectedPreviewUrl) {
            URL.revokeObjectURL(state.selectedPreviewUrl);
            state.selectedPreviewUrl = null;
        }
        document.getElementById("file-input").value = "";
        document.getElementById("image-preview").removeAttribute("src");
        document.getElementById("preview-wrapper").classList.add("hidden");
        document.getElementById("drop-zone-empty").classList.remove("hidden");
        document.getElementById("analyze-photo-btn").disabled = true;
    }

    function showScanError(msg) {
        const el = document.getElementById("scan-error-alert");
        el.textContent = msg;
        el.classList.remove("hidden");
    }

    function clearScanError() {
        const el = document.getElementById("scan-error-alert");
        el.textContent = "";
        el.classList.add("hidden");
    }

    // --- Detection & Confirmation Rows ---
    async function analyzePhoto() {
        if (!state.selectedFile) return;
        clearScanError();
        const btn = document.getElementById("analyze-photo-btn");
        btn.disabled = true;
        btn.textContent = "Analyzing locally...";

        try {
            await ensureDrugCatalogueLoaded();
            const demoMode = document.getElementById("demo-mode-checkbox").checked;
            const formData = new FormData();
            formData.append("file", state.selectedFile);

            const res = await fetch(`/api/detect?demo_mode=${demoMode ? "true" : "false"}`, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();
            if (!res.ok) {
                throw new Error(data.message || `Detection failed (HTTP ${res.status})`);
            }

            state.currentScanId = data.scan_id;
            renderDetectionResults(data);
            loadHistoryAndOverview();
            document.getElementById("detection-results-card")?.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (err) {
            showScanError(err.message);
        } finally {
            btn.disabled = !state.selectedFile;
            btn.textContent = "Analyze Photograph";
        }
    }

    function renderDetectionResults(data) {
        const card = document.getElementById("detection-results-card");
        card.classList.remove("hidden");
        document.getElementById("audit-results-card").classList.add("hidden");

        document.getElementById("detection-status-text").textContent = data.status_message;
        document.getElementById("det-count-val").textContent = data.detection_count;
        document.getElementById("det-latency-val").textContent = `${data.inference_time_ms} ms`;

        const modeBadge = document.getElementById("det-mode-badge");
        if (data.model_mode === "yolo_onnx") {
            modeBadge.textContent = "YOLO ONNX";
            modeBadge.className = "badge badge-ok";
        } else if (data.model_mode === "demo_cv_contour") {
            modeBadge.textContent = "DEMO CONTOUR MODE";
            modeBadge.className = "badge badge-warn";
        } else {
            modeBadge.textContent = "Model Missing";
            modeBadge.className = "badge badge-err";
        }

        const missingBox = document.getElementById("model-missing-box");
        if (!data.model_available && data.required_model_info) {
            missingBox.innerHTML = `
                <strong>Missing Trained Weights:</strong> Expected ONNX model at <code>${escapeHtml(data.required_model_info.expected_weights_path)}</code>
                (${escapeHtml(data.required_model_info.architecture)}).
                ${data.is_demo_prediction ? "Currently showing OpenCV demo contour regions — assign medications manually below." : "Enable Demo Contour Segmentation above or add medications manually below to test the safety audit."}
            `;
            missingBox.classList.remove("hidden");
        } else {
            missingBox.classList.add("hidden");
        }

        const origImg = document.getElementById("compare-original-img");
        const annImg = document.getElementById("compare-annotated-img");
        if (state.selectedPreviewUrl) {
            origImg.src = state.selectedPreviewUrl;
        }
        if (data.annotated_image_data_url) {
            annImg.src = data.annotated_image_data_url;
        } else if (state.selectedPreviewUrl) {
            annImg.src = state.selectedPreviewUrl;
        }

        state.detectionRows = (data.detections || []).map((det) => {
            const topCandidateId = det.candidates?.[0]?.drug_id || "";
            return {
                detection_id: det.detection_id,
                predicted_class: det.predicted_class,
                confidence: det.confidence,
                uncertain: det.uncertain,
                matching_status: det.matching_status,
                drug_id: topCandidateId,
                caregiver_confirmed: Boolean(topCandidateId && !det.uncertain),
                schedule_slot: "unspecified",
            };
        });

        renderDetectionRows();
    }

    function renderDetectionRows() {
        const list = document.getElementById("detections-list");
        if (!state.detectionRows.length) {
            list.innerHTML = `
                <p class="muted-text">
                    No pill bounding boxes to list. Click <strong>+ Add Medication Manually</strong> to test
                    interaction auditing or upload a clearer photo.
                </p>
            `;
            return;
        }

        list.innerHTML = "";
        state.detectionRows.forEach((row, index) => {
            const div = document.createElement("div");
            div.className = "pill-row";

            const optionsHtml = [
                `<option value="">-- Select Medication --</option>`,
                ...state.allDrugs.map(
                    (d) =>
                        `<option value="${escapeHtml(d.drug_id)}" ${
                            row.drug_id === d.drug_id ? "selected" : ""
                        }>${escapeHtml(d.generic_name)} ${escapeHtml(d.strength)} (${escapeHtml(d.imprint)})</option>`
                ),
            ].join("");

            const slotOptions = ["unspecified", "morning", "afternoon", "evening", "bedtime"]
                .map(
                    (s) =>
                        `<option value="${s}" ${row.schedule_slot === s ? "selected" : ""}>Schedule: ${s}</option>`
                )
                .join("");

            div.innerHTML = `
                <div>
                    <strong>Pill #${index + 1}</strong> · <code>${escapeHtml(row.predicted_class)}</code>
                    <div class="muted-text">
                        Conf: ${row.confidence !== null ? `${Math.round(row.confidence * 100)}%` : "Manual"}
                        ${row.uncertain ? `<span class="badge badge-warn">Uncertain</span>` : ""}
                    </div>
                </div>
                <div>
                    <select data-action="drug" aria-label="Select medication for pill ${index + 1}">${optionsHtml}</select>
                </div>
                <div>
                    <select data-action="slot" aria-label="Schedule slot for pill ${index + 1}">${slotOptions}</select>
                </div>
                <div class="metrics-inline">
                    <label class="checkbox-label">
                        <input type="checkbox" data-action="confirm" ${row.caregiver_confirmed ? "checked" : ""}>
                        <span>Confirmed</span>
                    </label>
                    <button type="button" class="btn btn-sm btn-danger-outline" data-action="remove">✕</button>
                </div>
            `;

            div.querySelector('[data-action="drug"]').addEventListener("change", (e) => {
                row.drug_id = e.target.value;
                if (row.drug_id) {
                    row.caregiver_confirmed = true;
                    div.querySelector('[data-action="confirm"]').checked = true;
                }
            });
            div.querySelector('[data-action="slot"]').addEventListener("change", (e) => {
                row.schedule_slot = e.target.value;
            });
            div.querySelector('[data-action="confirm"]').addEventListener("change", (e) => {
                row.caregiver_confirmed = e.target.checked;
            });
            div.querySelector('[data-action="remove"]').addEventListener("click", () => {
                state.detectionRows.splice(index, 1);
                renderDetectionRows();
            });

            list.appendChild(div);
        });
    }

    async function addManualMedicationRow() {
        await ensureDrugCatalogueLoaded();
        state.detectionRows.push({
            detection_id: `manual_${Date.now()}`,
            predicted_class: "manual_entry",
            confidence: null,
            uncertain: false,
            matching_status: "caregiver_confirmed",
            drug_id: state.allDrugs[0]?.drug_id || "",
            caregiver_confirmed: true,
            schedule_slot: "unspecified",
        });
        document.getElementById("detection-results-card").classList.remove("hidden");
        renderDetectionRows();
    }

    // --- Safety Audit Execution ---
    async function runSafetyAudit() {
        const validRows = state.detectionRows.filter((r) => r.drug_id);
        if (!validRows.length) {
            window.PillVision.showToast("Select at least one medication before running the safety audit.");
            return;
        }

        const btn = document.getElementById("run-audit-btn");
        btn.disabled = true;
        btn.textContent = "Running Safety Audit...";

        try {
            const payload = {
                scan_id: state.currentScanId,
                medications: validRows.map((r) => ({
                    detection_id: r.detection_id,
                    drug_id: r.drug_id,
                    predicted_class: r.predicted_class,
                    confidence: r.confidence,
                    caregiver_confirmed: r.caregiver_confirmed,
                    schedule_slot: r.schedule_slot,
                })),
                include_slm_explanation: document.getElementById("use-slm-checkbox").checked,
                generate_report: true,
            };

            const res = await fetch("/api/audit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const audit = await res.json();
            if (!res.ok) {
                throw new Error(audit.message || `Audit failed (HTTP ${res.status})`);
            }

            state.lastAudit = audit;
            renderAuditResults(audit);
            loadHistoryAndOverview();
        } catch (err) {
            window.PillVision.showToast(`Audit error: ${err.message}`);
        } finally {
            btn.disabled = false;
            btn.textContent = "Run Medication Safety Audit";
        }
    }

    function renderAuditResults(audit) {
        const card = document.getElementById("audit-results-card");
        card.classList.remove("hidden");
        document.getElementById("voice-player-box").classList.add("hidden");

        document.getElementById("audit-meta-text").textContent =
            `Scan ${audit.scan_id} · Report ${audit.report_id || "N/A"} · ${audit.confirmed_medications.length} medication(s) audited`;

        const riskBadge = document.getElementById("audit-risk-badge");
        riskBadge.textContent = `Risk: ${audit.overall_risk}`;
        riskBadge.className = `badge ${riskBadgeClass(audit.overall_risk)}`;

        const pdfBtn = document.getElementById("download-pdf-btn");
        if (audit.report_id) {
            pdfBtn.href = `/api/report/${encodeURIComponent(audit.report_id)}`;
            pdfBtn.classList.remove("hidden");
        } else {
            pdfBtn.classList.add("hidden");
        }

        const slm = audit.slm_explanation;
        const slmLabel =
            slm.status === "ollama_verified"
                ? `Local SLM (${slm.model_used})`
                : "Deterministic Rule-Based Summary";

        const interactionsHtml = audit.interaction_findings.length
            ? audit.interaction_findings
                  .map((f) => {
                      const cls =
                          f.severity === "Severe"
                              ? "sev-severe"
                              : f.severity === "Moderate"
                              ? "sev-moderate"
                              : !f.known_pair
                              ? "sev-unknown"
                              : "";
                      return `
                        <div class="finding-card ${cls}">
                            <strong>[${escapeHtml(f.severity)}] ${escapeHtml(f.drug_a)} + ${escapeHtml(f.drug_b)}</strong>
                            <p>${escapeHtml(f.description)}</p>
                            <div class="muted-text">Action: ${escapeHtml(f.recommended_action)} · Source: ${escapeHtml(f.evidence_source)}</div>
                        </div>
                      `;
                  })
                  .join("")
            : `<p class="muted-text">Fewer than two valid medications; no pairwise interaction check needed.</p>`;

        const duplicatesHtml = audit.duplicate_findings.length
            ? audit.duplicate_findings
                  .map(
                      (d) => `
                        <div class="finding-card sev-severe">
                            <strong>[${escapeHtml(d.severity)}] ${escapeHtml(d.item_name)}</strong>
                            <p>${escapeHtml(d.message)}</p>
                            <div class="muted-text">${escapeHtml(d.recommended_action)}</div>
                        </div>
                      `
                  )
                  .join("")
            : `<p class="muted-text">No duplicate medications or duplicate active ingredients found.</p>`;

        const scheduleHtml = audit.schedule_findings.length
            ? audit.schedule_findings
                  .map(
                      (s) => `
                        <div class="finding-card sev-moderate">
                            <strong>[${escapeHtml(s.severity)}] ${escapeHtml(s.involved_drugs.join(" + "))}</strong>
                            <p>${escapeHtml(s.message)}</p>
                        </div>
                      `
                  )
                  .join("")
            : `<p class="muted-text">No schedule conflicts detected from supplied time slots.</p>`;

        const missingHtml = audit.missing_info_findings.length
            ? audit.missing_info_findings
                  .map(
                      (m) => `
                        <div class="finding-card">
                            <strong>[${escapeHtml(m.severity)}] ${escapeHtml(m.subject)}</strong>
                            <p>${escapeHtml(m.message)}</p>
                        </div>
                      `
                  )
                  .join("")
            : `<p class="muted-text">All entries have confirmed metadata and schedule slots.</p>`;

        document.getElementById("audit-sections").innerHTML = `
            <div class="audit-block">
                <h4>Caregiver Explanation <span class="badge badge-local">${escapeHtml(slmLabel)}</span></h4>
                <p>${escapeHtml(slm.explanation.summary)}</p>
                ${
                    slm.fallback_reason
                        ? `<p class="muted-text">Note: ${escapeHtml(slm.fallback_reason)}</p>`
                        : ""
                }
            </div>
            <div class="audit-block">
                <h4>Drug-Drug Interaction Findings</h4>
                ${interactionsHtml}
            </div>
            <div class="audit-block">
                <h4>Duplicate Medications &amp; Active Ingredients</h4>
                ${duplicatesHtml}
            </div>
            <div class="audit-block">
                <h4>Schedule &amp; Missing Information Warnings</h4>
                ${scheduleHtml}
                ${missingHtml}
            </div>
            <div class="audit-block">
                <h4>Caregiver Safety Checklist &amp; References</h4>
                <ul>${audit.safety_checklist.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
                <p class="muted-text"><strong>References:</strong> ${escapeHtml(audit.evidence_references.join(" | "))}</p>
                <p class="muted-text"><strong>Medical Disclaimer:</strong> ${escapeHtml(audit.disclaimer)}</p>
            </div>
        `;
    }

    async function playVoiceSummary() {
        if (!state.lastAudit) return;
        const box = document.getElementById("voice-player-box");
        const player = document.getElementById("voice-audio-player");
        const spokenEl = document.getElementById("voice-spoken-text");
        const badge = document.getElementById("voice-engine-badge");

        box.classList.remove("hidden");
        spokenEl.textContent = "Generating offline voice summary...";

        try {
            const res = await fetch("/api/voice", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ report_id: state.lastAudit.report_id }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.message || "Voice generation failed");

            badge.textContent = data.engine;
            spokenEl.textContent = data.spoken_text;

            if (data.audio_available && data.audio_url) {
                player.src = data.audio_url;
                player.classList.remove("hidden");
                player.play().catch(() => {});
            } else {
                player.classList.add("hidden");
                if ("speechSynthesis" in window) {
                    window.speechSynthesis.cancel();
                    window.speechSynthesis.speak(new SpeechSynthesisUtterance(data.spoken_text));
                }
            }
        } catch (err) {
            spokenEl.textContent = `Voice summary unavailable: ${err.message}`;
        }
    }

    async function purgeSessionCache() {
        if (!state.currentScanId) return;
        await fetch(`/api/detect/${encodeURIComponent(state.currentScanId)}`, { method: "DELETE" });
        window.PillVision.showToast(`Cleared cached image artifacts for ${state.currentScanId}.`);
    }

    // --- Wire Event Listeners ---
    document.addEventListener("DOMContentLoaded", () => {
        document.getElementById("cta-start-scan")?.addEventListener("click", () => window.PillVision.switchView("scan"));
        document.getElementById("overview-go-scan-btn")?.addEventListener("click", () => window.PillVision.switchView("scan"));
        document.getElementById("overview-go-drugs-btn")?.addEventListener("click", () => window.PillVision.switchView("database"));
        document.getElementById("refresh-overview-btn")?.addEventListener("click", loadHistoryAndOverview);
        document.getElementById("refresh-history-btn")?.addEventListener("click", loadHistoryAndOverview);
        document.getElementById("refresh-reports-btn")?.addEventListener("click", loadHistoryAndOverview);

        const dropZone = document.getElementById("drop-zone");
        const fileInput = document.getElementById("file-input");

        document.getElementById("browse-file-btn")?.addEventListener("click", (e) => {
            e.stopPropagation();
            fileInput.click();
        });
        document.getElementById("replace-image-btn")?.addEventListener("click", (e) => {
            e.stopPropagation();
            fileInput.click();
        });
        document.getElementById("remove-image-btn")?.addEventListener("click", (e) => {
            e.stopPropagation();
            clearSelectedFile();
        });
        dropZone?.addEventListener("click", () => {
            if (!state.selectedFile) fileInput.click();
        });
        dropZone?.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });
        dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
        dropZone?.addEventListener("drop", (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
            if (e.dataTransfer?.files?.length) {
                setSelectedFile(e.dataTransfer.files[0]);
            }
        });
        fileInput?.addEventListener("change", () => {
            if (fileInput.files?.length) setSelectedFile(fileInput.files[0]);
        });

        document.getElementById("analyze-photo-btn")?.addEventListener("click", analyzePhoto);
        document.getElementById("add-manual-med-btn")?.addEventListener("click", addManualMedicationRow);
        document.getElementById("clear-scan-photos-btn")?.addEventListener("click", purgeSessionCache);
        document.getElementById("run-audit-btn")?.addEventListener("click", runSafetyAudit);
        document.getElementById("play-voice-btn")?.addEventListener("click", playVoiceSummary);

        document.getElementById("drug-search-btn")?.addEventListener("click", () => {
            loadDrugDatabase(document.getElementById("drug-search-input").value.trim());
        });
        document.getElementById("drug-search-input")?.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                loadDrugDatabase(e.target.value.trim());
            }
        });

        window.PillVision.loadHistoryAndOverview = loadHistoryAndOverview;
        window.PillVision.loadDrugDatabase = loadDrugDatabase;
        loadHistoryAndOverview();
    });
})();
