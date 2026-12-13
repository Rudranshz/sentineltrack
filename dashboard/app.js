"use strict";

const state = {
  alarmEnabled: false,
  audioCtx: null,
  seenCriticalKeys: new Set(),
  selectedCameraId: "cam-01",
  selectedAssetId: null,
  selectedIncidentId: null,
  cameras: [],
};

function esc(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error((data && data.detail) || `HTTP ${res.status}`);
  }
  return data;
}

/* -------------------- Web Audio CRITICAL Alarm -------------------- */
function ensureAudioContext() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) {
      state.audioCtx = new Ctx();
    }
  }
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    state.audioCtx.resume();
  }
}

function playCriticalAlarmChime() {
  ensureAudioContext();
  if (!state.audioCtx) return;
  const ctx = state.audioCtx;
  const freqs = [880, 660, 880];
  freqs.forEach((freq, idx) => {
    const start = ctx.currentTime + idx * 0.18;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(freq, start);
    gain.gain.setValueAtTime(0.001, start);
    gain.gain.exponentialRampToValueAtTime(0.22, start + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.16);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + 0.17);
  });
}

function toggleAlarmSound() {
  ensureAudioContext();
  state.alarmEnabled = !state.alarmEnabled;
  const btn = document.getElementById("alarm-toggle-btn");
  btn.textContent = state.alarmEnabled ? "Alarm Sound: ON" : "Alarm Sound: OFF";
  btn.classList.toggle("active-alarm", state.alarmEnabled);
  if (state.alarmEnabled) {
    playCriticalAlarmChime();
  }
}

/* -------------------- Tabs -------------------- */
function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${target}`).classList.add("active");
      refreshActiveTab(target);
    });
  });
}

async function refreshActiveTab(tabName) {
  if (tabName === "monitor") {
    await Promise.all([loadAlerts(), loadAssets()]);
  } else if (tabName === "incidents") {
    await loadIncidents();
  } else if (tabName === "registry") {
    await Promise.all([loadPersons(), loadAssets(), loadCheckouts()]);
  } else if (tabName === "privacy") {
    await Promise.all([loadPrivacyStatus(), loadAuditLogs()]);
  }
}

/* -------------------- Health & Cameras -------------------- */
async function loadHealthAndCameras() {
  try {
    const [health, cams] = await Promise.all([apiJson("/health"), apiJson("/cameras")]);
    document.getElementById("health-dot").classList.add("ok");
    document.getElementById("health-pill").textContent =
      `WAL: ${health.db.journal_mode} | ${health.models.detector.backend} | ${health.clock_mode}`;

    state.cameras = cams;
    const select = document.getElementById("camera-select");
    const prev = select.value || state.selectedCameraId;
    select.innerHTML = cams
      .map((c) => `<option value="${esc(c.id)}">${esc(c.id)} — ${esc(c.name)} (${c.buffered_frames} buffered)</option>`)
      .join("");
    if (cams.some((c) => c.id === prev)) {
      select.value = prev;
      state.selectedCameraId = prev;
    } else if (cams.length > 0) {
      state.selectedCameraId = cams[0].id;
      select.value = cams[0].id;
    }
  } catch (err) {
    document.getElementById("health-dot").classList.remove("ok");
    document.getElementById("health-pill").textContent = `Offline: ${err.message}`;
  }
}

function attachStream(cameraId) {
  const img = document.getElementById("live-stream-img");
  const url = `/cameras/${encodeURIComponent(cameraId)}/stream?t=${Date.now()}`;
  img.src = url;
  document.getElementById("stream-url-label").textContent = `/cameras/${cameraId}/stream`;
}

/* -------------------- Live Alert Feed -------------------- */
async function loadAlerts() {
  const alerts = await apiJson("/alerts?limit=30");
  const box = document.getElementById("alert-feed");
  if (!alerts.length) {
    box.innerHTML = `<div class="empty-state">No alerts triggered yet.</div>`;
    return;
  }

  let newCriticalDetected = false;
  alerts.forEach((a) => {
    const key = `${a.incident_id || a.asset_id}:${a.occurred_at}:${a.severity}`;
    if (a.severity === "CRITICAL" && a.sound_alarm && !state.seenCriticalKeys.has(key)) {
      if (state.seenCriticalKeys.size > 0 || state.alarmEnabled) {
        newCriticalDetected = true;
      }
      state.seenCriticalKeys.add(key);
    } else if (a.severity === "CRITICAL") {
      state.seenCriticalKeys.add(key);
    }
  });
  if (newCriticalDetected && state.alarmEnabled) {
    playCriticalAlarmChime();
  }

  box.innerHTML = alerts
    .map((a) => {
      const sevClass = esc(a.severity);
      const pillClass = a.severity === "CRITICAL" ? "pill-critical" : a.severity === "WARNING" ? "pill-warning" : "pill-info";
      const reasons = (a.reasons || []).map((r) => esc(r.label)).join("; ");
      const lat = a.alert_latency_ms !== null && a.alert_latency_ms !== undefined ? ` | Alert latency: ${Number(a.alert_latency_ms).toFixed(1)} ms` : "";
      const inspectBtn = a.incident_id
        ? `<button class="btn btn-small btn-primary" onclick="openIncident('${esc(a.incident_id)}')">Inspect ${esc(a.incident_id)}</button>`
        : "";
      return `
        <div class="alert-item ${sevClass}">
          <div class="card-header" style="margin-bottom:4px;">
            <span><span class="pill ${pillClass}">${sevClass}</span> <strong>${esc(a.asset_id)}</strong> on ${esc(a.camera_id)} (Score: ${a.threat_score}/100)</span>
            ${inspectBtn}
          </div>
          <div class="small">${reasons || "Activity recorded"}</div>
          <div class="small muted">${esc(a.occurred_at)}${lat}</div>
        </div>`;
    })
    .join("");
}

/* -------------------- Assets & 2D Floor-Plan Trail Canvas -------------------- */
async function loadAssets() {
  const assets = await apiJson("/assets");
  document.getElementById("assets-count-label").textContent = `${assets.length} asset(s)`;
  const tbody = document.getElementById("assets-table-body");
  tbody.innerHTML = assets
    .map((a) => {
      const stPill = a.current_state === "missing" || a.current_state === "concealed" ? "pill-critical" : a.current_state === "in_place" ? "pill-ok" : "pill-warning";
      return `
        <tr>
          <td><strong>${esc(a.id)}</strong></td>
          <td>${esc(a.name)}</td>
          <td><span class="pill ${stPill}">${esc(a.current_state)}</span></td>
          <td>${esc(a.last_camera_id || a.home_camera_id)}</td>
          <td>${a.high_value ? "YES" : "No"}</td>
          <td><button class="btn btn-small btn-secondary" onclick="viewAssetTrail('${esc(a.id)}')">View Trail</button></td>
        </tr>`;
    })
    .join("");

  const checkoutAssetSel = document.getElementById("checkout-asset-select");
  checkoutAssetSel.innerHTML = assets.map((a) => `<option value="${esc(a.id)}">${esc(a.id)} — ${esc(a.name)}</option>`).join("");

  if (!state.selectedAssetId && assets.length > 0) {
    await viewAssetTrail(assets[0].id);
  }
}

function bboxCenter(box) {
  if (!Array.isArray(box) || box.length < 4) return null;
  return [(Number(box[0]) + Number(box[2])) / 2, (Number(box[1]) + Number(box[3])) / 2];
}

function polygonCenter(poly) {
  if (!Array.isArray(poly) || !poly.length) return null;
  let sx = 0;
  let sy = 0;
  poly.forEach((pt) => { sx += Number(pt[0]); sy += Number(pt[1]); });
  return [sx / poly.length, sy / poly.length];
}

async function viewAssetTrail(assetId) {
  state.selectedAssetId = assetId;
  document.getElementById("trail-asset-label").textContent = assetId;
  const [history, loc] = await Promise.all([
    apiJson(`/assets/${encodeURIComponent(assetId)}/history`),
    apiJson(`/assets/${encodeURIComponent(assetId)}/location`),
  ]);
  drawTrailCanvas(history, loc);
}
window.viewAssetTrail = viewAssetTrail;

function drawTrailCanvas(history, loc) {
  const canvas = document.getElementById("trail-canvas");
  const ctx = canvas.getContext("2d");
  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  const cam = state.cameras.find((c) => c.id === loc.home_camera_id) || state.cameras[0];
  const fw = cam && cam.floorplan_size ? cam.floorplan_size[0] : 1280;
  const fh = cam && cam.floorplan_size ? cam.floorplan_size[1] : 720;
  const sx = cw / fw;
  const sy = ch / fh;

  // Grid backdrop
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= cw; gx += 64) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, ch); ctx.stroke();
  }
  for (let gy = 0; gy <= ch; gy += 60) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(cw, gy); ctx.stroke();
  }

  // Exit polygons
  if (cam && Array.isArray(cam.exit_polygons)) {
    cam.exit_polygons.forEach((ep) => {
      if (!ep.points || ep.points.length < 3) return;
      ctx.beginPath();
      ep.points.forEach((pt, idx) => {
        if (idx === 0) ctx.moveTo(pt[0] * sx, pt[1] * sy);
        else ctx.lineTo(pt[0] * sx, pt[1] * sy);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(239, 68, 68, 0.16)";
      ctx.strokeStyle = "#ef4444";
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fca5a5";
      ctx.font = "11px sans-serif";
      ctx.fillText(`EXIT: ${ep.name}`, ep.points[0][0] * sx + 4, ep.points[0][1] * sy + 14);
    });
  }

  // Home polygon
  const hp = history.initial_position && history.initial_position.polygon;
  if (Array.isArray(hp) && hp.length >= 3) {
    ctx.beginPath();
    hp.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt[0] * sx, pt[1] * sy);
      else ctx.lineTo(pt[0] * sx, pt[1] * sy);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#6ee7b7";
    ctx.font = "11px sans-serif";
    ctx.fillText("HOME ZONE", hp[0][0] * sx + 4, hp[0][1] * sy - 4);
  }

  // Collect trail waypoints: initial -> events -> current position
  const points = [];
  const initC = polygonCenter(hp);
  if (initC) points.push({ x: initC[0] * sx, y: initC[1] * sy, label: "START" });

  (history.trail || []).forEach((ev) => {
    const c = bboxCenter(ev.position_bbox);
    if (c) points.push({ x: c[0] * sx, y: c[1] * sy, label: ev.event_type });
  });

  const curPos = history.current_position && history.current_position.position;
  if (Array.isArray(curPos) && curPos.length === 4 && typeof curPos[0] === "number") {
    const cc = bboxCenter(curPos);
    if (cc) points.push({ x: cc[0] * sx, y: cc[1] * sy, label: `NOW (${loc.current_state})` });
  }

  if (points.length >= 2) {
    ctx.beginPath();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    points.forEach((p, idx) => {
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();
  }

  points.forEach((p, idx) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, idx === points.length - 1 ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = idx === 0 ? "#10b981" : idx === points.length - 1 ? "#f59e0b" : "#38bdf8";
    ctx.fill();
    if (idx === 0 || idx === points.length - 1) {
      ctx.fillStyle = "#f8fafc";
      ctx.font = "11px sans-serif";
      ctx.fillText(p.label, p.x + 8, p.y + 4);
    }
  });

  const holder = loc.current_holder ? `${loc.current_holder.label || loc.current_holder.person_id || "Unknown"}` : "None";
  const chainTxt = (history.handover_chain || [])
    .map((h) => `${h.from_label} → ${h.to_label}`)
    .join(" | ") || "None";
  document.getElementById("trail-meta").innerHTML =
    `<strong>State:</strong> ${esc(loc.current_state)} | <strong>Camera:</strong> ${esc(loc.last_camera_id || loc.home_camera_id)} | ` +
    `<strong>Last Holder:</strong> ${esc(holder)} | <strong>Trail Events:</strong> ${(history.trail || []).length} | ` +
    `<strong>Handovers:</strong> ${esc(chainTxt)}`;
}

/* -------------------- Structured Query (GET /query) -------------------- */
async function runStructuredQuery(q) {
  const res = await apiJson(`/query?q=${encodeURIComponent(q)}`);
  const box = document.getElementById("query-result");
  box.classList.remove("hidden");
  const rows = (res.results || [])
    .map((r) => `<li><strong>${esc(r.asset_id || "")}</strong>: ${esc(JSON.stringify(r))}</li>`)
    .join("");
  box.innerHTML = `
    <div><strong>Intent:</strong> <span class="pill pill-info">${esc(res.intent || "query")}</span> — ${esc(res.answer || "")}</div>
    ${rows ? `<ul class="small mt-sm">${rows}</ul>` : ""}`;
}

/* -------------------- Incidents & Evidence Inspector -------------------- */
async function loadIncidents() {
  const sev = document.getElementById("filter-severity").value;
  const rev = document.getElementById("filter-review").value;
  const params = new URLSearchParams({ limit: "50" });
  if (sev) params.set("severity", sev);
  if (rev) params.set("review_status", rev);
  const data = await apiJson(`/incidents?${params.toString()}`);
  const box = document.getElementById("incidents-list");
  if (!data.items.length) {
    box.innerHTML = `<div class="empty-state">No incidents matching filter.</div>`;
    return;
  }
  box.innerHTML = data.items
    .map((inc) => {
      const sel = inc.id === state.selectedIncidentId ? "selected" : "";
      const pill = inc.severity === "CRITICAL" ? "pill-critical" : "pill-warning";
      return `
        <div class="incident-item ${esc(inc.severity)} ${sel}" onclick="inspectIncident('${esc(inc.id)}')">
          <div class="card-header" style="margin-bottom:4px;">
            <strong>${esc(inc.id)}</strong>
            <span class="pill ${pill}">${esc(inc.severity)} (${inc.threat_score})</span>
          </div>
          <div class="small">${esc(inc.asset_id)} &bull; ${esc(inc.primary_person_label || "Unknown")} &bull; ${esc(inc.review_status)}</div>
          <div class="small muted">${esc(inc.created_at)}</div>
        </div>`;
    })
    .join("");
}

window.openIncident = async function openIncident(incidentId) {
  document.querySelector('[data-tab="incidents"]').click();
  await inspectIncident(incidentId);
};

async function inspectIncident(incidentId) {
  state.selectedIncidentId = incidentId;
  await loadIncidents();
  const inc = await apiJson(`/incidents/${encodeURIComponent(incidentId)}`);
  const inspector = document.getElementById("incident-inspector");

  const card = inc.identity_card || {};
  const reasonsHtml = (inc.top_reasons || [])
    .map((r) => `<li><strong>+${r.points}</strong> [${esc(r.signal)}] — ${esc(r.label)}</li>`)
    .join("") || "<li>No reason factors</li>";
  const handoverHtml = (inc.handover_chain || []).length
    ? inc.handover_chain.map((h) => `${esc(h.from_label)} &rarr; ${esc(h.to_label)} (${esc(h.camera_id)})`).join(" | ")
    : "Single-actor episode (no handover)";

  const keyframes = (inc.artifacts || []).filter((a) => a.file_type.startsWith("keyframe_"));
  const crops = (inc.artifacts || []).filter((a) => a.file_type.startsWith("crop_"));

  const renderThumbs = (items) =>
    items.length
      ? `<div class="gallery-grid">${items
          .map(
            (a) => `
          <div class="thumb-card">
            <img src="${esc(a.url)}" alt="${esc(a.file_type)}" />
            <div class="small muted">${esc(a.file_type)}</div>
          </div>`
          )
          .join("")}</div>`
      : `<div class="small muted">None generated yet (awaiting post-event window or flush).</div>`;

  const clipBtn = inc.clip_url
    ? `<a class="btn btn-primary btn-small" href="${esc(inc.clip_url)}" download>Download clip.mp4 (mp4v)</a>`
    : `<span class="small muted">Clip pending...</span>`;

  inspector.innerHTML = `
    <div class="card-header">
      <div>
        <h2>${esc(inc.id)} &mdash; ${esc(inc.asset_id)}</h2>
        <div class="small muted">Camera: ${esc(inc.camera_id)} | Created: ${esc(inc.created_at)} | Review: <strong>${esc(inc.review_status)}</strong></div>
      </div>
      <div class="inline-controls">
        <button class="btn btn-success btn-small" onclick="reviewIncident('${esc(inc.id)}', 'TRUE_ALARM')">Mark TRUE_ALARM</button>
        <button class="btn btn-danger btn-small" onclick="reviewIncident('${esc(inc.id)}', 'FALSE_ALARM')">Mark FALSE_ALARM</button>
      </div>
    </div>

    <div class="row-2 mt-sm">
      <div class="stat-box">
        <h4>Threat Score: ${inc.threat_score}/100 (${esc(inc.severity)})</h4>
        <ul class="small">${reasonsHtml}</ul>
        <div class="small muted"><strong>Handover Chain:</strong> ${handoverHtml}</div>
      </div>
      <div class="stat-box">
        <h4>Identity Card (Organisation Registry Only)</h4>
        <div class="small">
          <div><strong>Identity:</strong> ${esc(card.display_name || "Unknown — Unregistered")}</div>
          <div><strong>Role / Dept:</strong> ${esc(card.role || "Unregistered")} / ${esc(card.department || "N/A")}</div>
          <div><strong>Authorised Assets:</strong> ${esc((card.authorized_assets || []).join(", ") || "None")}</div>
          <div><strong>Past Incidents:</strong> ${(card.past_incidents || []).length}</div>
        </div>
      </div>
    </div>

    <div class="inline-controls mt">
      ${clipBtn}
      <a class="btn btn-secondary btn-small" href="${esc(inc.report_html_url)}" target="_blank">Open HTML Report</a>
      <a class="btn btn-secondary btn-small" href="${esc(inc.report_pdf_url)}" download>Download 1-Page PDF</a>
      <button class="btn btn-warning btn-small" id="verify-sha-btn" onclick="verifyIncident('${esc(inc.id)}')">Verify SHA-256</button>
    </div>
    <p class="small muted">Note: Annotated clip uses <code>mp4v</code> encoding; use direct Download clip.mp4 if your browser omits MPEG-4 Part 2 playback.</p>

    <div id="verify-box" class="mt-sm"></div>

    <h4 class="mt">Person &amp; Enrolment Crops</h4>
    ${renderThumbs(crops)}

    <h4 class="mt">Chronological Keyframes</h4>
    ${renderThumbs(keyframes)}
  `;
  await verifyIncident(incidentId);
}
window.inspectIncident = inspectIncident;

async function verifyIncident(incidentId) {
  const box = document.getElementById("verify-box");
  if (!box) return;
  try {
    const res = await apiJson(`/incidents/${encodeURIComponent(incidentId)}/verify`);
    const badge = res.verified ? `<span class="pill pill-ok">VERIFIED (${res.valid_count}/${res.checked_count} artifacts + manifest OK)</span>` : `<span class="pill pill-critical">TAMPER / MISMATCH DETECTED</span>`;
    const rows = (res.details || [])
      .map(
        (d) => `<tr><td>${esc(d.file_type)}</td><td><span class="pill ${d.status === "VALID" ? "pill-ok" : "pill-critical"}">${esc(d.status)}</span></td><td><code>${esc((d.actual_sha256 || d.expected_sha256).slice(0, 16))}...</code></td></tr>`
      )
      .join("");
    box.innerHTML = `
      <div class="card-header" style="margin-bottom:6px;">
        <strong>Evidence Integrity Status:</strong> ${badge}
      </div>
      <div class="table-wrap"><table><thead><tr><th>Artifact</th><th>Status</th><th>SHA-256 Prefix</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  } catch (err) {
    box.innerHTML = `<div class="feedback err">Verification error: ${esc(err.message)}</div>`;
  }
}
window.verifyIncident = verifyIncident;

async function reviewIncident(incidentId, reviewStatus) {
  await apiJson(`/incidents/${encodeURIComponent(incidentId)}/review`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review_status: reviewStatus, reviewed_by: "dashboard-operator" }),
  });
  await inspectIncident(incidentId);
}
window.reviewIncident = reviewIncident;

/* -------------------- Registry & Check-Outs -------------------- */
async function loadPersons() {
  const persons = await apiJson("/persons");
  document.getElementById("persons-table-body").innerHTML = persons
    .map(
      (p) => `
      <tr>
        <td><strong>${esc(p.name)}</strong><div class="small muted">${esc(p.org_employee_id || p.id.slice(0, 8))}</div></td>
        <td>${esc(p.role)} / ${esc(p.department || "-")}</td>
        <td>${p.embedding_count}</td>
        <td>${p.has_vault_photo ? "AES-256-GCM" : "None"}</td>
        <td><button class="btn btn-small btn-danger" onclick="deletePerson('${esc(p.id)}')">Delete / Erase</button></td>
      </tr>`
    )
    .join("");

  const opts = persons.map((p) => `<option value="${esc(p.id)}">${esc(p.name)} (${esc(p.role)})</option>`).join("");
  document.getElementById("asset-owner-select").innerHTML = `<option value="">-- Unassigned --</option>${opts}`;
  document.getElementById("checkout-borrower-select").innerHTML = opts;
}

window.deletePerson = async function deletePerson(personId) {
  const res = await apiJson(`/persons/${encodeURIComponent(personId)}`, { method: "DELETE" });
  const fb = document.getElementById("enroll-feedback");
  fb.className = "feedback ok";
  fb.textContent = `Erased ${res.person_id} (vault shredded: ${res.vault_photo_shredded}, memory evicted: ${JSON.stringify(res.memory_evictions)})`;
  await loadPersons();
};

async function loadCheckouts() {
  const rows = await apiJson("/checkouts");
  document.getElementById("checkouts-table-body").innerHTML = rows
    .map((c) => {
      const action = c.returned_at
        ? `<span class="pill pill-ok">Returned</span>`
        : `<button class="btn btn-small btn-secondary" onclick="returnCheckout('${esc(c.id)}')">Mark Returned</button>`;
      return `
        <tr>
          <td>${esc(c.asset_id)}</td>
          <td>${esc(c.borrower_name || c.borrower_id)}</td>
          <td class="small">${esc(c.due_at)}</td>
          <td>${action}</td>
        </tr>`;
    })
    .join("");
}

window.returnCheckout = async function returnCheckout(checkoutId) {
  await apiJson(`/checkouts/${encodeURIComponent(checkoutId)}/return`, { method: "POST" });
  await loadCheckouts();
};

/* -------------------- Privacy & Audit Logs -------------------- */
async function loadPrivacyStatus() {
  const st = await apiJson("/privacy/status");
  const panel = document.getElementById("privacy-status-panel");
  const c = st.counts;
  const r = st.retention_policy;
  const w = st.retention_worker;
  panel.innerHTML = `
    <div class="stat-box"><div class="num">${c.active_persons}</div><div class="lbl">Enrolled Persons (Consent=${st.consent_required})</div></div>
    <div class="stat-box"><div class="num">${c.active_face_vectors}</div><div class="lbl">RAM Face Vectors</div></div>
    <div class="stat-box"><div class="num">${c.ephemeral_body_templates}</div><div class="lbl">Ephemeral Body Re-ID (${r.ephemeral_session_hours}h TTL)</div></div>
    <div class="stat-box"><div class="num">${c.active_unknown_tracks}</div><div class="lbl">Active Unknown #N Tracks</div></div>
    <div class="stat-box"><div class="num">${c.stored_events}</div><div class="lbl">Stored Events (${r.routine_events_days}d TTL)</div></div>
    <div class="stat-box"><div class="num">${c.stored_evidence_files}</div><div class="lbl">Evidence Files (${r.evidence_days}d TTL)</div></div>
    <div class="stat-box"><div class="num">${st.vault_encryption}</div><div class="lbl">Vault | Ext Lookup: ${st.external_lookup_enabled}</div></div>
    <div class="stat-box"><div class="num">${w.total_sweeps}</div><div class="lbl">Sweeps (Last: ${esc(w.last_sweep_at || "None yet")})</div></div>
  `;
}

async function loadAuditLogs() {
  const action = document.getElementById("audit-action-filter").value;
  const qs = action ? `?limit=100&action=${encodeURIComponent(action)}` : "?limit=100";
  const logs = await apiJson(`/audit-logs${qs}`);
  document.getElementById("audit-logs-body").innerHTML = logs
    .map(
      (l) => `
      <tr>
        <td class="small">${esc(l.created_at)}</td>
        <td><span class="pill">${esc(l.action)}</span></td>
        <td>${esc(l.actor)}</td>
        <td class="small">${esc(l.target_type)}:${esc(l.target_id)}</td>
        <td class="small muted"><code>${esc(JSON.stringify(l.metadata))}</code></td>
      </tr>`
    )
    .join("");
}

/* -------------------- Form Handlers & Init -------------------- */
function bindEvents() {
  document.getElementById("alarm-toggle-btn").addEventListener("click", toggleAlarmSound);
  document.getElementById("test-chime-btn").addEventListener("click", playCriticalAlarmChime);
  document.getElementById("refresh-all-btn").addEventListener("click", async () => {
    await loadHealthAndCameras();
    const activeTab = document.querySelector(".tab.active").dataset.tab;
    await refreshActiveTab(activeTab);
  });

  document.getElementById("camera-select").addEventListener("change", (e) => {
    state.selectedCameraId = e.target.value;
    attachStream(state.selectedCameraId);
  });
  document.getElementById("reconnect-stream-btn").addEventListener("click", () => {
    attachStream(state.selectedCameraId);
  });

  document.getElementById("query-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = document.getElementById("query-input").value.trim();
    if (q) await runStructuredQuery(q);
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const q = chip.dataset.query;
      document.getElementById("query-input").value = q;
      await runStructuredQuery(q);
    });
  });

  document.getElementById("filter-severity").addEventListener("change", loadIncidents);
  document.getElementById("filter-review").addEventListener("change", loadIncidents);
  document.getElementById("audit-action-filter").addEventListener("change", loadAuditLogs);

  document.getElementById("run-retention-btn").addEventListener("click", async () => {
    const fb = document.getElementById("retention-feedback");
    try {
      const res = await apiJson("/privacy/retention/run", { method: "POST" });
      fb.className = "feedback ok";
      fb.textContent = `Sweep complete: body=${res.ephemeral_body_purged}, unknown=${res.ephemeral_unknown_tracks_purged}, events=${res.routine_events_purged}, evidence_files=${res.evidence_files_purged}`;
      await Promise.all([loadPrivacyStatus(), loadAuditLogs()]);
    } catch (err) {
      fb.className = "feedback err";
      fb.textContent = err.message;
    }
  });

  document.getElementById("enroll-person-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("enroll-feedback");
    const fd = new FormData(e.target);
    fd.set("consent_given", e.target.consent_given.checked ? "true" : "false");
    try {
      const res = await apiJson("/persons/enroll", { method: "POST", body: fd });
      fb.className = "feedback ok";
      fb.textContent = `Enrolled ${res.name} (${res.person_id.slice(0, 8)}, embeddings=${res.embedding_count})`;
      e.target.reset();
      await loadPersons();
    } catch (err) {
      fb.className = "feedback err";
      fb.textContent = err.message;
    }
  });

  document.getElementById("register-asset-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("asset-feedback");
    const fd = new FormData(e.target);
    fd.set("high_value", e.target.high_value.checked ? "true" : "false");
    if (!fd.get("owner_id")) fd.delete("owner_id");
    const baseFile = e.target.baseline_frame.files[0];
    if (!baseFile) fd.delete("baseline_frame");
    try {
      const res = await apiJson("/assets", { method: "POST", body: fd });
      fb.className = "feedback ok";
      fb.textContent = `Registered asset ${res.id} (${res.name})`;
      e.target.reset();
      await loadAssets();
    } catch (err) {
      fb.className = "feedback err";
      fb.textContent = err.message;
    }
  });

  document.getElementById("checkout-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("checkout-feedback");
    const form = e.target;
    try {
      const res = await apiJson("/checkouts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          asset_id: form.asset_id.value,
          borrower_id: form.borrower_id.value,
          due_at: form.due_at.value,
          approved_by: form.approved_by.value,
        }),
      });
      fb.className = "feedback ok";
      fb.textContent = `Checkout created: ${res.id}`;
      await loadCheckouts();
    } catch (err) {
      fb.className = "feedback err";
      fb.textContent = err.message;
    }
  });
}

async function init() {
  initTabs();
  bindEvents();
  const tomorrow = new Date(Date.now() + 24 * 3600 * 1000).toISOString();
  document.getElementById("checkout-due-at").value = tomorrow;

  await loadHealthAndCameras();
  attachStream(state.selectedCameraId);
  await Promise.all([loadAlerts(), loadAssets()]);

  setInterval(() => {
    loadHealthAndCameras();
    const activeTab = document.querySelector(".tab.active").dataset.tab;
    if (activeTab === "monitor") {
      loadAlerts();
      loadAssets();
    }
  }, 2500);
}

window.addEventListener("DOMContentLoaded", init);
