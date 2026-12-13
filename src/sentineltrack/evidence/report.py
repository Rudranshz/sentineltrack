"""HTML and 1-page pure-Python fpdf2 PDF incident report renderer."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _ascii_safe(text: str) -> str:
    """Normalize text for built-in PDF core fonts (Helvetica/Courier)."""
    return (
        text.replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def render_incident_html(
    *,
    incident: dict[str, Any],
    identity_card: dict[str, Any],
    keyframe_rel_paths: list[tuple[str, str]],
    crop_rel_paths: dict[str, str],
    clip_rel_path: str,
    hashes: dict[str, str],
) -> str:
    """Render a self-contained single-page HTML incident report."""
    sev = html.escape(str(incident["severity"]))
    sev_bg = "#b91c1c" if sev == "CRITICAL" else "#d97706"
    reasons_html = "".join(
        f"<li><strong>{html.escape(str(r.get('label', r.get('signal', ''))))}</strong></li>"
        for r in incident.get("top_reasons", [])
    )
    chain = incident.get("handover_chain", [])
    chain_html = (
        " &rarr; ".join(
            f"{html.escape(str(c.get('from_label', '?')))} &rarr; {html.escape(str(c.get('to_label', '?')))}"
            for c in chain
        )
        if chain
        else "Direct single-actor episode (no handover)"
    )

    auth_assets = ", ".join(identity_card.get("authorized_assets", [])) or "None"
    past_inc = identity_card.get("past_incidents", [])
    past_str = f"{len(past_inc)} prior incident(s)" if past_inc else "None"

    crop_imgs = "".join(
        f'<div class="thumb"><img src="{html.escape(rel)}" alt="{html.escape(lbl)}"/>'
        f"<span>{html.escape(lbl)}</span></div>"
        for lbl, rel in crop_rel_paths.items()
    )
    frame_imgs = "".join(
        f'<div class="thumb"><img src="{html.escape(rel)}" alt="{html.escape(lbl)}"/>'
        f"<span>{html.escape(lbl)}</span></div>"
        for lbl, rel in keyframe_rel_paths
    )
    hash_rows = "".join(
        f"<tr><td>{html.escape(fname)}</td><td><code>{html.escape(digest[:24])}...</code></td></tr>"
        for fname, digest in sorted(hashes.items())
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SentinelTrack Incident {html.escape(incident['id'])}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; color: #1f2937; font-size: 13px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }}
  .badge {{ background: {sev_bg}; color: #fff; padding: 4px 10px; border-radius: 4px; font-weight: bold; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }}
  .card {{ border: 1px solid #d1d5db; border-radius: 6px; padding: 10px; background: #f9fafb; }}
  .thumbs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }}
  .thumb {{ text-align: center; font-size: 11px; }}
  .thumb img {{ max-height: 95px; border: 1px solid #9ca3af; display: block; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 11px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 4px 6px; text-align: left; }}
</style>
</head>
<body>
  <div class="hdr">
    <div>
      <h2 style="margin:0;">SentinelTrack Incident Report &mdash; {html.escape(incident['id'])}</h2>
      <div>Asset: <strong>{html.escape(incident['asset_id'])}</strong> | Camera: {html.escape(str(incident.get('camera_id', '')))} | Created: {html.escape(str(incident['created_at']))}</div>
    </div>
    <div class="badge">{sev} ({int(incident['threat_score'])}/100)</div>
  </div>
  <div class="grid">
    <div class="card">
      <h3 style="margin:0 0 6px 0;">Threat Breakdown</h3>
      <ul style="margin:0; padding-left:18px;">{reasons_html}</ul>
      <p style="margin:6px 0 0 0;"><strong>Handover Chain:</strong> {chain_html}</p>
      <p style="margin:4px 0 0 0;"><strong>Video Clip:</strong> <a href="{html.escape(clip_rel_path)}">{html.escape(clip_rel_path)}</a></p>
    </div>
    <div class="card">
      <h3 style="margin:0 0 6px 0;">Organisation Identity Card</h3>
      <div><strong>Identity:</strong> {html.escape(str(identity_card.get('display_name', 'Unknown')))}</div>
      <div><strong>Role / Dept:</strong> {html.escape(str(identity_card.get('role', 'N/A')))} / {html.escape(str(identity_card.get('department', 'N/A')))}</div>
      <div><strong>Authorised Assets:</strong> {html.escape(auth_assets)}</div>
      <div><strong>Past Incidents:</strong> {html.escape(past_str)}</div>
      <div style="font-size:11px; color:#6b7280; margin-top:4px;">Source: {html.escape(str(identity_card.get('source', 'internal_registry_only')))}</div>
      <div class="thumbs">{crop_imgs}</div>
    </div>
  </div>
  <div class="card" style="margin-top:12px;">
    <h3 style="margin:0 0 6px 0;">Chronological Keyframes</h3>
    <div class="thumbs">{frame_imgs}</div>
  </div>
  <div class="card" style="margin-top:12px;">
    <h3 style="margin:0 0 6px 0;">SHA-256 Integrity Manifest</h3>
    <table><tr><th>File</th><th>SHA-256 Prefix</th></tr>{hash_rows}</table>
  </div>
</body>
</html>
"""


def render_incident_pdf(
    *,
    out_path: Path,
    incident: dict[str, Any],
    identity_card: dict[str, Any],
    keyframe_paths: list[tuple[str, Path]],
    crop_paths: dict[str, Path],
    hashes: dict[str, str],
) -> None:
    """Render a compact 1-page A4 PDF incident report using pure-Python fpdf2."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(10, 10, 10)
    pdf.add_page()

    sev = str(incident["severity"])
    score = int(incident["threat_score"])
    is_crit = sev == "CRITICAL"

    # Header bar
    pdf.set_fill_color(185, 28, 28) if is_crit else pdf.set_fill_color(217, 119, 6)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(
        190,
        10,
        _ascii_safe(
            f"SentinelTrack Incident Report | {incident['id']} | {sev} ({score}/100)"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )

    pdf.set_text_color(31, 41, 55)
    pdf.set_font("Helvetica", "", 9)
    pdf.ln(2)
    pdf.cell(
        190,
        5,
        _ascii_safe(
            f"Asset: {incident['asset_id']}  |  Camera: {incident.get('camera_id', '')}  |  "
            f"Time: {incident['created_at']}  |  Review: {incident.get('review_status', 'PENDING')}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Threat reasons section
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(190, 6, "Threat Score Attribution", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for reason in incident.get("top_reasons", [])[:5]:
        pdf.cell(
            190,
            4.5,
            _ascii_safe(f"  - {reason.get('label', reason.get('signal', ''))}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    chain = incident.get("handover_chain", [])
    chain_txt = (
        " -> ".join(f"{c.get('from_label', '?')} -> {c.get('to_label', '?')}" for c in chain)
        if chain
        else "None (single-actor)"
    )
    pdf.cell(
        190,
        5,
        _ascii_safe(f"Handover Chain: {chain_txt}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Identity card section (strictly internal registry)
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(
        190,
        6,
        "Identity Card (Organisation Registry Only)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        190,
        4.5,
        _ascii_safe(f"Identity: {identity_card.get('display_name', 'Unknown')}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.cell(
        190,
        4.5,
        _ascii_safe(
            f"Role: {identity_card.get('role', 'N/A')}  |  "
            f"Department: {identity_card.get('department', 'N/A')}  |  "
            f"Past Incidents: {len(identity_card.get('past_incidents', []))}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    auth_list = ", ".join(identity_card.get("authorized_assets", [])) or "None"
    pdf.cell(
        190,
        4.5,
        _ascii_safe(f"Authorised Assets: {auth_list[:95]}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Person crops row (up to 3 thumbnails: enrolment, best_face, full_body)
    y_crops = pdf.get_y() + 2
    x_pos = 10.0
    any_crop = False
    for label, path in list(crop_paths.items())[:3]:
        if path.exists():
            any_crop = True
            pdf.image(str(path), x=x_pos, y=y_crops, h=28)
            pdf.set_xy(x_pos, y_crops + 28.5)
            pdf.set_font("Helvetica", "", 7)
            pdf.cell(35, 4, _ascii_safe(label))
            x_pos += 40.0
    if any_crop:
        pdf.set_y(y_crops + 34.0)

    # Chronological keyframes row (up to 4 images across page width)
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(190, 6, "Chronological Key Moments", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    y_kf = pdf.get_y() + 1
    x_kf = 10.0
    any_kf = False
    for label, path in keyframe_paths[:4]:
        if path.exists():
            any_kf = True
            pdf.image(str(path), x=x_kf, y=y_kf, w=44, h=30)
            pdf.set_xy(x_kf, y_kf + 30.5)
            pdf.set_font("Helvetica", "", 7)
            pdf.cell(44, 4, _ascii_safe(label[:28]))
            x_kf += 47.0
    if any_kf:
        pdf.set_y(y_kf + 36.0)

    # Footer SHA-256 summary (kept cleanly within single page)
    pdf.set_y(min(265.0, max(pdf.get_y() + 2.0, 240.0)))
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(
        190,
        4.5,
        f"Evidence Integrity Manifest ({len(hashes)} hashed artifacts):",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Courier", "", 6.5)
    for fname, digest in sorted(hashes.items())[:6]:
        pdf.cell(
            190,
            3.5,
            _ascii_safe(f"{fname}: {digest}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
