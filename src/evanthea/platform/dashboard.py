"""Phase 10: Interactive Scientific Platform & Research Dashboard Generator.

Generates a self-contained, interactive HTML5/JS + 3Dmol.js Scientific Research Platform
allowing researchers to:
  1. Explore 3D protein structures (experimental PDB templates 1BTL, 1EMA, 1PGA & evolved variants)
  2. Inspect sequence tracks, learned UCB mutational hotspots, and amino acid substitutions
  3. Visualize fitness landscapes, surrogate calibration, and epistemic uncertainty
  4. Compare Pareto fronts and generational convergence across Random, Greedy, GA, NSGA-II, PPO, and EVANTHEA Closed-Loop
  5. Trace evolutionary lineage trees and persistent evolutionary memory savings
  6. Audit hardened structural quality gates and epistemic evidence provenance tags
  7. Configure reproducible experiments and export JSON/CSV candidate archives
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union


def generate_research_platform_html(
    platform_payload: Dict[str, Any],
    output_path: Union[Path, str],
) -> Path:
    """Renders the self-contained interactive EVANTHEA Scientific Research Platform HTML application."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(platform_payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EVANTHEA — Computational Protein Evolution Research Platform</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    :root {{
      --bg: #0b0f19;
      --panel: #131a2a;
      --panel-alt: #1a2337;
      --border: #283552;
      --text: #e6edf7;
      --muted: #93a4c3;
      --accent: #38bdf8;
      --accent2: #818cf8;
      --success: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 20px 28px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
      margin-bottom: 20px;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .title-group h1 {{
      font-size: 1.55rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .title-group p {{ color: var(--muted); font-size: 0.88rem; }}
    .controls {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    select, button, input {{
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 8px 13px;
      border-radius: 6px;
      font-size: 0.86rem;
      cursor: pointer;
    }}
    button.primary {{
      background: linear-gradient(135deg, #0284c7, #4f46e5);
      border-color: #38bdf8;
      font-weight: 600;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-card .label {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-card .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
    .kpi-card .sub {{ font-size: 0.78rem; color: var(--success); margin-top: 2px; }}
    .main-grid {{
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 18px;
      margin-bottom: 20px;
    }}
    @media (max-width: 1100px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .panel h2 {{
      font-size: 1.02rem;
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    #mol-viewer {{
      width: 100%;
      height: 340px;
      position: relative;
      background: #070a12;
      border-radius: 8px;
      border: 1px solid var(--border);
      overflow: hidden;
    }}
    canvas.chart {{
      width: 100%;
      height: 270px;
      background: #090d16;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    .seq-track {{
      font-family: "JetBrains Mono", Consolas, monospace;
      font-size: 0.8rem;
      background: #080c14;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      word-break: break-all;
      line-height: 1.75;
      max-height: 150px;
      overflow-y: auto;
    }}
    .res-chip {{
      display: inline-block;
      padding: 0 2px;
      border-radius: 3px;
    }}
    .res-hotspot {{ background: rgba(56, 189, 248, 0.25); color: #38bdf8; font-weight: 700; }}
    .res-mut {{ background: rgba(52, 211, 153, 0.32); color: #34d399; font-weight: 700; border-bottom: 2px solid #34d399; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }}
    th, td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }}
    th {{ color: var(--muted); font-weight: 600; background: var(--panel-alt); }}
    tr:hover {{ background: rgba(56, 189, 248, 0.07); cursor: pointer; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
    }}
    .badge-pass {{ background: rgba(52, 211, 153, 0.18); color: #34d399; border: 1px solid #34d399; }}
    .badge-fail {{ background: rgba(248, 113, 113, 0.18); color: #f87171; border: 1px solid #f87171; }}
    .badge-unknown {{ background: rgba(251, 191, 36, 0.18); color: #fbbf24; border: 1px solid #fbbf24; }}
    .badge-ev {{ background: rgba(129, 140, 248, 0.18); color: #a5b4fc; margin-right: 4px; }}
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <h1>EVANTHEA · Closed-Loop Protein Evolution Research Platform</h1>
      <p>Phases 1–10 Integrated · Adaptive Memory-Informed Evolution · Hardened Structural & Statistical Verification</p>
    </div>
    <div class="controls">
      <label for="target-select" style="color:var(--muted);font-size:0.84rem;">Target Protein:</label>
      <select id="target-select" onchange="onTargetChange()"></select>
      <button class="primary" onclick="exportCurrentArchiveCSV()">Export Validated Archive (CSV)</button>
      <button onclick="exportCurrentReportJSON()">Export Full Provenance (JSON)</button>
    </div>
  </header>

  <div class="kpi-grid" id="kpi-container"></div>

  <div class="main-grid">
    <div class="panel">
      <h2>
        <span>3D Experimental Crystal Template Geometric Screen (INFERRED)</span>
        <span id="pdb-badge" class="badge badge-ev">PDB</span>
      </h2>
      <div id="mol-viewer">
        <canvas id="fallback-3d-canvas" style="width:100%;height:100%;display:none;"></canvas>
      </div>
      <div style="margin-top:12px;">
        <div style="font-size:0.82rem;color:var(--muted);margin-bottom:6px;">
          Sequence & Learned UCB Mutational Hotspot Explorer (<span class="res-hotspot">Blue = Learned Hotspot</span>, <span class="res-mut">Green = Active Candidate Mutation</span>):
        </div>
        <div class="seq-track" id="seq-explorer"></div>
      </div>
    </div>

    <div class="panel">
      <h2>
        <span>Phase 9.1 Blind Multi-Mutant Benchmark (Exact-Match Ground Truth)</span>
        <span class="badge badge-pass">5 Paired Seeds · Holm-Bonferroni · Budget=180</span>
      </h2>
      <canvas id="traj-canvas" class="chart"></canvas>
      <div style="margin-top:14px;overflow-x:auto;">
        <table id="algo-comparison-table">
          <thead>
            <tr>
              <th>Algorithm</th>
              <th>Measured Coverage</th>
              <th>Exact Measured Top-1</th>
              <th>Exact Archive Mean</th>
              <th>Top-5% Hit Rate (q95)</th>
              <th>Beat Best Single</th>
              <th>Holm p-value</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="main-grid">
    <div class="panel">
      <h2>
        <span>Blind Multi-Mutant Naturalness vs. Exact Experimental Fitness</span>
        <span id="calib-badge" class="badge badge-ev">ECE</span>
      </h2>
      <canvas id="pareto-canvas" class="chart"></canvas>
    </div>

    <div class="panel">
      <h2>
        <span>Evolutionary Lineage Tree & Reproducible Replay / Checkpoint Recovery</span>
        <span class="badge badge-ev">Deterministic & Interrupt-Resumable</span>
      </h2>
      <div id="lineage-view" class="seq-track" style="max-height:145px;margin-bottom:12px;"></div>
      <div style="font-size:0.82rem;color:var(--muted);margin-bottom:6px;">Reproducible CLI Experiment Command:</div>
      <div id="cli-command" class="seq-track" style="max-height:80px;color:#38bdf8;"></div>
    </div>
  </div>

  <div class="panel">
    <h2>
      <span>Frozen Candidate Archive & Independent Exact-Match Experimental Audit</span>
      <span class="badge badge-pass">Hardened Template Screen (Mock Rejected · Unmeasured Preserved)</span>
    </h2>
    <div style="overflow-x:auto;">
      <table id="archive-table">
        <thead>
          <tr>
            <th>Rank</th>
            <th>Variant ID</th>
            <th>Mutations</th>
            <th>Gen</th>
            <th>Parents</th>
            <th>Adj Pred (±σ)</th>
            <th>ESM-2 LLR</th>
            <th>Exp Status</th>
            <th>Exact Measured Fitness</th>
            <th>Screen Verdict (Scope)</th>
            <th>Evidence Provenance</th>
            <th>pLDDT</th>
            <th>Template RMSD (Å)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    const PLATFORM_DATA = {data_json};
    let currentTargetKey = Object.keys(PLATFORM_DATA.targets)[0];
    let selectedCandidateIdx = 0;
    let viewer3D = null;

    function initPlatform() {{
      const sel = document.getElementById('target-select');
      sel.innerHTML = '';
      for (const [k, v] of Object.entries(PLATFORM_DATA.targets)) {{
        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = `${{k}} — ${{v.name}} (PDB: ${{v.pdb_id}})`;
        sel.appendChild(opt);
      }}
      renderTarget(currentTargetKey);
    }}

    function onTargetChange() {{
      currentTargetKey = document.getElementById('target-select').value;
      selectedCandidateIdx = 0;
      renderTarget(currentTargetKey);
    }}

    function selectCandidate(idx) {{
      selectedCandidateIdx = idx;
      renderSequenceTrack(PLATFORM_DATA.targets[currentTargetKey]);
      render3DStructure(PLATFORM_DATA.targets[currentTargetKey]);
    }}

    function fmtOpt(val, digits = 4) {{
      return (val === null || val === undefined) ? 'UNMEASURED' : Number(val).toFixed(digits);
    }}

    function renderTarget(tKey) {{
      const t = PLATFORM_DATA.targets[tKey];
      const rep = t.adaptive_report;
      const audit = t.calibration_audit;
      document.getElementById('pdb-badge').textContent = `Template Geometric Screen: ${{t.pdb_id}} (INFERRED, non-fold)`;
      document.getElementById('calib-badge').textContent =
        `Blind Multi ρ = ${{audit.blind_multi_spearman.toFixed(3)}} · Val Single ρ = ${{audit.val_single_spearman.toFixed(3)}} · ECE = ${{audit.expected_calibration_error.toFixed(3)}}`;

      const bestMeasStr = rep.best_measured_experimental_fitness !== null && rep.best_measured_experimental_fitness !== undefined
        ? rep.best_measured_experimental_fitness.toFixed(4) : 'UNMEASURED';
      const meanMeasStr = rep.mean_measured_archive_experimental_fitness !== null && rep.mean_measured_archive_experimental_fitness !== undefined
        ? rep.mean_measured_archive_experimental_fitness.toFixed(4) : 'N/A';

      const kpis = [
        {{ label: 'Best Exact Measured (Blind Multi)', val: bestMeasStr, sub: `Archive Measured Mean: ${{meanMeasStr}} (${{rep.measured_candidates_count}}/${{rep.validated_candidate_archive.length}})` }},
        {{ label: 'Pareto Hypervolume (Pred)', val: rep.final_hypervolume.toFixed(3), sub: `Generations: ${{rep.total_generations_executed}} (${{rep.stopping_reason}})` }},
        {{ label: 'Template Screen Pass Rate', val: `${{(rep.structural_pass_rate * 100).toFixed(1)}}%`, sub: `PDB ${{t.pdb_id}} INFERRED Steric Screen` }},
        {{ label: 'Memory Redundancy Saved', val: `${{rep.memory_evaluations_saved}} evals`, sub: `Unique Budget: ${{rep.total_unique_evaluations}}` }},
        {{ label: 'Blind Multi-Mutant Surrogate ρ', val: audit.blind_multi_spearman.toFixed(3), sub: `r = ${{audit.blind_multi_pearson.toFixed(3)}} · Unc-Err ρ = ${{audit.uncertainty_error_spearman.toFixed(3)}}` }},
      ];
      document.getElementById('kpi-container').innerHTML = kpis.map(k => `
        <div class="kpi-card">
          <div class="label">${{k.label}}</div>
          <div class="val">${{k.val}}</div>
          <div class="sub">${{k.sub}}</div>
        </div>
      `).join('');

      // Algorithm Benchmark Table
      const algoTbody = document.querySelector('#algo-comparison-table tbody');
      algoTbody.innerHTML = t.benchmark_stats.map(s => `
        <tr style="${{s.algorithm === 'adaptive_closed_loop' ? 'background:rgba(52,211,153,0.12);font-weight:600;' : ''}}">
          <td><code>${{s.algorithm}}</code></td>
          <td>${{(s.exact_measured_archive_fraction * 100).toFixed(1)}}%</td>
          <td>${{s.measured_top1_mean !== null ? `${{s.measured_top1_mean.toFixed(4)}} ± ${{s.measured_top1_ci95.toFixed(4)}}` : 'UNMEASURED'}}</td>
          <td>${{s.measured_archive_mean !== null ? `${{s.measured_archive_mean.toFixed(4)}} ± ${{s.measured_archive_ci95.toFixed(4)}}` : 'UNMEASURED'}}</td>
          <td>${{(s.top5pct_measured_hit_rate * 100).toFixed(1)}}%</td>
          <td>${{(s.beats_best_single_rate * 100).toFixed(1)}}%</td>
          <td>${{s.algorithm === 'adaptive_closed_loop' ? 'Ref (dz=0.0)' : (s.p_value_holm_corrected === null || s.p_value_holm_corrected === undefined ? 'N/A (Unmeasured)' : `p_holm=${{s.p_value_holm_corrected.toExponential(2)}} (dz=${{s.paired_cohens_dz.toFixed(2)}})`)}}</td>
        </tr>
      `).join('');

      // Candidate Archive Table
      const archTbody = document.querySelector('#archive-table tbody');
      archTbody.innerHTML = rep.validated_candidate_archive.map((c, idx) => `
        <tr onclick="selectCandidate(${{idx}})" style="${{idx === selectedCandidateIdx ? 'background:rgba(56,189,248,0.15);' : ''}}">
          <td><strong>#${{c.rank}}</strong></td>
          <td><code>${{c.variant_id}}</code></td>
          <td><code>${{c.mutation_string}}</code></td>
          <td>Gen ${{c.generation_discovered}}</td>
          <td><code>${{c.parent_ids.join(', ') || 'WT'}}</code></td>
          <td><strong>${{c.uncertainty_adjusted_fitness.toFixed(4)}}</strong> (±${{c.epistemic_uncertainty.toFixed(3)}})</td>
          <td>${{c.plm_naturalness_score.toFixed(3)}}</td>
          <td><span class="badge ${{c.experimental_measurement_status === 'MEASURED' ? 'badge-pass' : 'badge-unknown'}}">${{c.experimental_measurement_status}}</span></td>
          <td><strong>${{fmtOpt(c.experimental_measured_fitness, 4)}}</strong></td>
          <td><span class="badge badge-${{c.structural_verdict}}">${{c.structural_verdict}}</span> <span style="color:var(--muted);font-size:0.72rem;">(${{c.coordinate_atom_scope === 'backbone_N_CA_C_O_plus_CB_only' ? 'BB+CB' : (c.coordinate_atom_scope || 'screen')}})</span></td>
          <td>
            <span class="badge badge-ev">Fit:${{c.evidence_tags.fitness_prediction || 'predicted'}}</span>
            <span class="badge badge-ev">PLM:${{c.evidence_tags.naturalness_score || 'plm_derived'}}</span>
            <span class="badge badge-ev">Exp:${{c.evidence_tags.experimental_ground_truth || 'unknown'}}</span>
          </td>
          <td>${{c.mean_plddt !== null && c.mean_plddt !== undefined ? c.mean_plddt.toFixed(1) : 'N/A (Template)'}}</td>
          <td>${{c.rmsd_to_reference !== null ? c.rmsd_to_reference.toFixed(2) : 'N/A'}}</td>
        </tr>
      `).join('');

      // Lineage & CLI
      document.getElementById('lineage-view').innerHTML = rep.validated_candidate_archive.slice(0, 8).map(c =>
        `<div>Gen ${{c.generation_discovered}} · <strong>${{c.mutation_string}}</strong> ← Parents: [${{c.parent_ids.join(', ') || 'WT'}}] · AdjPred=${{c.uncertainty_adjusted_fitness.toFixed(4)}} · Measured=${{fmtOpt(c.experimental_measured_fitness, 4)}}</div>`
      ).join('');
      document.getElementById('cli-command').textContent =
        `.\\\\.venv\\\\Scripts\\\\python.exe scripts/run_phase8_9_10_complete.py`;

      renderSequenceTrack(t);
      render3DStructure(t);
      renderTrajectoryCanvas(t);
      renderParetoCanvas(t);
    }}

    function renderSequenceTrack(t) {{
      const rep = t.adaptive_report;
      const wt = t.wildtype_sequence;
      const hotspots = new Set(rep.learned_hotspot_positions || []);
      const cand = rep.validated_candidate_archive[selectedCandidateIdx] || rep.validated_candidate_archive[0];
      const mutPosMap = {{}};
      if (cand && cand.mutation_string && cand.mutation_string !== 'WT') {{
        cand.mutation_string.split(':').forEach(m => {{
          const pos = parseInt(m.slice(1, -1), 10);
          mutPosMap[pos] = m;
        }});
      }}
      let html = '';
      for (let i = 0; i < wt.length; i++) {{
        const p1 = i + 1;
        if (mutPosMap[p1]) {{
          html += `<span class="res-chip res-mut" title="Pos ${{p1}}: Active Mutation ${{mutPosMap[p1]}}">${{cand.sequence[i]}}</span>`;
        }} else if (hotspots.has(p1)) {{
          html += `<span class="res-chip res-hotspot" title="Pos ${{p1}}: Learned UCB Hotspot (${{wt[i]}}${{p1}})">${{wt[i]}}</span>`;
        }} else {{
          html += `<span class="res-chip" title="Pos ${{p1}}: ${{wt[i]}}">${{wt[i]}}</span>`;
        }}
      }}
      document.getElementById('seq-explorer').innerHTML = html;
    }}

    function render3DStructure(t) {{
      const container = document.getElementById('mol-viewer');
      const cand = t.adaptive_report.validated_candidate_archive[selectedCandidateIdx] || t.adaptive_report.validated_candidate_archive[0];
      const mutPositions = [];
      if (cand && cand.mutation_string && cand.mutation_string !== 'WT') {{
        cand.mutation_string.split(':').forEach(m => mutPositions.push(parseInt(m.slice(1, -1), 10)));
      }}
      if (typeof $3Dmol !== 'undefined' && t.pdb_snippet) {{
        container.innerHTML = '';
        viewer3D = $3Dmol.createViewer(container, {{ backgroundColor: '#070a12' }});
        viewer3D.addModel(t.pdb_snippet, 'pdb');
        viewer3D.setStyle({{}}, {{ cartoon: {{ color: 'spectrum' }} }});
        if (mutPositions.length > 0) {{
          viewer3D.setStyle({{ resi: mutPositions }}, {{ cartoon: {{ color: '#34d399' }}, stick: {{ radius: 0.25, colorscheme: 'greenCarbon' }} }});
        }}
        viewer3D.zoomTo();
        viewer3D.render();
      }} else {{
        const cvs = document.getElementById('fallback-3d-canvas');
        if (cvs) {{
          cvs.style.display = 'block';
          const ctx = cvs.getContext('2d');
          cvs.width = container.clientWidth || 500;
          cvs.height = container.clientHeight || 340;
          ctx.fillStyle = '#070a12';
          ctx.fillRect(0, 0, cvs.width, cvs.height);
          const coords = t.ca_preview || [];
          if (coords.length > 1) {{
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 2;
            ctx.beginPath();
            coords.forEach((pt, i) => {{
              const x = cvs.width * 0.5 + pt[0] * 7;
              const y = cvs.height * 0.5 + pt[1] * 7;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }});
            ctx.stroke();
          }}
        }}
      }}
    }}

    function renderTrajectoryCanvas(t) {{
      const cvs = document.getElementById('traj-canvas');
      const ctx = cvs.getContext('2d');
      cvs.width = cvs.clientWidth || 540;
      cvs.height = cvs.clientHeight || 270;
      ctx.fillStyle = '#090d16';
      ctx.fillRect(0, 0, cvs.width, cvs.height);

      const curves = t.algorithm_trajectories || {{}};
      const colors = {{
        adaptive_closed_loop: '#34d399',
        nsga2: '#38bdf8',
        ga: '#818cf8',
        ppo: '#f472b6',
        greedy: '#fbbf24',
        random: '#94a3b8'
      }};

      let allVals = [];
      Object.values(curves).forEach(arr => arr.forEach(v => allVals.push(v)));
      const minY = Math.min(...allVals, 0);
      const maxY = Math.max(...allVals, 1);
      const padL = 48, padR = 20, padT = 24, padB = 32;
      const w = cvs.width - padL - padR;
      const h = cvs.height - padT - padB;

      ctx.strokeStyle = '#1e293b';
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + h);
      ctx.lineTo(padL + w, padT + h);
      ctx.stroke();

      let legX = padL;
      for (const [algo, pts] of Object.entries(curves)) {{
        if (!pts || pts.length === 0) continue;
        ctx.strokeStyle = colors[algo] || '#ffffff';
        ctx.lineWidth = algo === 'adaptive_closed_loop' ? 3 : 1.7;
        ctx.beginPath();
        pts.forEach((val, idx) => {{
          const x = padL + (idx / Math.max(pts.length - 1, 1)) * w;
          const y = padT + h - ((val - minY) / Math.max(maxY - minY, 1e-5)) * h;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }});
        ctx.stroke();

        ctx.fillStyle = colors[algo] || '#fff';
        ctx.font = '11px sans-serif';
        ctx.fillText(algo, legX, 15);
        legX += ctx.measureText(algo).width + 14;
      }}
    }}

    function renderParetoCanvas(t) {{
      const cvs = document.getElementById('pareto-canvas');
      const ctx = cvs.getContext('2d');
      cvs.width = cvs.clientWidth || 540;
      cvs.height = cvs.clientHeight || 270;
      ctx.fillStyle = '#090d16';
      ctx.fillRect(0, 0, cvs.width, cvs.height);

      const arch = t.adaptive_report.validated_candidate_archive || [];
      if (arch.length === 0) return;

      const xs = arch.map(c => c.plm_naturalness_score);
      const ys = arch.map(c => (c.experimental_measured_fitness !== null && c.experimental_measured_fitness !== undefined) ? c.experimental_measured_fitness : c.predicted_fitness);
      const minX = Math.min(...xs) - 0.2, maxX = Math.max(...xs) + 0.2;
      const minY = Math.min(...ys) - 0.1, maxY = Math.max(...ys) + 0.1;
      const padL = 48, padR = 20, padT = 24, padB = 32;
      const w = cvs.width - padL - padR;
      const h = cvs.height - padT - padB;

      ctx.strokeStyle = '#1e293b';
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + h);
      ctx.lineTo(padL + w, padT + h);
      ctx.stroke();

      arch.forEach((c, idx) => {{
        const yVal = (c.experimental_measured_fitness !== null && c.experimental_measured_fitness !== undefined) ? c.experimental_measured_fitness : c.predicted_fitness;
        const isMeas = c.experimental_measurement_status === 'MEASURED';
        const x = padL + ((c.plm_naturalness_score - minX) / Math.max(maxX - minX, 1e-5)) * w;
        const y = padT + h - ((yVal - minY) / Math.max(maxY - minY, 1e-5)) * h;
        ctx.beginPath();
        ctx.arc(x, y, idx === selectedCandidateIdx ? 7 : 5, 0, Math.PI * 2);
        ctx.fillStyle = isMeas ? '#34d399' : '#fbbf24';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = idx === selectedCandidateIdx ? 2 : 0.8;
        ctx.stroke();
      }});

      ctx.fillStyle = '#93a4c3';
      ctx.font = '11px sans-serif';
      ctx.fillText('X: ESM-2 Naturalness (ΔLLR) | Y: Exact Measured Fitness (Green) / Pred if Unmeasured (Amber)', padL, cvs.height - 10);
    }}

    function exportCurrentArchiveCSV() {{
      const arch = PLATFORM_DATA.targets[currentTargetKey].adaptive_report.validated_candidate_archive;
      const headers = ['rank','variant_id','mutation_string','generation_discovered','uncertainty_adjusted_fitness','epistemic_uncertainty','plm_naturalness_score','experimental_measurement_status','experimental_measured_fitness','structural_verdict','structural_evidence_type','mean_plddt','rmsd_to_reference','contact_preservation'];
      const rows = arch.map(c => headers.map(h => JSON.stringify(c[h] ?? '')).join(','));
      const blob = new Blob([[headers.join(',')].concat(rows).join('\\n')], {{ type: 'text/csv' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `evanthea_${{currentTargetKey}}_validated_archive.csv`;
      a.click();
    }}

    function exportCurrentReportJSON() {{
      const data = PLATFORM_DATA.targets[currentTargetKey];
      const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `evanthea_${{currentTargetKey}}_provenance_report.json`;
      a.click();
    }}

    window.addEventListener('DOMContentLoaded', initPlatform);
  </script>
</body>
</html>
"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out
