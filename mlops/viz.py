"""Charts + HTML dashboard for the MLOps platform."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _fig_experiments(runs):
    names = [f"{r.params.get('model','?')}\n{r.run_id}" for r in runs]
    auc = [r.metrics.get("roc_auc", 0) for r in runs]
    f1 = [r.metrics.get("f1", 0) for r in runs]
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(x - 0.2, auc, 0.4, label="ROC-AUC", color="#4285F4")
    ax.bar(x + 0.2, f1, 0.4, label="F1", color="#34A853")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 1); ax.set_title("Experiment comparison"); ax.legend()
    return fig


def _fig_drift(report):
    feats = [f.feature for f in report.features]
    psis = [f.psi for f in report.features]
    colors = ["#EA4335" if f.drifted else "#8ab4f8" for f in report.features]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(feats, psis, color=colors)
    ax.axvline(report.psi_threshold, color="#FBBC04", ls="--",
               label=f"threshold {report.psi_threshold}")
    ax.set_title("Data drift — PSI per feature"); ax.legend(fontsize=8)
    return fig


def build_dashboard(runs, best_run, versions, drift_report, monitor_stats,
                    out_path: Path) -> Path:
    exp_img = _b64(_fig_experiments(runs))
    drift_img = _b64(_fig_drift(drift_report))
    ver_rows = "".join(
        f"<tr><td>v{v.version}</td><td>{v.run_id}</td>"
        f"<td><span class='stage {v.stage.lower()}'>{v.stage}</span></td>"
        f"<td>{v.metrics.get('roc_auc',0):.3f}</td></tr>" for v in versions)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>MLOps Platform — Dashboard</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0d1117;color:#e6edf3}}
 header{{padding:28px 32px;background:linear-gradient(90deg,#4285F4,#EA4335)}}
 header h1{{margin:0;font-size:22px}} header p{{margin:6px 0 0;opacity:.9}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px;padding:24px 32px}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:18px}}
 .card h2{{font-size:13px;margin:0 0 12px;color:#8b949e;text-transform:uppercase;letter-spacing:.5px}}
 img{{max-width:100%;border-radius:8px}} table{{width:100%;border-collapse:collapse;font-size:13px}}
 td,th{{padding:6px 10px;border-bottom:1px solid #21262d;text-align:left}} th{{color:#8b949e;font-size:11px;text-transform:uppercase}}
 .stage{{border-radius:6px;padding:2px 8px;font-size:11px}}
 .stage.production{{background:#34A85333;color:#7ee787}} .stage.staging{{background:#FBBC0433;color:#f5d76e}}
 .stage.archived{{background:#6e768133;color:#8b949e}} .stage.none{{background:#30363d;color:#8b949e}}
 .metric{{font-size:26px;font-weight:700}} .k{{color:#8b949e;font-size:12px}}
 .alert{{color:#f5a}} .ok{{color:#7ee787}}
</style></head><body>
<header><h1>MLOps Platform</h1>
<p>Experiment tracking · model registry · serving · drift monitoring</p></header>
<div class="grid">
 <div class="card"><h2>Experiments</h2><img src="data:image/png;base64,{exp_img}">
   <p class="k">Best: <b>{best_run.params.get('model')}</b> ({best_run.run_id}) ·
      ROC-AUC {best_run.metrics.get('roc_auc',0):.3f}</p></div>
 <div class="card"><h2>Data drift</h2><img src="data:image/png;base64,{drift_img}">
   <p class="{'alert' if drift_report.any_drift else 'ok'}">
      {drift_report.n_drifted} / {len(drift_report.features)} features drifted</p></div>
 <div class="card"><h2>Model registry — churn</h2>
   <table><tr><th>Version</th><th>Run</th><th>Stage</th><th>ROC-AUC</th></tr>{ver_rows}</table></div>
 <div class="card"><h2>Production monitor</h2>
   <div class="metric">{monitor_stats['positive_rate']*100:.1f}%</div>
   <p class="k">predicted churn rate over {monitor_stats['count']} scored rows</p>
   <p class="k">mean score {monitor_stats['mean']:.3f} · shift {monitor_stats.get('mean_shift',0):+.3f}</p></div>
</div></body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
