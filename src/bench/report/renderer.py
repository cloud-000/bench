"""HTML renderer for benchmark evaluation reports.

Produces an interactive, standalone HTML dashboard with Tailwind CSS, Chart.js,
and KaTeX for math rendering. Completely decoupled from evaluation logic.
"""

from __future__ import annotations

import json
from typing import Any

from bench.report.collector import RunData, serialize_run_data


def render_html_report(run_data: RunData) -> str:
    """Render a standalone interactive HTML dashboard from RunData."""
    data_dict = serialize_run_data(run_data)
    json_payload = json.dumps(data_dict, ensure_ascii=False).replace("<", "\\u003c")

    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Benchmark Report: {run_data.model}</title>
  <!-- Tailwind CSS -->
  <script src="https://cdn.tailwindcss.com"></script>
  <!-- Chart.js -->
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <!-- KaTeX for Math formatting -->
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>

  <script>
    tailwind.config = {{
      darkMode: 'class',
      theme: {{
        extend: {{
          colors: {{
            brand: {{
              50: '#f0fdf4',
              500: '#22c55e',
              600: '#16a34a',
            }},
            dark: {{
              bg: '#090d16',
              card: '#111827',
              border: '#1f2937',
              hover: '#1e293b',
            }}
          }}
        }}
      }}
    }}
  </script>
  <style>
    body {{
      background-color: #0b0f19;
      color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    pre, code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }}
    .custom-scrollbar::-webkit-scrollbar {{
      width: 8px;
      height: 8px;
    }}
    .custom-scrollbar::-webkit-scrollbar-track {{
      background: #111827;
    }}
    .custom-scrollbar::-webkit-scrollbar-thumb {{
      background: #374151;
      border-radius: 4px;
    }}
    .custom-scrollbar::-webkit-scrollbar-thumb:hover {{
      background: #4b5563;
    }}
  </style>
</head>
<body class="min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">

  <!-- Application Payload -->
  <script id="eval-data" type="application/json">
{json_payload}
  </script>

  <!-- Top Header Navigation -->
  <header class="border-b border-gray-800 bg-[#0d121f]/90 sticky top-0 z-40 backdrop-blur">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-4">
      <div class="flex items-center space-x-3">
        <div class="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400 font-bold text-base">
          ⚡
        </div>
        <div>
          <div class="flex items-center space-x-2">
            <h1 class="text-lg font-bold text-white tracking-tight" id="header-model-name">{run_data.model}</h1>
            <span class="text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-medium">Evaluation Run</span>
            <span id="header-baseline-tag" class="hidden text-xs px-2 py-0.5 rounded-full bg-sky-500/10 text-sky-400 border border-sky-500/20 font-medium"></span>
          </div>
          <p class="text-xs text-gray-400 truncate max-w-md font-mono" id="header-run-dir">{run_data.run_dir}</p>
        </div>
      </div>

      <!-- Protocol badges -->
      <div class="flex flex-wrap items-center gap-1.5 text-xs" id="header-protocol-tags">
        <!-- Injected via JS -->
      </div>
    </div>

    <!-- Navigation Tabs Bar -->
    <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex space-x-2 overflow-x-auto border-t border-gray-800/60 pt-1" id="tab-nav">
      <!-- Tabs injected via JS -->
    </div>
  </header>

  <!-- Main Content Container -->
  <main class="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
    <div id="view-container">
      <!-- Active view will be rendered here -->
    </div>
  </main>

  <!-- Problem Detail Modal / Drawer -->
  <div id="problem-modal" class="fixed inset-0 z-50 hidden flex items-center justify-center p-4 sm:p-6 overflow-hidden">
    <!-- Backdrop -->
    <div class="fixed inset-0 bg-black/80 backdrop-blur-sm transition-opacity" onclick="closeModal()"></div>

    <!-- Modal Content -->
    <div class="relative bg-[#111827] border border-gray-700 rounded-xl shadow-2xl max-w-5xl w-full max-h-[90vh] flex flex-col z-10 overflow-hidden">
      <!-- Modal Header -->
      <div class="px-6 py-4 border-b border-gray-800 flex items-center justify-between bg-gray-900/60">
        <div class="flex items-center space-x-3">
          <span id="modal-bench-tag" class="text-xs font-semibold px-2 py-0.5 rounded bg-gray-800 text-gray-300 border border-gray-700"></span>
          <h2 id="modal-title" class="text-lg font-bold text-white"></h2>
          <span id="modal-gold-tag" class="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 font-mono"></span>
        </div>
        <button onclick="closeModal()" class="text-gray-400 hover:text-white p-1 rounded-lg hover:bg-gray-800 transition">
          ✕
        </button>
      </div>

      <!-- Sample Selector Tabs -->
      <div class="px-6 py-2 border-b border-gray-800 flex items-center space-x-2 bg-gray-900/30 overflow-x-auto" id="modal-sample-tabs">
        <!-- Injected via JS -->
      </div>

      <!-- Modal Body (Scrollable) -->
      <div class="p-6 overflow-y-auto space-y-5 custom-scrollbar flex-1" id="modal-body">
        <!-- Injected via JS -->
      </div>
    </div>
  </div>

  <!-- Client-side Application Logic -->
  <script>
    const data = JSON.parse(document.getElementById('eval-data').textContent);
    let activeTab = 'overview';
    let currentProblem = null;
    let currentSampleIdx = 0;

    // Initialize Header Tags
    function initHeader() {{
      const proto = data.protocol || {{}};
      const tagContainer = document.getElementById('header-protocol-tags');
      const tags = [];
      if (proto.temperature !== undefined) tags.push(`T = ${{proto.temperature}}`);
      if (proto.top_p !== undefined) tags.push(`top_p = ${{proto.top_p}}`);
      if (proto.top_k !== undefined) tags.push(`top_k = ${{proto.top_k}}`);
      if (proto.max_tokens !== undefined) tags.push(`max_tokens = ${{proto.max_tokens.toLocaleString()}}`);
      if (proto.concurrency !== undefined) tags.push(`concurrency = ${{proto.concurrency}}`);
      if (proto.n_samples !== undefined) tags.push(`n = ${{proto.n_samples}}`);

      tagContainer.innerHTML = tags.map(t =>
        `<span class="px-2 py-0.5 rounded bg-gray-800/80 text-gray-300 border border-gray-700/80 font-mono">${{t}}</span>`
      ).join('');

      if (data.baseline_name) {{
        const bTag = document.getElementById('header-baseline-tag');
        bTag.textContent = `Baseline: ${{data.baseline_name}}`;
        bTag.classList.remove('hidden');
      }}
    }}

    // Navigation Tabs Setup
    function initNavTabs() {{
      const nav = document.getElementById('tab-nav');
      const tabs = [
        {{ id: 'overview', label: '📊 Overview' }},
      ];

      const benchKeys = Object.keys(data.benchmarks);
      const iconMap = {{
        aime2026: '🧮 AIME 2026',
        hmmt2026: '📐 HMMT Feb 2026',
        lcbv6: '💻 LiveCodeBench v6',
        gpqa: '🔬 GPQA Diamond',
        doom: '🌀 DoomBench'
      }};

      benchKeys.forEach(k => {{
        tabs.push({{ id: k, label: iconMap[k] || k }});
      }});

      nav.innerHTML = tabs.map(t => `
        <button onclick="switchTab('${{t.id}}')" id="nav-btn-${{t.id}}" class="px-3.5 py-2 text-xs sm:text-sm font-medium border-b-2 transition whitespace-nowrap ${{
          activeTab === t.id
            ? 'border-emerald-500 text-emerald-400 font-semibold'
            : 'border-transparent text-gray-400 hover:text-gray-200 hover:border-gray-700'
        }}">
          ${{t.label}}
        </button>
      `).join('');
    }}

    function switchTab(tabId) {{
      activeTab = tabId;
      initNavTabs();
      renderActiveView();
    }}

    function renderActiveView() {{
      const container = document.getElementById('view-container');
      if (activeTab === 'overview') {{
        renderOverview(container);
      }} else if (activeTab === 'aime2026') {{
        renderAimeGrid(container, data.benchmarks['aime2026']);
      }} else if (activeTab === 'hmmt2026') {{
        renderMathBench(container, data.benchmarks['hmmt2026']);
      }} else if (activeTab === 'lcbv6') {{
        renderLcbView(container, data.benchmarks['lcbv6']);
      }} else if (activeTab === 'gpqa') {{
        renderGpqaView(container, data.benchmarks['gpqa']);
      }} else if (activeTab === 'doom') {{
        renderDoomView(container, data.benchmarks['doom']);
      }} else if (data.benchmarks[activeTab]) {{
        renderGenericBench(container, data.benchmarks[activeTab]);
      }}
    }}

    // ==========================================
    // OVERVIEW VIEW
    // ==========================================
    function renderOverview(container) {{
      const benches = Object.values(data.benchmarks);

      let cardsHtml = benches.map(b => {{
        const delta = b.delta_vs_baseline;
        let deltaHtml = '';
        if (delta !== null && delta !== undefined) {{
          const isPos = delta >= 0;
          deltaHtml = `<span class="text-xs font-semibold ${{isPos ? 'text-emerald-400' : 'text-rose-400'}}">
            ${{isPos ? '+' : ''}}${{delta.toFixed(1)}}% vs ${{b.baseline_accuracy}}%
          </span>`;
        }}

        // Truncation count
        const lenTrunc = b.finish_reasons['length'] || 0;
        const lenBadge = lenTrunc > 0
          ? `<span class="px-2 py-0.5 rounded bg-rose-500/10 text-rose-400 border border-rose-500/20 text-xs font-medium" title="Samples truncated by max context limit">⚠️ ${{lenTrunc}} truncated</span>`
          : `<span class="px-2 py-0.5 rounded bg-gray-800 text-gray-400 text-xs">0 truncated</span>`;

        return `
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 hover:border-gray-700 transition cursor-pointer" onclick="switchTab('${{b.name}}')">
            <div class="flex items-center justify-between mb-2">
              <span class="text-xs font-semibold text-gray-400 uppercase tracking-wider">${{b.display_name}}</span>
              ${{lenBadge}}
            </div>
            <div class="flex items-baseline space-x-2">
              <span class="text-3xl font-extrabold text-white">${{b.accuracy}}%</span>
              ${{deltaHtml}}
            </div>
            <div class="mt-4 pt-3 border-t border-gray-800/80 flex items-center justify-between text-xs text-gray-400">
              <span>Pass@4: <strong class="text-gray-200">${{b.pass_at_k}}%</strong></span>
              <span>Avg tok/s: <strong class="text-gray-200">${{b.speed_stats.avg || 0}}</strong></span>
              <span>${{b.n_correct}} / ${{b.n_samples}}</span>
            </div>
          </div>
        `;
      }}).join('');

      container.innerHTML = `
        <div class="space-y-6">
          <!-- Benchmark Summary Cards -->
          <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            ${{cardsHtml}}
          </div>

          <!-- Charts Section -->
          <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <!-- Accuracy vs Baseline Chart -->
            <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5">
              <h3 class="text-sm font-semibold text-gray-300 mb-4 flex items-center justify-between">
                <span>Accuracy Comparison vs Baseline</span>
                <span class="text-xs text-gray-500">Mean pass@1</span>
              </h3>
              <div class="relative h-64">
                <canvas id="overview-chart-baseline"></canvas>
              </div>
            </div>

            <!-- Consensus Breakdown Chart -->
            <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5">
              <h3 class="text-sm font-semibold text-gray-300 mb-4 flex items-center justify-between">
                <span>Sample Consensus (Consistency)</span>
                <span class="text-xs text-gray-500">Distribution of 4/4 to 0/4</span>
              </h3>
              <div class="relative h-64">
                <canvas id="overview-chart-consensus"></canvas>
              </div>
            </div>
          </div>

          <!-- Token Length & Speed Stats Table -->
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl overflow-hidden">
            <div class="px-5 py-3.5 border-b border-gray-800 flex items-center justify-between">
              <h3 class="text-sm font-semibold text-gray-200">Execution & Diagnostic Metrics</h3>
              <span class="text-xs text-gray-400">4 samples per problem</span>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left text-xs text-gray-300">
                <thead class="bg-gray-950/50 text-gray-400 uppercase font-semibold border-b border-gray-800">
                  <tr>
                    <th class="px-5 py-3">Benchmark</th>
                    <th class="px-4 py-3">Problems</th>
                    <th class="px-4 py-3">Accuracy</th>
                    <th class="px-4 py-3">Pass@4</th>
                    <th class="px-4 py-3">Avg Tok/s</th>
                    <th class="px-4 py-3">Avg Tokens</th>
                    <th class="px-4 py-3">Correct vs Incorrect Len</th>
                    <th class="px-4 py-3">Truncated</th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-gray-800/60 font-mono">
                  ${{benches.map(b => `
                    <tr class="hover:bg-gray-800/30 transition">
                      <td class="px-5 py-3 font-sans font-medium text-white">${{b.display_name}}</td>
                      <td class="px-4 py-3">${{b.n_problems}}</td>
                      <td class="px-4 py-3 font-semibold text-emerald-400">${{b.accuracy}}%</td>
                      <td class="px-4 py-3">${{b.pass_at_k}}%</td>
                      <td class="px-4 py-3">${{b.speed_stats.avg || 0}}</td>
                      <td class="px-4 py-3">${{b.token_stats.avg || 0}}</td>
                      <td class="px-4 py-3 text-gray-400">
                        <span class="text-emerald-400">${{b.token_stats.correct_avg || 0}}</span> /
                        <span class="text-rose-400">${{b.token_stats.incorrect_avg || 0}}</span>
                      </td>
                      <td class="px-4 py-3 ${{b.finish_reasons['length'] ? 'text-rose-400 font-bold' : 'text-gray-500'}}">
                        ${{b.finish_reasons['length'] || 0}}
                      </td>
                    </tr>
                  `).join('')}}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      `;

      // Init Charts
      setTimeout(() => {{
        initOverviewCharts(benches);
      }}, 50);
    }}

    function initOverviewCharts(benches) {{
      const ctxBaseline = document.getElementById('overview-chart-baseline');
      if (ctxBaseline) {{
        const labels = benches.map(b => b.display_name);
        const modelScores = benches.map(b => b.accuracy);
        const baselineScores = benches.map(b => b.baseline_accuracy || 0);

        new Chart(ctxBaseline, {{
          type: 'bar',
          data: {{
            labels: labels,
            datasets: [
              {{
                label: data.model,
                data: modelScores,
                backgroundColor: 'rgba(16, 185, 129, 0.85)',
                borderRadius: 4,
              }},
              {{
                label: data.baseline_name || 'Baseline',
                data: baselineScores,
                backgroundColor: 'rgba(56, 189, 248, 0.4)',
                borderColor: 'rgba(56, 189, 248, 0.8)',
                borderWidth: 1,
                borderRadius: 4,
              }}
            ]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#9ca3af', font: {{ size: 11 }} }} }} }},
            scales: {{
              y: {{ beginAtZero: true, max: 100, grid: {{ color: '#1f2937' }}, ticks: {{ color: '#9ca3af' }} }},
              x: {{ grid: {{ display: false }}, ticks: {{ color: '#9ca3af' }} }}
            }}
          }}
        }});
      }}

      const ctxConsensus = document.getElementById('overview-chart-consensus');
      if (ctxConsensus) {{
        const labels = benches.map(b => b.display_name);
        const c4 = benches.map(b => b.consensus['4/4'] || 0);
        const c3 = benches.map(b => b.consensus['3/4'] || 0);
        const c2 = benches.map(b => b.consensus['2/4'] || 0);
        const c1 = benches.map(b => b.consensus['1/4'] || 0);
        const c0 = benches.map(b => b.consensus['0/4'] || 0);

        new Chart(ctxConsensus, {{
          type: 'bar',
          data: {{
            labels: labels,
            datasets: [
              {{ label: '4/4 Solid Pass', data: c4, backgroundColor: '#059669' }},
              {{ label: '3/4 High Confidence', data: c3, backgroundColor: '#0d9488' }},
              {{ label: '2/4 Split', data: c2, backgroundColor: '#0284c7' }},
              {{ label: '1/4 Lucky', data: c1, backgroundColor: '#d97706' }},
              {{ label: '0/4 Solid Fail', data: c0, backgroundColor: '#e11d48' }},
            ]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            scales: {{
              x: {{ stacked: true, grid: {{ display: false }}, ticks: {{ color: '#9ca3af' }} }},
              y: {{ stacked: true, grid: {{ color: '#1f2937' }}, ticks: {{ color: '#9ca3af' }} }}
            }},
            plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#9ca3af', font: {{ size: 10 }} }} }} }}
          }}
        }});
      }}
    }}

    // ==========================================
    // AIME 2026: 2 x 15 PROBLEM GRID
    // ==========================================
    function renderAimeGrid(container, bench) {{
      if (!bench) return;
      const problems = bench.problems || [];
      const truncCount = bench.finish_reasons['length'] || 0;

      // Ensure we have at least 30 slots (AIME I: 1-15, AIME II: 16-30)
      const part1 = problems.slice(0, 15);
      const part2 = problems.slice(15, 30);

      function renderProblemCell(p, displayIdx) {{
        if (!p) {{
          return `<div class="p-3 rounded-lg border border-gray-800/40 bg-gray-900/30 text-gray-700 flex flex-col items-center justify-center text-xs">#${{displayIdx}}</div>`;
        }}

        const passed = p.correct_samples;
        const total = p.total_samples || 4;
        let colorClass = 'bg-rose-950/40 border-rose-800/50 text-rose-300 hover:border-rose-500';
        if (passed === total && total > 0) {{
          colorClass = 'bg-emerald-950/50 border-emerald-800/60 text-emerald-300 hover:border-emerald-400';
        }} else if (passed >= 2) {{
          colorClass = 'bg-teal-950/40 border-teal-800/50 text-teal-300 hover:border-teal-400';
        }} else if (passed === 1) {{
          colorClass = 'bg-amber-950/40 border-amber-800/50 text-amber-300 hover:border-amber-400';
        }}

        const truncIcon = p.has_length_truncation
          ? `<span class="absolute top-1 right-1 text-[10px]" title="Sample hit context limit">⚠️</span>`
          : '';

        return `
          <div onclick="openProblemModal('${{bench.name}}', '${{p.problem_id}}')"
               class="relative p-3 rounded-lg border ${{colorClass}} transition transform hover:-translate-y-0.5 hover:shadow-lg cursor-pointer flex flex-col items-center justify-center text-center">
            ${{truncIcon}}
            <span class="text-xs font-mono font-bold">#${{displayIdx}}</span>
            <span class="text-sm font-extrabold mt-0.5">${{passed}}/${{total}}</span>
            <span class="text-[10px] opacity-75 font-mono">gold: ${{p.gold}}</span>
          </div>
        `;
      }}

      container.innerHTML = `
        <div class="space-y-6">
          <!-- Summary Header -->
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 class="text-lg font-bold text-white flex items-center space-x-2">
                <span>🧮 AIME 2026 Problem Grid (2 × 15)</span>
                <span class="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">${{bench.accuracy}}% Accuracy</span>
              </h2>
              <p class="text-xs text-gray-400 mt-1">Click on any problem tile to inspect the full step-by-step reasoning trace, token length, and prediction.</p>
            </div>
            <div class="flex items-center space-x-3 text-xs font-mono">
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Pass@4: <strong class="text-white">${{bench.pass_at_k}}%</strong></span>
              <span class="px-2.5 py-1 rounded ${{truncCount > 0 ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20' : 'bg-gray-800 text-gray-400 border border-gray-700'}}">
                ${{truncCount > 0 ? `⚠️ ${{truncCount}} Cutoff Truncations` : '0 Truncations'}}
              </span>
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Avg: <strong class="text-white">${{bench.token_stats.avg}} tok</strong></span>
            </div>
          </div>

          <!-- Color Legend -->
          <div class="flex items-center space-x-4 text-xs">
            <span class="text-gray-400">Legend:</span>
            <span class="flex items-center space-x-1.5"><span class="w-3 h-3 rounded bg-emerald-500"></span><span class="text-gray-300">4/4 Passed</span></span>
            <span class="flex items-center space-x-1.5"><span class="w-3 h-3 rounded bg-teal-500"></span><span class="text-gray-300">2-3/4 Passed</span></span>
            <span class="flex items-center space-x-1.5"><span class="w-3 h-3 rounded bg-amber-500"></span><span class="text-gray-300">1/4 Passed</span></span>
            <span class="flex items-center space-x-1.5"><span class="w-3 h-3 rounded bg-rose-500"></span><span class="text-gray-300">0/4 Failed</span></span>
            <span class="flex items-center space-x-1.5"><span class="text-[12px]">⚠️</span><span class="text-gray-300">Context Truncation</span></span>
          </div>

          <!-- The 2x15 Grid -->
          <div class="space-y-4">
            <!-- Row 1: Part I (1-15) -->
            <div class="bg-gray-900/50 border border-gray-800 rounded-xl p-4">
              <div class="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">AIME Part I (Problems 1 – 15)</div>
              <div class="grid grid-cols-5 sm:grid-cols-8 md:grid-cols-10 lg:grid-cols-15 gap-2.5">
                ${{Array.from({{length: 15}}).map((_, i) => renderProblemCell(part1[i], i + 1)).join('')}}
              </div>
            </div>

            <!-- Row 2: Part II (16-30) -->
            <div class="bg-gray-900/50 border border-gray-800 rounded-xl p-4">
              <div class="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">AIME Part II (Problems 16 – 30)</div>
              <div class="grid grid-cols-5 sm:grid-cols-8 md:grid-cols-10 lg:grid-cols-15 gap-2.5">
                ${{Array.from({{length: 15}}).map((_, i) => renderProblemCell(part2[i], i + 16)).join('')}}
              </div>
            </div>
          </div>
        </div>
      `;
    }}

    // ==========================================
    // HMMT VIEW
    // ==========================================
    function renderMathBench(container, bench) {{
      if (!bench) return;
      const problems = bench.problems || [];

      container.innerHTML = `
        <div class="space-y-6">
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 class="text-lg font-bold text-white flex items-center space-x-2">
                <span>📐 ${{bench.display_name}}</span>
                <span class="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">${{bench.accuracy}}% Accuracy</span>
              </h2>
              <p class="text-xs text-gray-400 mt-1">33 Problems graded with SymPy algebraic equivalence.</p>
            </div>
            <div class="flex items-center space-x-3 text-xs font-mono">
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Pass@4: <strong class="text-white">${{bench.pass_at_k}}%</strong></span>
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Truncated: <strong class="text-white">${{bench.finish_reasons['length'] || 0}}</strong></span>
            </div>
          </div>

          <div class="grid grid-cols-3 sm:grid-cols-6 md:grid-cols-8 lg:grid-cols-11 gap-2.5">
            ${{problems.map((p, idx) => {{
              const passed = p.correct_samples;
              const total = p.total_samples || 4;
              let colorClass = 'bg-rose-950/40 border-rose-800/50 text-rose-300 hover:border-rose-500';
              if (passed === total && total > 0) {{
                colorClass = 'bg-emerald-950/50 border-emerald-800/60 text-emerald-300 hover:border-emerald-400';
              }} else if (passed >= 2) {{
                colorClass = 'bg-teal-950/40 border-teal-800/50 text-teal-300 hover:border-teal-400';
              }} else if (passed === 1) {{
                colorClass = 'bg-amber-950/40 border-amber-800/50 text-amber-300 hover:border-amber-400';
              }}

              return `
                <div onclick="openProblemModal('${{bench.name}}', '${{p.problem_id}}')"
                     class="p-3 rounded-lg border ${{colorClass}} transition transform hover:-translate-y-0.5 cursor-pointer flex flex-col items-center justify-center text-center">
                  <span class="text-xs font-mono font-bold">#${{idx + 1}}</span>
                  <span class="text-sm font-extrabold mt-0.5">${{passed}}/${{total}}</span>
                  <span class="text-[10px] opacity-75 font-mono truncate max-w-full" title="${{p.gold}}">${{p.gold}}</span>
                </div>
              `;
            }}).join('')}}
          </div>
        </div>
      `;
    }}

    // ==========================================
    // LIVECODEBENCH VIEW
    // ==========================================
    function renderLcbView(container, bench) {{
      if (!bench) return;
      const problems = bench.problems || [];

      container.innerHTML = `
        <div class="space-y-6">
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 class="text-lg font-bold text-white flex items-center space-x-2">
                <span>💻 ${{bench.display_name}}</span>
                <span class="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">${{bench.accuracy}}% Accuracy</span>
              </h2>
              <p class="text-xs text-gray-400 mt-1">Python code generation evaluated in isolated child subprocesses.</p>
            </div>
            <div class="flex items-center space-x-3 text-xs font-mono">
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Pass@4: <strong class="text-white">${{bench.pass_at_k}}%</strong></span>
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Problems: <strong class="text-white">${{problems.length}}</strong></span>
            </div>
          </div>

          <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            ${{problems.map(p => {{
              const passed = p.correct_samples;
              const total = p.total_samples;
              const isPass = passed > 0;
              return `
                <div onclick="openProblemModal('${{bench.name}}', '${{p.problem_id}}')"
                     class="bg-gray-900/60 border border-gray-800 hover:border-gray-700 p-4 rounded-xl transition cursor-pointer flex flex-col justify-between space-y-3">
                  <div class="flex items-center justify-between">
                    <span class="font-mono text-sm font-bold text-white">${{p.problem_id}}</span>
                    <span class="px-2 py-0.5 rounded text-xs font-semibold ${{
                      passed === total ? 'bg-emerald-500/20 text-emerald-300' :
                      passed > 0 ? 'bg-amber-500/20 text-amber-300' : 'bg-rose-500/20 text-rose-300'
                    }}">${{passed}}/${{total}} passed</span>
                  </div>
                  <div class="text-xs text-gray-400 flex items-center justify-between font-mono">
                    <span>${{p.avg_tokens}} tok</span>
                    <span>${{p.avg_tok_s}} tok/s</span>
                  </div>
                </div>
              `;
            }}).join('')}}
          </div>
        </div>
      `;
    }}

    // ==========================================
    // GPQA VIEW
    // ==========================================
    function renderGpqaView(container, bench) {{
      if (!bench) return;
      const problems = bench.problems || [];

      // Calculate Option Choice Counts
      const choices = {{ A: 0, B: 0, C: 0, D: 0, other: 0 }};
      problems.forEach(p => {{
        p.samples.forEach(s => {{
          const pred = (s.prediction || '').trim().toUpperCase();
          if (['A', 'B', 'C', 'D'].includes(pred)) choices[pred]++;
          else choices.other++;
        }});
      }});

      container.innerHTML = `
        <div class="space-y-6">
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 class="text-lg font-bold text-white flex items-center space-x-2">
                <span>🔬 ${{bench.display_name}}</span>
                <span class="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">${{bench.accuracy}}% Accuracy</span>
              </h2>
              <p class="text-xs text-gray-400 mt-1">Graduate-level science reasoning (198 questions, permuted choices).</p>
            </div>
            <div class="flex items-center space-x-3 text-xs font-mono">
              <span class="px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700">Pass@4: <strong class="text-white">${{bench.pass_at_k}}%</strong></span>
            </div>
          </div>

          <!-- Choice Bias Analysis -->
          <div class="grid grid-cols-1 md:grid-cols-4 gap-4">
            ${{['A', 'B', 'C', 'D'].map(opt => `
              <div class="bg-gray-900/50 border border-gray-800 p-4 rounded-xl text-center">
                <span class="text-xs text-gray-400 uppercase">Predicted Choice</span>
                <div class="text-2xl font-bold text-white mt-1">${{opt}}</div>
                <div class="text-xs text-emerald-400 font-mono mt-1">${{choices[opt]}} samples</div>
              </div>
            `).join('')}}
          </div>

          <!-- Problem List -->
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl overflow-hidden">
            <div class="px-5 py-3 border-b border-gray-800 text-xs font-semibold text-gray-400 uppercase">
              Questions (Showing ${{problems.length}})
            </div>
            <div class="max-h-[500px] overflow-y-auto divide-y divide-gray-800/60 custom-scrollbar">
              ${{problems.map((p, i) => `
                <div onclick="openProblemModal('${{bench.name}}', '${{p.problem_id}}')" class="p-4 hover:bg-gray-800/40 transition cursor-pointer flex items-center justify-between">
                  <div class="flex items-center space-x-3">
                    <span class="font-mono text-xs text-gray-500">#${{i+1}}</span>
                    <span class="font-mono text-sm text-gray-200">Question ${{p.problem_id}}</span>
                  </div>
                  <div class="flex items-center space-x-4">
                    <span class="text-xs font-mono text-gray-400">Gold: <strong class="text-emerald-400">${{p.gold}}</strong></span>
                    <span class="px-2 py-0.5 rounded text-xs font-semibold ${{
                      p.correct_samples === p.total_samples ? 'bg-emerald-500/20 text-emerald-300' :
                      p.correct_samples > 0 ? 'bg-amber-500/20 text-amber-300' : 'bg-rose-500/20 text-rose-300'
                    }}">${{p.correct_samples}}/${{p.total_samples}}</span>
                  </div>
                </div>
              `).join('')}}
            </div>
          </div>
        </div>
      `;
    }}

    // ==========================================
    // DOOM BENCH VIEW
    // ==========================================
    function renderDoomView(container, bench) {{
      if (!bench) return;
      const extra = bench.summary_extra || {{}};
      const loopFreeRate = extra.loop_free_rate !== undefined ? extra.loop_free_rate.toFixed(1) : '100.0';
      const doomLoopRate = extra.doom_loop_rate !== undefined ? extra.doom_loop_rate.toFixed(1) : '0.0';

      container.innerHTML = `
        <div class="space-y-6">
          <div class="bg-gray-900/70 border border-gray-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 class="text-lg font-bold text-white flex items-center space-x-2">
                <span>🌀 ${{bench.display_name}}</span>
                <span class="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">${{loopFreeRate}}% Loop Free</span>
              </h2>
              <p class="text-xs text-gray-400 mt-1">AntiDOOM adversarial repetition and degeneration detector.</p>
            </div>
          </div>

          <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div class="bg-gray-900/50 border border-gray-800 p-5 rounded-xl">
              <span class="text-xs text-gray-400 uppercase">Loop Free Rate (Clean)</span>
              <div class="text-3xl font-extrabold text-emerald-400 mt-1">${{loopFreeRate}}%</div>
            </div>
            <div class="bg-gray-900/50 border border-gray-800 p-5 rounded-xl">
              <span class="text-xs text-gray-400 uppercase">Doom Loop Rate (Degenerate)</span>
              <div class="text-3xl font-extrabold ${{doomLoopRate > 0 ? 'text-rose-400' : 'text-gray-400'}} mt-1">${{doomLoopRate}}%</div>
            </div>
          </div>
        </div>
      `;
    }}

    // ==========================================
    // DETAIL MODAL / DRAWER
    // ==========================================
    function openProblemModal(benchName, problemId) {{
      const b = data.benchmarks[benchName];
      if (!b) return;
      const prob = b.problems.find(p => String(p.problem_id) === String(problemId));
      if (!prob) return;

      currentProblem = prob;
      currentSampleIdx = 0;

      document.getElementById('modal-bench-tag').textContent = b.display_name;
      document.getElementById('modal-title').textContent = `Problem ${{prob.problem_id}}`;
      document.getElementById('modal-gold-tag').textContent = prob.gold ? `Gold: ${{prob.gold}}` : '';

      renderModalSampleTabs();
      renderModalBody();

      document.getElementById('problem-modal').classList.remove('hidden');
      if (window.renderMathInElement) {{
        renderMathInElement(document.getElementById('modal-body'), {{
          delimiters: [
            {{left: '$$', right: '$$', display: true}},
            {{left: '$', right: '$', display: false}},
            {{left: '\\(', right: '\\)', display: false}},
            {{left: '\\[', right: '\\]', display: true}}
          ]
        }});
      }}
    }}

    function closeModal() {{
      document.getElementById('problem-modal').classList.add('hidden');
    }}

    function renderModalSampleTabs() {{
      const tabs = document.getElementById('modal-sample-tabs');
      if (!currentProblem || !currentProblem.samples) return;

      tabs.innerHTML = currentProblem.samples.map((s, idx) => `
        <button onclick="selectSample(${{idx}})" class="px-3 py-1.5 rounded-lg text-xs font-mono font-medium transition flex items-center space-x-1.5 ${{
          currentSampleIdx === idx
            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
            : 'bg-gray-800 text-gray-400 hover:bg-gray-700/60'
        }}">
          <span>Sample ${{s.sample_idx}}</span>
          <span class="${{s.correct ? 'text-emerald-400' : 'text-rose-400'}}">${{s.correct ? '✓' : '✗'}}</span>
        </button>
      `).join('');
    }}

    function selectSample(idx) {{
      currentSampleIdx = idx;
      renderModalSampleTabs();
      renderModalBody();
    }}

    function renderModalBody() {{
      const container = document.getElementById('modal-body');
      if (!currentProblem || !currentProblem.samples || !currentProblem.samples[currentSampleIdx]) {{
        container.innerHTML = '<div class="text-gray-500 text-sm">No sample record available</div>';
        return;
      }}

      const s = currentProblem.samples[currentSampleIdx];
      const isLen = s.finish_reason === 'length';

      container.innerHTML = `
        <!-- Status Banner -->
        <div class="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-lg ${{
          s.correct ? 'bg-emerald-950/40 border border-emerald-800/60 text-emerald-300' : 'bg-rose-950/40 border border-rose-800/60 text-rose-300'
        }}">
          <div class="flex items-center space-x-3">
            <span class="text-sm font-bold">${{s.correct ? '✓ PASS' : '✗ FAIL'}}</span>
            <span class="text-xs font-mono">Pred: <strong class="text-white">${{s.prediction || '(empty)'}}</strong></span>
            ${{s.gold ? `<span class="text-xs font-mono">Expected: <strong class="text-white">${{s.gold}}</strong></span>` : ''}}
          </div>
          <div class="flex items-center space-x-2 text-xs font-mono">
            <span>${{s.n_new}} tokens</span>
            <span>·</span>
            <span>${{s.decode_tok_s}} tok/s</span>
            <span>·</span>
            <span class="${{isLen ? 'text-rose-400 font-bold' : 'text-gray-400'}}">finish: ${{s.finish_reason || 'stop'}}</span>
          </div>
        </div>

        ${{isLen ? `
          <div class="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg text-xs text-rose-300 flex items-center space-x-2">
            <span>⚠️</span>
            <span><strong>Truncation Alert:</strong> This generation was cut off mid-thought because it reached the server context/token limit (${{s.n_new}} tokens).</span>
          </div>
        ` : ''}}

        <!-- Thinking / Reasoning Trace -->
        ${{s.reasoning ? `
          <div>
            <div class="flex items-center justify-between mb-1.5">
              <span class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Reasoning Chain of Thought</span>
              <button onclick="copyToClipboard('reasoning-text')" class="text-xs text-emerald-400 hover:text-emerald-300">Copy Trace</button>
            </div>
            <pre id="reasoning-text" class="p-4 bg-gray-950 rounded-lg border border-gray-800 text-xs text-gray-300 leading-relaxed overflow-x-auto max-h-72 custom-scrollbar whitespace-pre-wrap">${{escapeHtml(s.reasoning)}}</pre>
          </div>
        ` : ''}}

        <!-- Final Answer / Text Block -->
        <div>
          <div class="flex items-center justify-between mb-1.5">
            <span class="text-xs font-semibold text-gray-400 uppercase tracking-wider">Final Output / Program</span>
            <button onclick="copyToClipboard('output-text')" class="text-xs text-emerald-400 hover:text-emerald-300">Copy Output</button>
          </div>
          <pre id="output-text" class="p-4 bg-gray-950 rounded-lg border border-gray-800 text-xs text-emerald-300/90 leading-relaxed overflow-x-auto max-h-80 custom-scrollbar whitespace-pre-wrap">${{escapeHtml(s.text)}}</pre>
        </div>
      `;
    }}

    function escapeHtml(text) {{
      return (text || '')
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
    }}

    function copyToClipboard(elementId) {{
      const el = document.getElementById(elementId);
      if (el) {{
        navigator.clipboard.writeText(el.innerText).then(() => {{
          alert('Copied to clipboard!');
        }});
      }}
    }}

    // Close on Escape key
    document.addEventListener('keydown', (e) => {{
      if (e.key === 'Escape') closeModal();
    }});

    // Boot App
    initHeader();
    initNavTabs();
    renderActiveView();
  </script>
</body>
</html>
"""
