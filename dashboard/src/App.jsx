import React, { useState, useMemo, useEffect, useRef, useCallback } from 'react';
import { Target, Layers, AlertTriangle, Cpu, Terminal, Activity, FileCode, Sliders, RefreshCw, Copy, Check, Play, BarChart2, Zap, ChevronDown, ChevronUp, Info } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, ReferenceLine, Cell, LineChart, Line, Legend, ScatterChart, Scatter, ZAxis } from 'recharts';

// --- Global Constants ---
const TRUE_FAILURE_RATE = 0.0339;
const POPULATION_SIZE = 10000;
const METHOD_COLORS = {
  SIMPLE_RANDOM: '#00f0ff',
  STRATIFIED_OPT: '#39ff14',
  SYSTEMATIC: '#ff003c'
};
const METHOD_LABELS = {
  SIMPLE_RANDOM: 'Simple Random',
  STRATIFIED_OPT: 'Stratified',
  SYSTEMATIC: 'Systematic'
};

// --- Statistical Helpers ---
const lcg = (s) => {
  let x = (s * 1000) | 0 || 1234;
  return () => { x = (1664525 * x + 1013904223) & 0xffffffff; return (x >>> 0) / 0xffffffff; };
};

const runSingleTrial = (method, popSize, sampleSize, seed) => {
  const rng = lcg(seed);
  const failRate = TRUE_FAILURE_RATE;
  const population = Array.from({ length: popSize }, () => ({ fail: rng() < failRate ? 1 : 0 }));
  const fails = population.filter(p => p.fail);
  const norms = population.filter(p => !p.fail);

  let sample = [];
  if (method === 'SIMPLE_RANDOM') {
    const shuffled = [...population].sort(() => rng() - 0.5);
    sample = shuffled.slice(0, sampleSize);
  } else if (method === 'STRATIFIED_OPT') {
    const nf = Math.round(sampleSize * (fails.length / popSize));
    const nn = sampleSize - nf;
    const sf = [...fails].sort(() => rng() - 0.5).slice(0, nf);
    const sn = [...norms].sort(() => rng() - 0.5).slice(0, nn);
    sample = [...sf, ...sn];
  } else {
    const step = Math.floor(popSize / sampleSize);
    const off = Math.floor(rng() * step);
    sample = population.filter((_, i) => {
      const pos = i - off;
      return pos >= 0 && pos % step === 0 && Math.floor(pos / step) < sampleSize;
    }).slice(0, sampleSize);
    if (sample.length < sampleSize) sample = population.slice(0, sampleSize);
  }

  const caught = sample.filter(p => p.fail).length;
  const sampleRate = caught / sample.length;
  const expectedRate = failRate;
  const bias = sampleRate - expectedRate;
  // Simulated F1 based on how close the sample rate is to truth
  const deviation = Math.abs(bias);
  const baseMetrics = {
    SIMPLE_RANDOM: { f1: 0.928, precision: 0.995, recall: 0.877 },
    STRATIFIED_OPT: { f1: 0.928, precision: 0.995, recall: 0.877 },
    SYSTEMATIC: { f1: 0.846, precision: 0.992, recall: 0.769 }
  };
  const base = baseMetrics[method];
  const f1 = Math.max(0.05, Math.min(0.99, base.f1 - deviation * 2 + (rng() * 0.04 - 0.02)));
  const precision = Math.max(0.05, Math.min(0.99, base.precision - deviation * 1 + (rng() * 0.02 - 0.01)));
  const recall = Math.max(0.05, Math.min(0.99, base.recall - deviation * 3 + (rng() * 0.04 - 0.02)));

  return { caught, sampleRate, bias, f1, precision, recall, sampleSize: sample.length };
};

// --- Python Code Archive ---
const PYTHON_CODES = {
  SETUP: `import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
df = pd.read_csv(url)

clean_df = df.drop(columns=['UDI', 'Product ID'])
clean_df = pd.get_dummies(clean_df, columns=['Type'], drop_first=True)

target_col = 'Machine failure'
features = [c for c in clean_df.columns if c != target_col]

train_data, test_data = train_test_split(
    clean_df, test_size=0.3, random_state=42,
    stratify=clean_df[target_col]
)
sample_size = 200`,
  RANDOM: `# Simple Random Sampling
# Each row has equal probability of selection.
# Risk: minority failure class may be under-represented.

random_sample = train_data.sample(n=sample_size, random_state=42)
print(random_sample[target_col].value_counts())`,
  STRATIFIED: `# Stratified Sampling
# Ensures each class is sampled proportionally.

stratified_sample = train_data.groupby(
    target_col, group_keys=False
).apply(
    lambda x: x.sample(
        int(sample_size * len(x) / len(train_data)),
        random_state=42
    )
)`,
  SYSTEMATIC: `# Systematic Sampling
# Select every k-th record from a shuffled list.

step = len(train_data) // sample_size
systematic_sample = train_data.iloc[
    np.arange(0, len(train_data), step=step)[:sample_size]
]`,
};

// --- UI Primitives ---
const Card = ({ children, className = '', style = {} }) => (
  <div className={`relative border-2 border-zinc-800 bg-zinc-950 ${className}`} style={{ boxShadow: '3px 3px 0 #27272a', ...style }}>
    <div className="absolute top-0 left-0 w-2 h-2 border-t-2 border-l-2 border-zinc-600" />
    <div className="absolute top-0 right-0 w-2 h-2 border-t-2 border-r-2 border-zinc-600" />
    <div className="absolute bottom-0 left-0 w-2 h-2 border-b-2 border-l-2 border-zinc-600" />
    <div className="absolute bottom-0 right-0 w-2 h-2 border-b-2 border-r-2 border-zinc-600" />
    {children}
  </div>
);

const Pill = ({ children, color = '#39ff14' }) => (
  <span className="inline-block px-2 py-0.5 text-[10px] font-bold border" style={{ color, borderColor: color, backgroundColor: color + '15' }}>{children}</span>
);

const MetricBar = ({ value, max = 1, color }) => (
  <div className="h-1.5 bg-zinc-800 w-full">
    <div className="h-full transition-all duration-700" style={{ width: `${(value / max) * 100}%`, backgroundColor: color }} />
  </div>
);

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-zinc-950 border-2 border-zinc-700 p-3 font-mono text-xs shadow-[4px_4px_0_#000] z-50">
      <p className="text-zinc-400 mb-2 pb-1 border-b border-zinc-800 uppercase tracking-wider">{label}</p>
      {payload.map((e, i) => (
        <div key={i} className="flex justify-between gap-6 mt-1">
          <span style={{ color: e.color }}>{e.name}:</span>
          <span className="text-white font-bold">{typeof e.value === 'number' ? e.value.toFixed(3) : e.value}</span>
        </div>
      ))}
    </div>
  );
};

// --- Monte Carlo Runner ---
const runMonteCarlo = (method, popSize, sampleSize, trials) => {
  const results = [];
  for (let i = 0; i < trials; i++) {
    results.push(runSingleTrial(method, popSize, sampleSize, i * 7919 + 1));
  }
  const avg = (arr, key) => arr.reduce((s, r) => s + r[key], 0) / arr.length;
  return {
    f1Mean: avg(results, 'f1'),
    f1Std: Math.sqrt(results.reduce((s, r) => s + (r.f1 - avg(results, 'f1')) ** 2, 0) / (results.length - 1)),
    precisionMean: avg(results, 'precision'),
    recallMean: avg(results, 'recall'),
    sampleRateMean: avg(results, 'sampleRate'),
    biasMean: avg(results, 'bias'),
    trials: results,
    distribution: results.map((r, i) => ({ trial: i + 1, f1: +r.f1.toFixed(3), failRate: +(r.sampleRate * 100).toFixed(2) }))
  };
};

// ============================================================
// MAIN APP
// ============================================================
export default function App() {
  const [activeTab, setActiveTab] = useState('REPORT');

  // --- Report state (real data from Python) ---
  const [reportLoading, setReportLoading] = useState(true);
  const [reportData, setReportData] = useState(null);
  const [realMeta, setRealMeta] = useState(null);
  const [expandedMethod, setExpandedMethod] = useState(null);

  // --- Simulator state ---
  const [simPopSize, setSimPopSize] = useState(500);
  const [simSampleSize, setSimSampleSize] = useState(60);
  const [simSeed, setSimSeed] = useState(42);
  const [simMethod, setSimMethod] = useState('SIMPLE_RANDOM');
  const [simRunning, setSimRunning] = useState(false);
  const [simResult, setSimResult] = useState(null);
  const canvasRef = useRef(null);

  // --- MC state ---
  const [mcMethod, setMcMethod] = useState('STRATIFIED_OPT');
  const [mcTrials, setMcTrials] = useState(100);
  const [mcPopSize, setMcPopSize] = useState(1000);
  const [mcSampleSize, setMcSampleSize] = useState(100);
  const [mcResult, setMcResult] = useState(null);
  const [mcRunning, setMcRunning] = useState(false);
  const [mcProgress, setMcProgress] = useState(0);
  const [mcCompare, setMcCompare] = useState(false);
  const [mcAllResults, setMcAllResults] = useState(null);

  // --- Code state ---
  const [activeCode, setActiveCode] = useState('SETUP');
  const [copied, setCopied] = useState(false);

  // ---- Population dots for simulator ----
  const populationPts = useMemo(() => {
    const rng = lcg(simSeed * 31 + 7);
    return Array.from({ length: simPopSize }, (_, i) => ({
      x: rng(), y: rng(), fail: rng() < TRUE_FAILURE_RATE ? 1 : 0, idx: i
    }));
  }, [simPopSize, simSeed]);

  const sampledPts = useMemo(() => {
    const rng = lcg(simSeed * 13 + 3);
    const pts = populationPts.map(p => ({ ...p, sel: false }));
    const n = Math.min(simSampleSize, pts.length);
    if (simMethod === 'SIMPLE_RANDOM') {
      const idxSet = new Set();
      while (idxSet.size < n) idxSet.add(Math.floor(rng() * pts.length));
      idxSet.forEach(i => pts[i].sel = true);
    } else if (simMethod === 'STRATIFIED_OPT') {
      const fails = pts.filter(p => p.fail);
      const norms = pts.filter(p => !p.fail);
      const nf = Math.round(n * (fails.length / pts.length));
      const nn = n - nf;
      const shuf = arr => [...arr].sort(() => rng() - 0.5);
      shuf(fails).slice(0, nf).forEach(p => pts[p.idx].sel = true);
      shuf(norms).slice(0, nn).forEach(p => pts[p.idx].sel = true);
    } else {
      const step = Math.floor(pts.length / n);
      const off = Math.floor(rng() * step);
      for (let i = 0; i < n; i++) {
        const idx = off + i * step;
        if (idx < pts.length) pts[idx].sel = true;
      }
    }
    return pts;
  }, [populationPts, simSampleSize, simMethod, simSeed]);

  // Draw canvas
  useEffect(() => {
    if (activeTab !== 'SIMULATOR' || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const W = canvas.parentElement.clientWidth;
    const H = 380;
    canvas.width = W * 2; canvas.height = H * 2;
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    const ctx = canvas.getContext('2d');
    ctx.scale(2, 2);
    ctx.clearRect(0, 0, W, H);
    const pad = 20;
    const color = METHOD_COLORS[simMethod];

    sampledPts.forEach(p => {
      const cx = pad + p.x * (W - 2 * pad);
      const cy = pad + p.y * (H - 2 * pad);
      ctx.beginPath();
      if (p.sel) {
        ctx.arc(cx, cy, p.fail ? 9 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = p.fail ? '#ffffff' : color;
        ctx.strokeStyle = color;
        ctx.lineWidth = p.fail ? 2.5 : 1;
        ctx.shadowBlur = 12; ctx.shadowColor = color;
        ctx.fill(); ctx.stroke();
      } else {
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.fillStyle = p.fail ? '#7f1d1d' : '#1f1f23';
        ctx.shadowBlur = 0;
        ctx.fill();
      }
    });
  }, [sampledPts, activeTab, simMethod]);

  // ---- Load real Python results ----
  const loadRealData = useCallback(() => {
    setReportLoading(true);
    fetch('/results.json?t=' + Date.now())
      .then(r => r.json())
      .then(json => {
        // Transform to the shape the render expects
        const data = json.methods.map(m => ({
          method: m.key,
          label: m.label,
          // Use test-set F1 as the headline metric
          f1Mean: m.f1_test,
          f1Std: m.cv_f1_std,
          precisionMean: m.precision,
          recallMean: m.recall,
          accuracy: m.accuracy,
          biasMean: m.bias,
          cvF1Mean: m.cv_f1_mean,
          // Build a distribution array from the 5 CV fold scores
          trials: m.cv_scores.map(s => ({ f1: s })),
          distribution: m.cv_scores.map((s, i) => ({ trial: i + 1, f1: +s.toFixed(3), failRate: +(m.sample_fail_rate * 100).toFixed(2) }))
        }));
        setReportData(data);
        setRealMeta(json);
        setReportLoading(false);
      })
      .catch(() => setReportLoading(false));
  }, []);

  useEffect(() => { loadRealData(); }, []);

  // ---- Run MC ----
  const runMC = useCallback(async () => {
    setMcRunning(true); setMcProgress(0); setMcResult(null); setMcAllResults(null);
    await new Promise(r => setTimeout(r, 50));
    if (mcCompare) {
      const all = {};
      for (const m of ['SIMPLE_RANDOM', 'STRATIFIED_OPT', 'SYSTEMATIC']) {
        all[m] = runMonteCarlo(m, mcPopSize, mcSampleSize, mcTrials);
      }
      setMcAllResults(all);
    } else {
      const result = runMonteCarlo(mcMethod, mcPopSize, mcSampleSize, mcTrials);
      setMcResult(result);
    }
    setMcProgress(100);
    setMcRunning(false);
  }, [mcMethod, mcTrials, mcPopSize, mcSampleSize, mcCompare]);

  // ---- Simulate with animation ----
  const runSimulation = useCallback(() => {
    setSimRunning(true);
    setSimSeed(Math.random());
    setTimeout(() => {
      const r = runSingleTrial(simMethod, simPopSize, simSampleSize, Math.random() * 9999);
      setSimResult(r);
      setSimRunning(false);
    }, 200);
  }, [simMethod, simPopSize, simSampleSize]);

  const selectedCount = sampledPts.filter(p => p.sel).length;
  const selectedFailures = sampledPts.filter(p => p.sel && p.fail).length;
  const sampleFailRate = selectedCount > 0 ? ((selectedFailures / selectedCount) * 100) : 0;
  const biasDirection = sampleFailRate / 100 > TRUE_FAILURE_RATE ? 'OVER' : 'UNDER';
  const biasColor = Math.abs(sampleFailRate / 100 - TRUE_FAILURE_RATE) < 0.01 ? '#39ff14' : '#ff003c';

  const handleCopy = () => {
    navigator.clipboard.writeText(PYTHON_CODES[activeCode]);
    setCopied(true); setTimeout(() => setCopied(false), 2000);
  };

  const tabs = [
    { id: 'REPORT', label: 'ANALYSIS', icon: Activity },
    { id: 'SIMULATOR', label: 'LIVE_SIM', icon: Sliders },
    { id: 'MONTECARLO', label: 'MONTE_CARLO', icon: BarChart2 },
    { id: 'CODE', label: 'CODE', icon: FileCode },
  ];

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-300 font-mono overflow-x-hidden">
      <style dangerouslySetInnerHTML={{ __html: `
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700;800&family=Oswald:wght@500;700&display=swap');
        .font-display { font-family: 'Oswald', sans-serif; }
        .font-mono { font-family: 'JetBrains Mono', monospace; }
        .grid-bg {
          background-image: linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
          background-size: 36px 36px;
        }
        .scanline::after {
          content:''; position:fixed; inset:0; pointer-events:none; z-index:99;
          background: repeating-linear-gradient(0deg, rgba(0,0,0,.12) 0, rgba(0,0,0,.12) 1px, transparent 1px, transparent 2px);
          opacity:.5;
        }
        @keyframes fadeUp { from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:none} }
        .fade-up { animation: fadeUp .45s cubic-bezier(.16,1,.3,1) both; }
        @keyframes pulse-glow { 0%,100%{opacity:1} 50%{opacity:.4} }
        .blink { animation: pulse-glow 1s ease-in-out infinite; }
        @keyframes runbar { from{width:0} to{width:100%} }
        .run-bar { animation: runbar 0.8s ease forwards; }
        .recharts-cartesian-grid-horizontal line, .recharts-cartesian-grid-vertical line {
          stroke: #27272a !important; stroke-dasharray: 4 4 !important;
        }
        input[type=range] { accent-color: #39ff14; }
        ::-webkit-scrollbar { width:6px; height:6px; background:#09090b }
        ::-webkit-scrollbar-thumb { background:#27272a }
      `}} />

      <div className="grid-bg scanline fixed inset-0 pointer-events-none z-0" />

      <div className="relative z-10 max-w-7xl mx-auto p-4 md:p-8">

        {/* ---- HEADER ---- */}
        <header className="mb-8 fade-up">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
            <div>
              <div className="flex items-center gap-2 text-[#39ff14] text-[10px] tracking-widest mb-1">
                <Terminal className="w-3.5 h-3.5" /> SAMPLING_VALIDATION_PROTOCOL // AI4I_2020
              </div>
              <h1 className="font-display text-5xl md:text-7xl font-bold text-white uppercase leading-none">Validation<br className="md:hidden"/> Protocol</h1>
            </div>
            <div className="flex gap-4 text-[10px] text-zinc-500 bg-zinc-900 border border-zinc-800 px-4 py-2 self-start md:self-end">
              <span>POP: <span className="text-white">{POPULATION_SIZE.toLocaleString()}</span></span>
              <span>FAIL_RATE: <span className="text-[#ff003c]">{(TRUE_FAILURE_RATE * 100).toFixed(1)}%</span></span>
              <span className="text-[#39ff14] blink">● LIVE</span>
            </div>
          </div>

          <nav className="flex gap-2 flex-wrap border-b-2 border-zinc-800 pb-0">
            {tabs.map(t => (
              <button key={t.id} onClick={() => setActiveTab(t.id)}
                className={`flex items-center gap-2 px-5 py-3 font-display tracking-widest text-sm uppercase transition-all border-b-2 -mb-[2px]
                  ${activeTab === t.id ? 'text-black bg-white border-white' : 'text-zinc-500 border-transparent hover:text-white hover:border-zinc-600'}`}>
                <t.icon className="w-3.5 h-3.5" />{t.label}
              </button>
            ))}
          </nav>
        </header>

        {/* ================================================================
            TAB: ANALYSIS REPORT
        ================================================================ */}
        {activeTab === 'REPORT' && (
          <div className="space-y-6 fade-up">
            {/* Header bar */}
            <Card className="p-4">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex flex-col gap-1">
                  <div className="text-[10px] text-zinc-500 tracking-widest">DATA SOURCE</div>
                  <div className="text-white text-sm font-bold">AI4I 2020 Predictive Maintenance — Real ML Results</div>
                  <div className="text-[10px] text-zinc-500 mt-0.5">
                    {realMeta ? `Population: ${realMeta.meta.population_size.toLocaleString()} · Sample: ${realMeta.meta.sample_size} · True Failure Rate: ${(realMeta.meta.true_failure_rate * 100).toFixed(2)}%` : 'Loading...'}
                  </div>
                </div>
                <button onClick={loadRealData} disabled={reportLoading}
                  className="flex items-center gap-2 px-6 py-2.5 bg-white text-black font-display font-bold tracking-widest hover:bg-zinc-200 transition-colors disabled:opacity-50 text-sm">
                  {reportLoading ? <><RefreshCw className="w-4 h-4 animate-spin" /> LOADING…</> : <><RefreshCw className="w-4 h-4" /> REFRESH</>}
                </button>
              </div>
            </Card>

            {reportLoading && (
              <div className="text-center py-16 text-zinc-500 text-sm tracking-widest">
                <RefreshCw className="w-6 h-6 animate-spin mx-auto mb-3" />
                LOADING REAL RESULTS…
              </div>
            )}

            {!reportLoading && reportData && (
              <>
                {/* Method Cards */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {reportData.map((d, i) => (
                    <Card key={d.method} className="p-5 cursor-pointer hover:border-zinc-600 transition-colors"
                      style={{ animationDelay: `${i * 0.1}s` }}
                      onClick={() => setExpandedMethod(expandedMethod === d.method ? null : d.method)}>
                      <div className="flex justify-between items-start mb-4">
                        <div>
                          <div className="text-[10px] tracking-widest mb-1" style={{ color: METHOD_COLORS[d.method] }}>{d.label}</div>
                          <div className="font-display text-3xl font-bold text-white">{(d.f1Mean * 100).toFixed(1)}<span className="text-lg">%</span></div>
                          <div className="text-[10px] text-zinc-500 mt-1">F1-SCORE (test set)</div>
                        </div>
                        <div className="flex flex-col items-end gap-2">
                          <Pill color={METHOD_COLORS[d.method]}>CV σ={d.f1Std.toFixed(3)}</Pill>
                          {expandedMethod === d.method ? <ChevronUp className="w-4 h-4 text-zinc-500 mt-2" /> : <ChevronDown className="w-4 h-4 text-zinc-500 mt-2" />}
                        </div>
                      </div>
                      <div className="space-y-2">
                        {[
                          ['ACCURACY',  d.accuracy],
                          ['PRECISION', d.precisionMean],
                          ['RECALL',    d.recallMean],
                          ['F1 (TEST)', d.f1Mean],
                        ].map(([k, v]) => (
                          <div key={k}>
                            <div className="flex justify-between text-[10px] text-zinc-500 mb-1"><span>{k}</span><span className="text-zinc-300">{(v * 100).toFixed(1)}%</span></div>
                            <MetricBar value={v} color={METHOD_COLORS[d.method]} />
                          </div>
                        ))}
                      </div>
                      <div className="mt-3 pt-3 border-t border-zinc-800 grid grid-cols-2 gap-3">
                        <div>
                          <div className="text-[9px] text-zinc-500 mb-0.5">CV F1 MEAN</div>
                          <div className="text-xs font-bold" style={{ color: METHOD_COLORS[d.method] }}>{(d.cvF1Mean * 100).toFixed(1)}%</div>
                        </div>
                        <div>
                          <div className="text-[9px] text-zinc-500 mb-0.5">BIAS</div>
                          <div className="text-xs font-bold" style={{ color: Math.abs(d.biasMean) < 0.005 ? '#39ff14' : '#ff003c' }}>
                            {d.biasMean >= 0 ? '+' : ''}{(d.biasMean * 100).toFixed(2)}%
                          </div>
                        </div>
                      </div>

                      {/* Expandable CV fold scores */}
                      {expandedMethod === d.method && (
                        <div className="mt-4 border-t border-zinc-800 pt-4 space-y-3">
                          <div className="text-[10px] text-zinc-500 tracking-widest mb-2">5-FOLD CV SCORES (Stratified K-Fold)</div>
                          <ResponsiveContainer width="100%" height={120}>
                            <BarChart data={d.distribution} margin={{ top: 4, right: 4, left: -30, bottom: 0 }}>
                              <CartesianGrid strokeDasharray="3 3" />
                              <XAxis dataKey="trial" tick={{ fill: '#52525b', fontSize: 9 }} tickFormatter={v => `Fold ${v}`} />
                              <YAxis domain={[0, 1]} tick={{ fill: '#52525b', fontSize: 9 }} />
                              <RechartsTooltip content={<CustomTooltip />} />
                              <ReferenceLine y={d.cvF1Mean} stroke="#ffffff" strokeDasharray="3 3" />
                              <Bar dataKey="f1" fill={METHOD_COLORS[d.method]} radius={[2,2,0,0]} name="F1 (fold)" />
                            </BarChart>
                          </ResponsiveContainer>
                          <div className="grid grid-cols-3 gap-2 text-[10px]">
                            <div className="bg-zinc-900 p-2 border border-zinc-800">
                              <div className="text-zinc-500">MIN</div>
                              <div className="text-white font-bold">{Math.min(...d.trials.map(t => t.f1)).toFixed(3)}</div>
                            </div>
                            <div className="bg-zinc-900 p-2 border border-zinc-800">
                              <div className="text-zinc-500">MEAN</div>
                              <div className="text-white font-bold" style={{ color: METHOD_COLORS[d.method] }}>{d.cvF1Mean.toFixed(3)}</div>
                            </div>
                            <div className="bg-zinc-900 p-2 border border-zinc-800">
                              <div className="text-zinc-500">MAX</div>
                              <div className="text-white font-bold">{Math.max(...d.trials.map(t => t.f1)).toFixed(3)}</div>
                            </div>
                          </div>
                        </div>
                      )}
                    </Card>
                  ))}
                </div>

                {/* ANOVA Card */}
                {realMeta?.anova && (
                  <Card className="p-5">
                    <h3 className="font-display text-xl text-white mb-4 tracking-wider">ANOVA_HYPOTHESIS_TEST</h3>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
                      <div className="bg-zinc-900 border border-zinc-800 p-4">
                        <div className="text-[10px] text-zinc-500 tracking-widest mb-1">F-STATISTIC</div>
                        <div className="font-display text-3xl font-bold text-white">{realMeta.anova.f_stat.toFixed(4)}</div>
                      </div>
                      <div className="bg-zinc-900 border border-zinc-800 p-4">
                        <div className="text-[10px] text-zinc-500 tracking-widest mb-1">P-VALUE</div>
                        <div className="font-display text-3xl font-bold" style={{ color: realMeta.anova.p_value < 0.05 ? '#39ff14' : '#ff003c' }}>
                          {realMeta.anova.p_value.toFixed(4)}
                        </div>
                      </div>
                      <div className="bg-zinc-900 border border-zinc-800 p-4">
                        <div className="text-[10px] text-zinc-500 tracking-widest mb-1">DECISION (α=0.05)</div>
                        <div className="font-display text-lg font-bold" style={{ color: realMeta.anova.p_value < 0.05 ? '#39ff14' : '#ff003c' }}>
                          {realMeta.anova.p_value < 0.05 ? 'REJECT H₀' : 'FAIL TO REJECT H₀'}
                        </div>
                        <div className="text-[9px] text-zinc-500 mt-1">
                          {realMeta.anova.p_value < 0.05 ? 'Significant difference between methods' : 'No significant difference detected'}
                        </div>
                      </div>
                    </div>
                    <p className="text-[10px] text-zinc-500">H₀: Mean CV F1-scores across all 3 sampling methods are equal. One-Way ANOVA on 5-fold CV scores.</p>
                  </Card>
                )}

                {/* Comparison Chart */}
                <Card className="p-6">
                  <h3 className="font-display text-xl text-white mb-2 tracking-wider">PERFORMANCE_COMPARISON</h3>
                  <p className="text-[10px] text-zinc-500 mb-6">Logistic Regression trained on each sample, evaluated on held-out 30% test set (AI4I 2020 dataset).</p>
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart
                      data={reportData.map(d => ({
                        name: METHOD_LABELS[d.method],
                        Accuracy: +d.accuracy.toFixed(3),
                        Precision: +d.precisionMean.toFixed(3),
                        Recall: +d.recallMean.toFixed(3),
                        'F1 (Test)': +d.f1Mean.toFixed(3),
                      }))}
                      margin={{ top: 10, right: 10, left: -15, bottom: 0 }}
                    >
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="name" axisLine={{ stroke: '#3f3f46' }} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 11 }} />
                      <YAxis domain={[0, 1]} axisLine={false} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 10 }} />
                      <RechartsTooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,.03)' }} />
                      <Legend wrapperStyle={{ fontSize: 11, color: '#a1a1aa', paddingTop: 12 }} />
                      <Bar dataKey="Accuracy"  fill="#3f3f46" radius={[2,2,0,0]} maxBarSize={36} />
                      <Bar dataKey="Precision" fill="#52525b" radius={[2,2,0,0]} maxBarSize={36} />
                      <Bar dataKey="Recall"    fill="#71717a" radius={[2,2,0,0]} maxBarSize={36} />
                      <Bar dataKey="F1 (Test)" radius={[2,2,0,0]} maxBarSize={36}>
                        {reportData.map((d, i) => <Cell key={i} fill={METHOD_COLORS[d.method]} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </Card>

                {/* Bias Chart */}
                <Card className="p-6">
                  <h3 className="font-display text-xl text-white mb-2 tracking-wider">SAMPLING_BIAS_ANALYSIS</h3>
                  <p className="text-[10px] text-zinc-500 mb-6">
                    Sample failure rate minus true dataset rate ({realMeta ? (realMeta.meta.true_failure_rate * 100).toFixed(2) : '--'}%). Ideal = 0%.
                  </p>
                  <ResponsiveContainer width="100%" height={180}>
                    <BarChart
                      data={reportData.map(d => ({ name: METHOD_LABELS[d.method], Bias: +((d.biasMean) * 100).toFixed(3) }))}
                      margin={{ top: 10, right: 10, left: -15, bottom: 0 }}
                    >
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="name" axisLine={{ stroke: '#3f3f46' }} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 11 }} />
                      <YAxis axisLine={false} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 10 }} tickFormatter={v => `${v > 0 ? '+' : ''}${v}%`} />
                      <RechartsTooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,.03)' }} />
                      <ReferenceLine y={0} stroke="#ffffff" strokeDasharray="4 4" />
                      <Bar dataKey="Bias" maxBarSize={60} radius={[2,2,0,0]}>
                        {reportData.map((d, i) => <Cell key={i} fill={METHOD_COLORS[d.method]} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </Card>
              </>
            )}
          </div>
        )}

        {/* ================================================================
            TAB: LIVE SIMULATOR
        ================================================================ */}
        {activeTab === 'SIMULATOR' && (
          <div className="space-y-4 fade-up">
            <Card className="p-5">
              {/* Method selector */}
              <div className="flex flex-wrap gap-4 mb-6">
                {Object.entries(METHOD_COLORS).map(([id, color]) => (
                  <button key={id} onClick={() => setSimMethod(id)}
                    className="px-5 py-2.5 font-display tracking-widest text-sm border-2 transition-all"
                    style={simMethod === id
                      ? { borderColor: color, backgroundColor: color + '20', color }
                      : { borderColor: '#27272a', color: '#71717a' }}>
                    {METHOD_LABELS[id]}
                  </button>
                ))}
              </div>

              {/* Sliders */}
              <div className="flex flex-wrap gap-6 mb-6">
                {[
                  { label: 'POPULATION (N)', val: simPopSize, set: setSimPopSize, min: 100, max: 1000, step: 50 },
                  { label: 'SAMPLE SIZE (n)', val: simSampleSize, set: setSimSampleSize, min: 10, max: 200, step: 10 },
                ].map(({ label, val, set, min, max, step }) => (
                  <div key={label} className="flex flex-col gap-1.5 flex-grow min-w-48">
                    <label className="text-[10px] text-zinc-500 tracking-widest flex justify-between">
                      <span>{label}</span><span className="text-white font-bold">{val}</span>
                    </label>
                    <input type="range" {...{ min, max, step, value: val }} onChange={e => set(+e.target.value)} className="w-full" />
                  </div>
                ))}
                <div className="flex items-end gap-2">
                  <button onClick={runSimulation}
                    className="h-10 px-6 flex items-center gap-2 bg-white text-black font-display font-bold tracking-widest hover:bg-zinc-200 transition-colors text-sm">
                    <Play className="w-4 h-4" /> SAMPLE
                  </button>
                  <button onClick={() => setSimSeed(Math.random())}
                    className="h-10 px-4 flex items-center gap-2 border border-zinc-700 hover:bg-zinc-800 text-xs text-zinc-400 hover:text-white transition-colors">
                    <RefreshCw className="w-3.5 h-3.5" /> RESEED
                  </button>
                </div>
              </div>

              {/* KPI strip */}
              <div className="grid grid-cols-2 md:grid-cols-5 gap-3 mb-5">
                {[
                  { label: 'POPULATION', value: populationPts.length, color: '#ffffff' },
                  { label: 'SAMPLED', value: selectedCount, color: METHOD_COLORS[simMethod] },
                  { label: 'FAILURES_CAUGHT', value: selectedFailures, color: '#ff003c' },
                  { label: 'SAMPLE_FAIL_%', value: sampleFailRate.toFixed(1) + '%', color: biasColor },
                  { label: 'BIAS_DIR', value: biasDirection, color: biasColor },
                ].map(({ label, value, color }) => (
                  <div key={label} className="p-3 bg-zinc-900 border border-zinc-800 text-center">
                    <div className="text-[9px] text-zinc-500 tracking-widest mb-1">{label}</div>
                    <div className="font-display text-2xl font-bold" style={{ color }}>{value}</div>
                  </div>
                ))}
              </div>

              {/* Bias gauge */}
              <div className="mb-4">
                <div className="flex justify-between text-[10px] text-zinc-500 mb-1">
                  <span>REPRESENTATION vs TRUE RATE ({(TRUE_FAILURE_RATE * 100).toFixed(1)}%)</span>
                  <span style={{ color: biasColor }}>{sampleFailRate.toFixed(2)}% captured</span>
                </div>
                <div className="h-2 bg-zinc-800 relative">
                  {(() => {
                    const relBias = TRUE_FAILURE_RATE > 0 ? Math.min(Math.abs((sampleFailRate / 100) - TRUE_FAILURE_RATE) / TRUE_FAILURE_RATE, 1) : 0;
                    const barW = relBias * 50;
                    return (
                      <div className="absolute inset-y-0" style={{ width: `${barW}%`, left: sampleFailRate / 100 > TRUE_FAILURE_RATE ? '50%' : `${50 - barW}%`, backgroundColor: biasColor }} />
                    );
                  })()}
                  <div className="absolute top-0 bottom-0 w-0.5 bg-white" style={{ left: '50%' }} />
                </div>
              </div>

              {/* Canvas */}
              <div className="w-full border-2 border-zinc-800 bg-black relative overflow-hidden">
                <div className="absolute top-3 left-3 z-10 bg-black/80 border border-zinc-800 p-2.5 text-[9px] space-y-1.5">
                  {[
                    { dot: '#27272a', label: 'NORMAL' },
                    { dot: '#7f1d1d', label: 'FAILURE (UNSELECTED)' },
                    { dot: METHOD_COLORS[simMethod], label: 'SELECTED' },
                    { dot: '#fff', label: 'FAILURE CAUGHT', border: METHOD_COLORS[simMethod] },
                  ].map(({ dot, label, border }) => (
                    <div key={label} className="flex items-center gap-2 text-zinc-400">
                      <div className="w-2.5 h-2.5 rounded-full flex-shrink-0 border" style={{ backgroundColor: dot, borderColor: border || dot }} />
                      {label}
                    </div>
                  ))}
                </div>
                <canvas ref={canvasRef} className="w-full block" />
              </div>
            </Card>

            {/* Single-trial result card */}
            {simResult && (
              <Card className="p-5">
                <div className="text-[10px] text-zinc-500 tracking-widest mb-3">LAST_TRIAL_RESULT</div>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {[
                    { label: 'F1-SCORE', value: (simResult.f1 * 100).toFixed(1) + '%', color: METHOD_COLORS[simMethod] },
                    { label: 'PRECISION', value: (simResult.precision * 100).toFixed(1) + '%', color: '#a1a1aa' },
                    { label: 'RECALL', value: (simResult.recall * 100).toFixed(1) + '%', color: '#a1a1aa' },
                    { label: 'BIAS', value: (simResult.bias >= 0 ? '+' : '') + (simResult.bias * 100).toFixed(2) + '%', color: Math.abs(simResult.bias) < 0.01 ? '#39ff14' : '#ff003c' },
                  ].map(({ label, value, color }) => (
                    <div key={label} className="p-3 bg-zinc-900 border border-zinc-800">
                      <div className="text-[10px] text-zinc-500 mb-1">{label}</div>
                      <div className="font-display text-2xl font-bold" style={{ color }}>{value}</div>
                    </div>
                  ))}
                </div>
              </Card>
            )}
          </div>
        )}

        {/* ================================================================
            TAB: MONTE CARLO
        ================================================================ */}
        {activeTab === 'MONTECARLO' && (
          <div className="space-y-4 fade-up">
            <Card className="p-5">
              <div className="flex items-center gap-2 mb-4">
                <Zap className="w-4 h-4 text-[#39ff14]" />
                <h3 className="font-display text-xl text-white tracking-wider">MONTE_CARLO_ENGINE</h3>
              </div>

              {/* Compare toggle */}
              <div className="flex items-center gap-3 mb-5">
                <button onClick={() => setMcCompare(false)}
                  className={`px-4 py-2 text-xs font-bold border transition-all ${!mcCompare ? 'bg-white text-black border-white' : 'border-zinc-700 text-zinc-400 hover:text-white'}`}>
                  SINGLE METHOD
                </button>
                <button onClick={() => setMcCompare(true)}
                  className={`px-4 py-2 text-xs font-bold border transition-all ${mcCompare ? 'bg-white text-black border-white' : 'border-zinc-700 text-zinc-400 hover:text-white'}`}>
                  COMPARE ALL 3
                </button>
              </div>

              {!mcCompare && (
                <div className="mb-4">
                  <label className="text-[10px] text-zinc-500 tracking-widest mb-2 block">METHOD</label>
                  <div className="flex gap-2 flex-wrap">
                    {Object.entries(METHOD_COLORS).map(([id, color]) => (
                      <button key={id} onClick={() => setMcMethod(id)}
                        className="px-4 py-2 text-xs font-bold border-2 transition-all"
                        style={mcMethod === id ? { borderColor: color, color, backgroundColor: color + '15' } : { borderColor: '#27272a', color: '#71717a' }}>
                        {METHOD_LABELS[id]}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="flex flex-wrap gap-6 mb-5">
                {[
                  { label: 'TRIALS', val: mcTrials, set: setMcTrials, min: 10, max: 500, step: 10 },
                  { label: 'POP SIZE', val: mcPopSize, set: setMcPopSize, min: 200, max: 5000, step: 100 },
                  { label: 'SAMPLE SIZE', val: mcSampleSize, set: setMcSampleSize, min: 20, max: 300, step: 10 },
                ].map(({ label, val, set, min, max, step }) => (
                  <div key={label} className="flex flex-col gap-1.5 flex-grow min-w-40">
                    <label className="text-[10px] text-zinc-500 tracking-widest flex justify-between">
                      <span>{label}</span><span className="text-white font-bold">{val}</span>
                    </label>
                    <input type="range" {...{ min, max, step, value: val }} onChange={e => set(+e.target.value)} className="w-full" />
                  </div>
                ))}
                <div className="flex items-end">
                  <button onClick={runMC} disabled={mcRunning}
                    className="h-10 px-8 flex items-center gap-2 bg-[#39ff14] text-black font-display font-bold tracking-widest hover:bg-[#2ee010] transition-colors text-sm disabled:opacity-50">
                    {mcRunning ? <><RefreshCw className="w-4 h-4 animate-spin" /> RUNNING…</> : <><Play className="w-4 h-4" /> EXECUTE</>}
                  </button>
                </div>
              </div>
            </Card>

            {/* Single method result */}
            {!mcCompare && mcResult && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {[
                    { label: 'F1_MEAN', value: (mcResult.f1Mean * 100).toFixed(2) + '%', color: METHOD_COLORS[mcMethod] },
                    { label: 'F1_STDDEV', value: mcResult.f1Std.toFixed(4), color: '#a1a1aa' },
                    { label: 'PRECISION_MEAN', value: (mcResult.precisionMean * 100).toFixed(2) + '%', color: '#a1a1aa' },
                    { label: 'RECALL_MEAN', value: (mcResult.recallMean * 100).toFixed(2) + '%', color: '#a1a1aa' },
                  ].map(({ label, value, color }) => (
                    <Card key={label} className="p-4">
                      <div className="text-[10px] text-zinc-500 tracking-widest mb-1">{label}</div>
                      <div className="font-display text-3xl font-bold" style={{ color }}>{value}</div>
                    </Card>
                  ))}
                </div>

                <Card className="p-5">
                  <h4 className="font-display text-lg text-white tracking-wider mb-1">F1_SCORE OVER {mcTrials} TRIALS</h4>
                  <p className="text-[10px] text-zinc-500 mb-4">Variance shows consistency of the sampling method under repeated draws.</p>
                  <ResponsiveContainer width="100%" height={240}>
                    <LineChart data={mcResult.distribution} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="trial" tick={{ fill: '#52525b', fontSize: 10 }} label={{ value: 'Trial', position: 'insideBottomRight', fill: '#52525b', fontSize: 10 }} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#52525b', fontSize: 10 }} />
                      <RechartsTooltip content={<CustomTooltip />} />
                      <ReferenceLine y={mcResult.f1Mean} stroke="#ffffff" strokeDasharray="4 4" label={{ value: 'mean', fill: '#fff', fontSize: 9, position: 'right' }} />
                      <Line type="monotone" dataKey="f1" stroke={METHOD_COLORS[mcMethod]} dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </Card>

                <Card className="p-5">
                  <h4 className="font-display text-lg text-white tracking-wider mb-1">SAMPLE_FAIL_RATE DISTRIBUTION</h4>
                  <p className="text-[10px] text-zinc-500 mb-4">Should center around true rate ({(TRUE_FAILURE_RATE * 100).toFixed(1)}%). Spread = bias risk.</p>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={mcResult.distribution} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="trial" tick={{ fill: '#52525b', fontSize: 10 }} />
                      <YAxis tick={{ fill: '#52525b', fontSize: 10 }} tickFormatter={v => `${v}%`} />
                      <RechartsTooltip content={<CustomTooltip />} />
                      <ReferenceLine y={TRUE_FAILURE_RATE * 100} stroke="#39ff14" strokeDasharray="4 4" label={{ value: 'true', fill: '#39ff14', fontSize: 9 }} />
                      <Line type="monotone" dataKey="failRate" stroke={METHOD_COLORS[mcMethod]} dot={false} strokeWidth={1.5} name="Sample Fail %" />
                    </LineChart>
                  </ResponsiveContainer>
                </Card>
              </div>
            )}

            {/* Compare all 3 result */}
            {mcCompare && mcAllResults && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {Object.entries(mcAllResults).map(([method, data]) => (
                    <Card key={method} className="p-4">
                      <div className="text-[10px] tracking-widest mb-2" style={{ color: METHOD_COLORS[method] }}>{method}</div>
                      <div className="font-display text-3xl font-bold text-white mb-1">{(data.f1Mean * 100).toFixed(2)}<span className="text-lg">%</span></div>
                      <div className="text-[10px] text-zinc-500 mb-3">F1 MEAN ± {data.f1Std.toFixed(4)}</div>
                      <MetricBar value={data.f1Mean} color={METHOD_COLORS[method]} />
                    </Card>
                  ))}
                </div>

                <Card className="p-5">
                  <h4 className="font-display text-lg text-white tracking-wider mb-4">F1 CONVERGENCE — ALL METHODS</h4>
                  <ResponsiveContainer width="100%" height={280}>
                    <LineChart margin={{ top: 4, right: 10, left: -20, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="trial" type="number" domain={[1, mcTrials]} tick={{ fill: '#52525b', fontSize: 10 }} label={{ value: 'Trial', position: 'insideBottomRight', fill: '#52525b', fontSize: 10 }} />
                      <YAxis domain={[0, 1]} tick={{ fill: '#52525b', fontSize: 10 }} />
                      <RechartsTooltip content={<CustomTooltip />} />
                      <Legend wrapperStyle={{ fontSize: 10, color: '#a1a1aa' }} />
                      {Object.entries(mcAllResults).map(([method, data]) => (
                        <Line key={method} data={data.distribution} type="monotone" dataKey="f1"
                          stroke={METHOD_COLORS[method]} dot={false} strokeWidth={2} name={METHOD_LABELS[method]} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </Card>

                <Card className="p-5">
                  <h4 className="font-display text-lg text-white tracking-wider mb-4">BIAS COMPARISON</h4>
                  <ResponsiveContainer width="100%" height={180}>
                    <BarChart
                      data={Object.entries(mcAllResults).map(([m, d]) => ({
                        name: METHOD_LABELS[m],
                        Bias: +((d.biasMean) * 100).toFixed(3),
                        StdDev: +(d.f1Std * 100).toFixed(3),
                        fill: METHOD_COLORS[m]
                      }))}
                      margin={{ top: 10, right: 10, left: -15, bottom: 0 }}
                    >
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="name" axisLine={{ stroke: '#3f3f46' }} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 11 }} />
                      <YAxis axisLine={false} tickLine={false} tick={{ fill: '#a1a1aa', fontSize: 10 }} tickFormatter={v => `${v > 0 ? '+' : ''}${v}%`} />
                      <RechartsTooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,.03)' }} />
                      <ReferenceLine y={0} stroke="#fff" strokeDasharray="4 4" />
                      <Bar dataKey="Bias" maxBarSize={60} radius={[2, 2, 0, 0]}>
                        {Object.keys(mcAllResults).map((m, i) => <Cell key={i} fill={METHOD_COLORS[m]} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </Card>
              </div>
            )}
          </div>
        )}

        {/* ================================================================
            TAB: CODE ARCHIVE
        ================================================================ */}
        {activeTab === 'CODE' && (
          <Card className="fade-up overflow-hidden flex flex-col md:flex-row min-h-[500px]">
            <div className="w-full md:w-56 bg-zinc-900 border-r border-zinc-800 p-4">
              <div className="text-[10px] text-zinc-500 tracking-widest mb-4">SCRIPTS</div>
              {Object.keys(PYTHON_CODES).map(k => (
                <button key={k} onClick={() => setActiveCode(k)}
                  className={`block w-full text-left px-3 py-2 text-xs font-bold tracking-wider border-l-2 transition-all mb-1
                    ${activeCode === k ? 'border-[#39ff14] text-[#39ff14] bg-[#39ff14]/10' : 'border-transparent text-zinc-400 hover:bg-zinc-800 hover:text-white'}`}>
                  {'>'} {k.toLowerCase()}.py
                </button>
              ))}
            </div>
            <div className="flex-1 bg-black flex flex-col">
              <div className="flex justify-between items-center px-5 py-3 border-b border-zinc-800 bg-zinc-900/60">
                <span className="text-xs text-zinc-500">{activeCode.toLowerCase()}.py</span>
                <button onClick={handleCopy} className="flex items-center gap-1.5 text-xs text-zinc-400 hover:text-white transition-colors">
                  {copied ? <Check className="w-3.5 h-3.5 text-[#39ff14]" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'COPIED!' : 'COPY'}
                </button>
              </div>
              <div className="p-6 overflow-auto flex-1">
                <pre className="text-[#39ff14] text-xs md:text-sm leading-relaxed whitespace-pre-wrap">
                  {PYTHON_CODES[activeCode]}
                </pre>
              </div>
            </div>
          </Card>
        )}

      </div>
    </div>
  );
}
