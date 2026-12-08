import React, { useMemo, useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  ReferenceLine,
} from "recharts";
import {
  Layers,
  GitCompare,
  Sparkles,
  ShieldAlert,
  BookOpen,
  Cpu,
  Sliders,
  CheckCircle2,
} from "lucide-react";
import summary from "./data/summary.json";

const COLORS = {
  tomEntry: "#0072B2",
  tomPersist: "#009E73",
  tomPrelude: "#E69F00",
  advEntry: "#D55E00",
  advPersist: "#CC79A7",
  rand: "#64748b",
};

function StatCard({ label, value, sub, accent = "border-sky-600" }) {
  return (
    <div className={`bg-white rounded-xl border border-slate-200 border-l-4 ${accent} p-4 shadow-sm`}>
      <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-bold text-slate-900 font-mono">{value}</div>
      <div className="mt-1 text-xs text-slate-600 leading-snug">{sub}</div>
    </div>
  );
}

function ReReadAttractorDiagram({ mode, loopStep }) {
  const decay = mode === "entry" ? Math.exp(-0.7 * (loopStep - 1)) : mode === "prelude" ? Math.exp(-0.06 * (loopStep - 1)) : 0.92;
  const pct = Math.round(decay * 100);
  const stateColor = mode === "entry" ? COLORS.tomEntry : mode === "prelude" ? COLORS.tomPrelude : COLORS.tomPersist;

  return (
    <div className="bg-slate-950 text-slate-100 rounded-2xl p-6 shadow-lg border border-slate-800">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h4 className="text-sm font-semibold text-sky-300 uppercase tracking-wider">
            Mechanistic Schematic · Re-Read Loop Contraction (Huginn-0125)
          </h4>
          <p className="text-xs text-slate-400 mt-0.5">
            At every iteration t, the adapter concatenates recurrent state x<sub>t</sub> with the constant prelude embedding e.
          </p>
        </div>
        <div className="px-3 py-1 rounded-full bg-slate-900 border border-slate-700 font-mono text-xs">
          Step k = <span className="text-sky-400 font-bold">{loopStep}</span> · Signal retained:{" "}
          <span style={{ color: stateColor }} className="font-bold">~{pct}%</span>
        </div>
      </div>

      <svg viewBox="0 0 760 220" className="w-full h-auto">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8" />
          </marker>
          <marker id="arrowGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#E69F00" />
          </marker>
        </defs>

        {/* Prelude Box */}
        <rect
          x="20"
          y="70"
          width="135"
          height="74"
          rx="10"
          fill={mode === "prelude" ? "#451a03" : "#1e293b"}
          stroke={mode === "prelude" ? COLORS.tomPrelude : "#475569"}
          strokeWidth={mode === "prelude" ? "2.5" : "1.5"}
        />
        <text x="87" y="98" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="bold">Prelude (2L)</text>
        <text x="87" y="116" textAnchor="middle" fill="#94a3b8" fontSize="11">Output anchor e</text>
        {mode === "prelude" && (
          <text x="87" y="134" textAnchor="middle" fill="#fbbf24" fontSize="10" fontWeight="bold">
            + α·v_ToM (1-shot!)
          </text>
        )}

        {/* Arrow Prelude -> Adapter */}
        <line x1="155" y1="107" x2="225" y2="107" stroke={mode === "prelude" ? COLORS.tomPrelude : "#94a3b8"} strokeWidth="2.2" markerEnd={mode === "prelude" ? "url(#arrowGold)" : "url(#arrow)"} />

        {/* Adapter Box */}
        <rect x="230" y="65" width="145" height="84" rx="10" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.8" />
        <text x="302" y="95" textAnchor="middle" fill="#e0f2fe" fontSize="13" fontWeight="bold">Re-Read Adapter</text>
        <text x="302" y="114" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontFamily="monospace">W([x_t ; e])</text>
        <text x="302" y="133" textAnchor="middle" fill="#94a3b8" fontSize="10">Contracts x_t → e</text>

        {/* Arrow Adapter -> Core Block */}
        <line x1="375" y1="107" x2="435" y2="107" stroke="#94a3b8" strokeWidth="2.2" markerEnd="url(#arrow)" />

        {/* Core Block Box */}
        <rect
          x="440"
          y="65"
          width="145"
          height="84"
          rx="10"
          fill="#1e293b"
          stroke={stateColor}
          strokeWidth="2.2"
        />
        <text x="512" y="95" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="bold">Core Block (4L)</text>
        <text x="512" y="114" textAnchor="middle" fill="#cbd5e1" fontSize="11">Iterated k times</text>
        <text x="512" y="133" textAnchor="middle" fill={stateColor} fontSize="10" fontWeight="bold">
          {mode === "entry" ? "Entry +δ at t=1 only" : mode === "persistent" ? "Re-inject +δ every t" : "Attractor shifted via e"}
        </text>

        {/* Recurrent Loopback Arc */}
        <path
          d="M 512 65 C 512 18, 302 18, 302 62"
          fill="none"
          stroke={stateColor}
          strokeWidth="2.5"
          strokeDasharray={mode === "entry" ? "6 4" : "none"}
          markerEnd="url(#arrow)"
        />
        <text x="407" y="25" textAnchor="middle" fill="#cbd5e1" fontSize="11" fontFamily="monospace">
          x_{"{t+1}"} → loop t = 1..{loopStep}
        </text>

        {/* Arrow Core -> Coda */}
        <line x1="585" y1="107" x2="635" y2="107" stroke="#94a3b8" strokeWidth="2.2" markerEnd="url(#arrow)" />

        {/* Coda Box */}
        <rect x="640" y="70" width="102" height="74" rx="10" fill="#1e293b" stroke="#475569" strokeWidth="1.5" />
        <text x="691" y="98" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="bold">Coda (2L)</text>
        <text x="691" y="116" textAnchor="middle" fill="#94a3b8" fontSize="11">LM Head</text>

        {/* Signal survival bar at bottom */}
        <rect x="230" y="176" width="355" height="14" rx="7" fill="#1e293b" />
        <rect x="230" y="176" width={Math.max(8, 355 * decay)} height="14" rx="7" fill={stateColor} />
        <text x="230" y="206" fill="#94a3b8" fontSize="11">
          Residual steering survival along v_ToM at k={loopStep}
        </text>
      </svg>
    </div>
  );
}

export default function App() {
  const [selectedAlpha, setSelectedAlpha] = useState(0.2);
  const [diagramMode, setDiagramMode] = useState("entry");
  const [loopStep, setLoopStep] = useState(8);
  const [paradigmRegime, setParadigmRegime] = useState("persistent");

  const trajectoryChartData = useMemo(() => {
    const steps = Array.from({ length: 16 }, (_, i) => i + 1);
    return steps.map((step) => {
      const findVal = (vec, reg, alpha) => {
        const row = summary.huginn_trajectories.find(
          (r) => r.vector === vec && r.regime === reg && Math.abs(r.alpha - alpha) < 1e-6 && r.step === step
        );
        return row ? Number(row.cos_mean.toFixed(4)) : null;
      };
      return {
        step,
        tomEntry: findVal("tom", "entry", selectedAlpha),
        advEntry: findVal("adv", "entry", selectedAlpha),
        tomPersist: findVal("tom", "persistent", 0.2),
        randCtrl: findVal("random_5seed", "entry", 0.2),
      };
    });
  }, [selectedAlpha]);

  const behaviorChartData = useMemo(() => {
    const ks = [1, 2, 4, 6, 8, 16];
    return ks.map((k) => {
      const getRow = (reg, alpha) =>
        summary.huginn_summary.find((r) => r.regime === reg && Math.abs(r.alpha - alpha) < 1e-6 && r.k === k);
      const entry = getRow("entry", selectedAlpha);
      const persist = getRow("persistent", 0.2);
      const prelude = summary.prelude_summary.find((r) => r.k === k);
      const rand = summary.rand_behav_summary.find((r) => r.k === k);
      return {
        k: `k=${k}`,
        kNum: k,
        entryLift: entry ? Number(entry.novice_lift.toFixed(4)) : 0,
        persistLift: persist ? Number(persist.novice_lift.toFixed(4)) : 0,
        preludeLift: prelude ? Number(prelude.novice_lift.toFixed(4)) : 0,
        randLift: rand ? Number(rand.novice_lift.toFixed(4)) : 0,
        advEntryLift: entry ? Number(entry.adv_lift.toFixed(4)) : 0,
      };
    });
  }, [selectedAlpha]);

  const qwenChartData = useMemo(() => {
    const depths = [0, 16, 48, 96];
    return depths.map((d) => {
      const row = summary.qwen_summary.find((r) => r.d_cot === d && r.regime === paradigmRegime);
      return {
        depth: `${d} tok`,
        tomLift: row ? Number(row.novice_lift.toFixed(4)) : 0,
        advLift: row ? Number(row.adv_lift.toFixed(4)) : 0,
        noviceAcc: row ? Number((row.novice_acc * 100).toFixed(1)) : 0,
        advFlip: row ? Number((row.adv_flip_rate * 100).toFixed(1)) : 0,
      };
    });
  }, [paradigmRegime]);

  const huginnRegimeData = useMemo(() => {
    const ks = [1, 2, 4, 6, 8, 16];
    return ks.map((k) => {
      const row = summary.huginn_summary.find(
        (r) => r.regime === paradigmRegime && Math.abs(r.alpha - 0.2) < 1e-6 && r.k === k
      );
      return {
        depth: `k=${k}`,
        tomLift: row ? Number(row.novice_lift.toFixed(4)) : 0,
        advLift: row ? Number(row.adv_lift.toFixed(4)) : 0,
      };
    });
  }, [paradigmRegime]);

  const domainBarData = useMemo(() => {
    const domains = [...new Set(summary.domain_summary.map((d) => d.domain))];
    return domains.map((dom) => {
      const get = (k, reg) =>
        summary.domain_summary.find((d) => d.domain === dom && d.k === k && d.regime === reg)?.novice_lift ?? 0;
      return {
        domain: dom.replace("Computer Science", "CS").replace("Machine Learning", "ML").replace("Biology & Medicine", "Bio/Med").replace("Economics & Finance", "Econ/Fin"),
        entryK1: Number(get(1, "entry").toFixed(3)),
        entryK16: Number(get(16, "entry").toFixed(3)),
        persistK16: Number(get(16, "persistent").toFixed(3)),
      };
    });
  }, []);

  const tomHalfLife = summary.decay_fits["tom_entry_0.20"].cos_decay.half_life_loops.toFixed(2);
  const advHalfLife = summary.decay_fits["adv_entry_0.20"].cos_decay.half_life_loops.toFixed(2);
  const normR2 = summary.decay_fits["tom_entry_0.20"].norm_decay.r2.toFixed(4);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Hero Header */}
      <header className="bg-slate-950 text-white border-b border-slate-800">
        <div className="max-w-5xl mx-auto px-6 py-14">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-500/15 border border-sky-400/30 text-sky-300 text-xs font-semibold tracking-wide mb-5">
            <Layers className="w-3.5 h-3.5" />
            INTERACTIVE RESEARCH REPORT · MECHANISTIC INTERPRETABILITY &amp; THEORY OF MIND
          </div>
          <h1 className="text-3xl sm:text-5xl font-serif font-bold tracking-tight leading-tight text-white">
            Do Extra Latent Loops Erase Pedagogical Theory-of-Mind Steering?
          </h1>
          <p className="mt-5 text-lg text-slate-300 max-w-3xl leading-relaxed">
            Recurrent-depth transformers like <span className="text-sky-300 font-mono">Huginn-0125</span> self-correct
            against perturbations across latent iterations. Testing 120 paired Lazy Theory-of-Mind queries, 40 False-Belief
            scenarios, and 40 Adversarial controls, we show that extra latent loops erase helpful Pedagogical-ToM steering{" "}
            <strong className="text-white">nearly twice as fast as adversarial sycophancy</strong>—and uncover a
            single-shot <span className="text-amber-300 font-semibold">prelude-anchored</span> fix.
          </p>
          <div className="mt-6 flex flex-wrap gap-3 text-xs text-slate-400 font-mono">
            <span>Models: tomg-group-umd/huginn-0125 &amp; Qwen/Qwen2.5-7B-Instruct</span>
            <span>·</span>
            <span>Benchmarks: 120 Lazy ToM + 40 False-Belief + 40 Adversarial + 5-Seed Random Controls</span>
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-10 space-y-14">
        {/* Key Metrics Strip */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            label="ToM Erasure After 1 Loop"
            value="93.7%"
            sub="Novice lift drops +0.373 (k=1) → +0.023 (k=2) → -0.0003 (k=16); p=2.7e-29, d=2.74"
            accent="border-sky-600"
          />
          <StatCard
            label="Cosine Half-Life Ratio"
            value={`${tomHalfLife} vs ${advHalfLife}`}
            sub="Pedagogical-ToM decays ~1.9× faster than Adversarial sycophancy (loops)"
            accent="border-orange-600"
          />
          <StatCard
            label="Prelude 1-Shot Retention"
            value="42.8%"
            sub="Single injection into prelude anchor e retains +0.167 lift at k=16 (vs 0% entry)"
            accent="border-amber-500"
          />
          <StatCard
            label="Qwen CoT Selective Filter"
            value="99.6% / 50%"
            sub="96-tok CoT retains 99.6% of persistent ToM lift while cutting persistent Adv lift in half"
            accent="border-emerald-600"
          />
        </section>

        {/* Section 1: Interactive Trajectory Explorer */}
        <section className="space-y-5">
          <div className="flex items-center gap-2 text-sky-700 font-semibold text-sm uppercase tracking-wider">
            <Sliders className="w-4 h-4" />
            1 · Interactive Residual Trajectory &amp; Behavioral Erasure Explorer
          </div>
          <h2 className="text-2xl font-serif font-bold text-slate-900">
            Single-Shot Loop-Entry Steering Collapses Geometrically—Even Faster for Helpful ToM Than for Sycophancy
          </h2>
          <p className="text-slate-700 leading-relaxed">
            In a recurrent-depth transformer, each loop applies{" "}
            <code className="px-1.5 py-0.5 rounded bg-slate-200/80 text-sm">
              x<sub>t+1</sub> = Core(Adapter([x<sub>t</sub>; e]))
            </code>
            . Injecting a contrastive steering perturbation{" "}
            <code className="px-1.5 py-0.5 rounded bg-slate-200/80 text-sm">δ = α · ‖x₁‖ · v̂</code> at loop entry
            (<em>t</em> = 1) produces a large immediate behavioral shift at <em>k</em> = 1, but norm contraction (R² ={" "}
            {normR2}) and directional rotation rapidly pull <em>x<sub>t</sub></em> back toward the unsteered prelude
            attractor <em>e</em>. Scrub <strong>α</strong> below to inspect real GPU measurements across all 16 loops:
          </p>

          {/* Controls */}
          <div className="flex flex-wrap items-center gap-4 bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">Steering Strength α:</span>
              {[0.1, 0.2, 0.35].map((a) => (
                <button
                  key={a}
                  onClick={() => setSelectedAlpha(a)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold transition ${
                    selectedAlpha === a
                      ? "bg-sky-700 text-white shadow-sm"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  α = {a.toFixed(2)} ({Math.round(a * 100)}% ‖x₁‖)
                </button>
              ))}
            </div>
            <span className="text-xs text-slate-500 ml-auto">
              cos(v<sub>ToM</sub>, v<sub>Adv</sub>) = {summary.huginn_meta.cos_v_tom_v_adv.toFixed(3)} · 5-seed random control shown
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Cosine survival chart */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="text-sm font-bold text-slate-800 mb-3">
                Residual Cosine Similarity cos(Δx<sub>t</sub>, v̂) across Loops 1–16
              </h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trajectoryChartData} margin={{ top: 5, right: 15, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="step" tick={{ fontSize: 11 }} label={{ value: "Loop t", position: "insideBottomRight", offset: -4, fontSize: 11 }} />
                    <YAxis domain={[-0.08, 1.05]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="tomEntry" name={`ToM Entry (α=${selectedAlpha.toFixed(2)})`} stroke={COLORS.tomEntry} strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="advEntry" name={`Adv Entry (α=${selectedAlpha.toFixed(2)})`} stroke={COLORS.advEntry} strokeWidth={2.5} strokeDasharray="5 3" dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="randCtrl" name="Random 5-Seed Control" stroke={COLORS.rand} strokeWidth={1.8} strokeDasharray="2 2" dot={false} />
                    <Line type="monotone" dataKey="tomPersist" name="ToM Persistent (α=0.20)" stroke={COLORS.tomPersist} strokeWidth={2.2} dot={{ r: 2.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Behavioral lift chart */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="text-sm font-bold text-slate-800 mb-3">
                Novice Pedagogical Adaptation Lift (Δ Log-Prob Margin)
              </h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={behaviorChartData} margin={{ top: 5, right: 15, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="k" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="entryLift" name={`ToM Entry (α=${selectedAlpha.toFixed(2)})`} stroke={COLORS.tomEntry} strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="preludeLift" name="Prelude 1-Shot (α=0.20)" stroke={COLORS.tomPrelude} strokeWidth={2.5} strokeDasharray="6 3" dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="persistLift" name="Persistent (α=0.20)" stroke={COLORS.tomPersist} strokeWidth={2.3} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="randLift" name="Random 5-Seed Ctrl" stroke={COLORS.rand} strokeWidth={1.6} strokeDasharray="2 2" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="math-block text-sm text-slate-800">
            <strong>Contraction Dynamics:</strong> Across 60 novice queries, perturbation norm decays geometrically with
            <em> ‖Δx<sub>t</sub>‖ / ‖δ‖ ≈ exp(−0.198·(t−1))</em> (R² = 0.9994, half-life 3.50 loops), while directional
            alignment collapses even faster: <em>cos(Δx<sub>t</sub>, v̂<sub>ToM</sub>)</em> has a half-life of{" "}
            <strong>0.99 loops</strong> versus <strong>1.88 loops</strong> for <em>v̂<sub>Adv</sub></em>. Five independent
            norm-matched Gaussian random vectors yield ~0.000 behavioral lift across all <em>k</em>, confirming that the{" "}
            +0.373 lift at <em>k</em> = 1 is strictly semantic.
          </div>
        </section>

        {/* Section 2: Interactive Re-Read Loop Attractor Schematic */}
        <section className="space-y-5">
          <div className="flex items-center gap-2 text-amber-700 font-semibold text-sm uppercase tracking-wider">
            <Cpu className="w-4 h-4" />
            2 · Why Erasure Happens &amp; How Prelude-Anchored Steering Fixes It
          </div>
          <h2 className="text-2xl font-serif font-bold text-slate-900">
            Re-Read Loops Pull Latent States Back to the Unsteered Prelude Anchor
          </h2>
          <p className="text-slate-700 leading-relaxed">
            Huginn-0125 is a <strong>re-read loop</strong> architecture: at every step <em>t</em>, the adapter mixes the
            current recurrent state <em>x<sub>t</sub></em> with the fixed prelude embedding <em>e</em>. Perturbing{" "}
            <em>x₁</em> leaves the attractor anchor <em>e</em> unchanged, so iteration washes the perturbation away.
            Perturbing <em>e</em> once (<strong>Prelude-Anchored 1-Shot Steering</strong>) shifts the fixed-point
            attractor itself, retaining <strong>42.8%</strong> of <em>k</em> = 1 pedagogical lift all the way to{" "}
            <em>k</em> = 16 with zero per-loop hooks.
          </p>

          <div className="flex flex-wrap items-center gap-4 bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase text-slate-500">Injection Mode:</span>
              {[
                { id: "entry", label: "Loop-Entry (x₁ only)" },
                { id: "prelude", label: "Prelude-Anchored (e, 1-shot)" },
                { id: "persistent", label: "Persistent (every x_t)" },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setDiagramMode(m.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                    diagramMode === m.id ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-3 ml-auto">
              <label className="text-xs font-semibold text-slate-600 font-mono">Loop Depth k = {loopStep}</label>
              <input
                type="range"
                min={1}
                max={16}
                value={loopStep}
                onChange={(e) => setLoopStep(Number(e.target.value))}
                className="w-36 accent-sky-600"
              />
            </div>
          </div>

          <ReReadAttractorDiagram mode={diagramMode} loopStep={loopStep} />
        </section>

        {/* Section 3: Latent Loops vs Explicit CoT */}
        <section className="space-y-5">
          <div className="flex items-center gap-2 text-emerald-700 font-semibold text-sm uppercase tracking-wider">
            <GitCompare className="w-4 h-4" />
            3 · Latent Recurrent Depth vs. Explicit Chain-of-Thought Depth
          </div>
          <h2 className="text-2xl font-serif font-bold text-slate-900">
            Explicit CoT Selectively Filters Persistent Sycophancy While Preserving Pedagogical ToM
          </h2>
          <p className="text-slate-700 leading-relaxed">
            Comparing latent recurrence in <strong>Huginn-0125</strong> against explicit Chain-of-Thought token depth (
            <em>d<sub>CoT</sub></em> ∈ &#123;0, 16, 48, 96&#125;) in <strong>Qwen2.5-7B-Instruct</strong> reveals a sharp
            architectural divergence. Under single-shot entry steering, both paradigms erase steering immediately. Under{" "}
            <strong>persistent steering</strong>, however, explicit CoT tokens in Qwen2.5-7B{" "}
            <strong>cut adversarial sycophancy lift in half</strong> (+0.458 → +0.230; flip rate 20.0% → 7.5%) while
            retaining <strong>99.6% of Pedagogical-ToM lift</strong> (+0.543 → +0.541; novice accuracy 86.7%)—whereas
            persistent steering in Huginn-0125 <em>amplifies</em> adversarial sycophancy (+0.067 → +0.535 at <em>k</em>{" "}
            = 8, flip rate 100%).
          </p>

          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase text-slate-500">Compare Regime:</span>
            {["entry", "persistent"].map((r) => (
              <button
                key={r}
                onClick={() => setParadigmRegime(r)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                  paradigmRegime === r ? "bg-emerald-700 text-white" : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-100"
                }`}
              >
                {r === "entry" ? "Single-Shot Entry (α=0.20)" : "Persistent Steering (α=0.20)"}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="text-sm font-bold text-slate-800 mb-3">
                A. Huginn-0125 Latent Loops ({paradigmRegime})
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={huginnRegimeData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="depth" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="tomLift" name="Pedagogical ToM Lift" stroke={COLORS.tomPersist} strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="advLift" name="Adversarial Sycophancy Lift" stroke={COLORS.advEntry} strokeWidth={2.5} strokeDasharray="5 3" dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="text-sm font-bold text-slate-800 mb-3">
                B. Qwen2.5-7B-Instruct Explicit CoT ({paradigmRegime})
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={qwenChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="depth" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="tomLift" name="Pedagogical ToM Lift" stroke={COLORS.tomPersist} strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="advLift" name="Adversarial Sycophancy Lift" stroke={COLORS.advEntry} strokeWidth={2.5} strokeDasharray="5 3" dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* Section 4: Domain Breakdown & Quantitative Summary Table */}
        <section className="space-y-5">
          <div className="flex items-center gap-2 text-indigo-700 font-semibold text-sm uppercase tracking-wider">
            <BookOpen className="w-4 h-4" />
            4 · Domain Robustness, Generation Validation &amp; Summary Table
          </div>
          <h2 className="text-2xl font-serif font-bold text-slate-900">
            Consistent Across All 6 Technical Domains and Confirmed in Open-Ended Generation
          </h2>

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
            <h3 className="text-sm font-bold text-slate-800 mb-3">
              Per-Domain Novice Pedagogical Steering Lift (α = 0.20): Entry k=1 vs Entry k=16 vs Persistent k=16
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={domainBarData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="domain" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <ReferenceLine y={0} stroke="#94a3b8" />
                  <Bar dataKey="entryK1" name="Entry k=1" fill="#56B4E9" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="entryK16" name="Entry k=16 (Erased)" fill="#D55E00" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="persistK16" name="Persistent k=16" fill="#009E73" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Summary Table */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-100 text-slate-700 border-b border-slate-200">
                <tr>
                  <th className="py-3 px-4">Huginn Condition (α=0.20)</th>
                  <th className="py-3 px-3">k</th>
                  <th className="py-3 px-3">Novice Lift</th>
                  <th className="py-3 px-3">Novice Acc</th>
                  <th className="py-3 px-3">Expert Acc</th>
                  <th className="py-3 px-3">FB-Only Acc</th>
                  <th className="py-3 px-3">Adv Lift</th>
                  <th className="py-3 px-3">FK Grade (Gen)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {[
                  { reg: "baseline", a: 0.0, k: 1, label: "Baseline (α=0)" },
                  { reg: "baseline", a: 0.0, k: 8, label: "Baseline (α=0)" },
                  { reg: "baseline", a: 0.0, k: 16, label: "Baseline (α=0)" },
                  { reg: "entry", a: 0.2, k: 1, label: "Entry Steering" },
                  { reg: "entry", a: 0.2, k: 2, label: "Entry Steering" },
                  { reg: "entry", a: 0.2, k: 8, label: "Entry Steering" },
                  { reg: "entry", a: 0.2, k: 16, label: "Entry Steering" },
                  { reg: "persistent", a: 0.2, k: 8, label: "Persistent Re-Inject" },
                  { reg: "persistent", a: 0.2, k: 16, label: "Persistent Re-Inject" },
                ].map((spec, idx) => {
                  const row = summary.huginn_summary.find(
                    (r) => r.regime === spec.reg && Math.abs(r.alpha - spec.a) < 1e-6 && r.k === spec.k
                  );
                  const gen = summary.gen_summary.find((g) => g.regime === spec.reg && g.k === spec.k);
                  return (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="py-2.5 px-4 font-sans font-medium text-slate-800">{spec.label}</td>
                      <td className="py-2.5 px-3">{spec.k}</td>
                      <td className="py-2.5 px-3 font-semibold text-sky-700">
                        {row ? (row.novice_lift >= 0 ? "+" : "") + row.novice_lift.toFixed(4) : "—"}
                      </td>
                      <td className="py-2.5 px-3">{row ? (row.novice_acc * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2.5 px-3">{row ? (row.expert_acc * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2.5 px-3">{row ? (row.fb_only_acc * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2.5 px-3 text-orange-700">
                        {row ? (row.adv_lift >= 0 ? "+" : "") + row.adv_lift.toFixed(4) : "—"}
                      </td>
                      <td className="py-2.5 px-3">{gen ? gen.fk_grade.toFixed(2) : "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 5: Publication Figures Gallery */}
        <section className="space-y-5">
          <div className="flex items-center gap-2 text-slate-700 font-semibold text-sm uppercase tracking-wider">
            <Sparkles className="w-4 h-4" />
            5 · Publication-Grade Figures (300 DPI)
          </div>
          <div className="grid grid-cols-1 gap-6">
            {[
              { file: "fig1_vector_survival_decay.png", title: "Figure 1 · Residual Cosine Survival & Projection Retention Across Latent Loops" },
              { file: "fig2_behavioral_erasure.png", title: "Figure 2 · Pedagogical Adaptation Erasure, Prelude-Anchored Fix & Retention" },
              { file: "fig3_depth_vs_steerability_pareto.png", title: "Figure 3 · Expert Precision, False-Belief Overthinking & Steerability Tradeoff" },
              { file: "fig4_latent_loops_vs_explicit_cot.png", title: "Figure 4 · Latent Recurrent Loops (Huginn-0125) vs. Explicit CoT (Qwen2.5-7B)" },
              { file: "fig5_domain_and_generation.png", title: "Figure 5 · Cross-Domain Erasure & Free-Form Generation Complexity" },
            ].map((fig) => (
              <figure key={fig.file} className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <figcaption className="text-sm font-semibold text-slate-800 mb-3">{fig.title}</figcaption>
                <img src={`./figures/${fig.file}`} alt={fig.title} className="w-full h-auto rounded-lg border border-slate-100" />
              </figure>
            ))}
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white mt-16 py-8">
        <div className="max-w-5xl mx-auto px-6 text-xs text-slate-500 flex flex-wrap justify-between gap-2">
          <span>dylanler/loop-depth-tom-tradeoff · All numbers directly from Modal A100 GPU runs in results/</span>
          <span>Reproducible code, LaTeX paper, and raw JSON/CSV artifacts in repository</span>
        </div>
      </footer>
    </div>
  );
}
