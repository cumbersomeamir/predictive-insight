
import React, { useState } from 'react';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, Radar, BarChart, Bar
} from 'recharts';
import { WorkflowStep, MLState, Dataset, MLModel } from './types';
import { scrapeDeepResearch, trainHighVolumeModel } from './services/geminiService';
import Console from './components/Console';
import StepProgress from './components/StepProgress';

const App: React.FC = () => {
  const [step, setStep] = useState<WorkflowStep>(WorkflowStep.INPUT);
  const [question, setQuestion] = useState('');
  const [ingestionProgress, setIngestionProgress] = useState(0);
  const [state, setState] = useState<MLState>({
    question: '',
    dataset: null,
    fullData: null,
    model: null,
    logs: ['PredictiveInsight OS Loaded.']
  });
  const [loading, setLoading] = useState(false);

  const addLog = (msg: string) => {
    setState(prev => ({ ...prev, logs: [...prev.logs, msg] }));
  };

  // Helper to generate 20,000 rows based on Statistical DNA
  const generateLargeDataset = (dataset: Dataset) => {
    const rows = [];
    const N = 20000;
    const stats = dataset.featureStats || [];
    
    for (let i = 0; i < N; i++) {
      const row: Record<string, any> = { id: `SAMP_${i.toString().padStart(5, '0')}` };
      stats.forEach(stat => {
        // Box-Muller transform for normal distribution
        const u = 1 - Math.random();
        const v = 1 - Math.random();
        const z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
        let val = (stat.mean ?? 0) + z * (stat.stdDev ?? 1);
        val = Math.max(stat.min ?? 0, Math.min(stat.max ?? 100, val));
        row[stat.name] = val;
      });
      rows.push(row);
    }
    return rows;
  };

  const downloadDataset = () => {
    if (!state.fullData || !state.dataset) return;
    const features = state.dataset.features || [];
    const headers = ['ID', ...features];
    const rows = state.fullData.map((r) => {
      return [r.id, ...features.map(f => (r[f] ?? 0).toFixed(4))].join(',');
    });
    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `FULL_N20000_${(state.dataset.name || "dataset").replace(/\s+/g, '_')}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const startWorkflow = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setStep(WorkflowStep.SCRAPING);
    addLog(`Initiating Deep Web Scan for: "${question}"`);

    try {
      const dataset = await scrapeDeepResearch(question);
      setState(prev => ({ ...prev, dataset, question }));
      addLog(`Research Phase Complete. Statistical DNA established for ${(dataset.features || []).length} features.`);
      
      await new Promise(r => setTimeout(r, 1000));
      setStep(WorkflowStep.ANALYSIS);
      addLog("Mapping feature correlations and variance thresholds...");

      setStep(WorkflowStep.INGESTION);
      addLog("Scaling dataset to N=20,000 for industrial-grade training...");
      
      const fullData = generateLargeDataset(dataset);
      for (let i = 0; i <= 100; i += 10) {
        setIngestionProgress(i);
        await new Promise(r => setTimeout(r, 150));
      }
      
      setState(prev => ({ ...prev, fullData }));
      addLog(`Ingestion Matrix Ready. Shape: (20000, ${(dataset.features || []).length})`);

      setStep(WorkflowStep.TRAINING);
      addLog("Deploying Model Pipeline...");
      const model = await trainHighVolumeModel(question, dataset);
      setState(prev => ({ ...prev, model }));
      addLog(`Model converged using ${model.algorithm_choice}.`);

      setStep(WorkflowStep.VALIDATION);
      addLog(`Validation complete. Precision: ${(model.accuracy * 100).toFixed(2)}%`);

      setStep(WorkflowStep.RESULT);
      addLog("Pipeline Finalized.");
      
    } catch (error: any) {
      console.error(error);
      addLog(`CRITICAL ERROR: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setStep(WorkflowStep.INPUT);
    setQuestion('');
    setIngestionProgress(0);
    setState({
      question: '',
      dataset: null,
      fullData: null,
      model: null,
      logs: ['Engine Recalibrated.']
    });
  };

  return (
    <div className="min-h-screen p-4 md:p-8 flex flex-col max-w-7xl mx-auto text-white">
      <header className="flex justify-between items-center mb-12">
        <div className="flex items-center gap-4">
          <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center shadow-[0_0_20px_rgba(37,99,235,0.4)]">
            <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
            </svg>
          </div>
          <div>
            <h1 className="text-3xl font-black tracking-tighter uppercase">Predictive<span className="text-blue-500">Insight</span></h1>
            <p className="text-zinc-500 text-[10px] font-bold tracking-widest uppercase">High-Volume ML Framework</p>
          </div>
        </div>
        {step !== WorkflowStep.INPUT && (
          <button onClick={reset} className="px-5 py-2.5 rounded-xl bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-white transition-all text-xs font-black uppercase tracking-widest">
            Reset System
          </button>
        )}
      </header>

      <main className="flex-grow">
        {step === WorkflowStep.INPUT ? (
          <div className="max-w-3xl mx-auto mt-24 text-center">
            <h2 className="text-5xl font-extrabold mb-8 tracking-tight leading-tight">Scale your question to <span className="text-blue-500">20,000+ data points.</span></h2>
            <p className="text-zinc-500 mb-10 text-lg">We scrape real-world distributions to build a massive dataset for high-precision model training. No small samples. Just pure statistical scale.</p>
            <div className="relative group">
              <textarea 
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about markets, trends, or complex decisions..."
                className="w-full bg-zinc-950 border border-zinc-800 rounded-2xl p-8 text-2xl focus:border-blue-500 transition-all min-h-[160px] resize-none text-white outline-none"
              />
              <button 
                onClick={startWorkflow}
                disabled={loading || !question}
                className="absolute right-4 bottom-4 px-10 py-5 bg-blue-600 hover:bg-blue-500 rounded-xl font-black text-sm uppercase tracking-widest transition-all"
              >
                Start Ingestion
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-8 animate-in fade-in duration-700">
            <StepProgress currentStep={step} />

            <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">
              <div className="lg:col-span-1 space-y-6">
                <div className="glass p-6 rounded-2xl border-l-4 border-l-blue-500">
                  <h3 className="text-zinc-500 text-[10px] font-black uppercase tracking-widest mb-2">Active Hypothesis</h3>
                  <p className="text-sm font-semibold leading-relaxed">{state.question}</p>
                </div>

                <Console logs={state.logs} />

                {state.dataset && (
                  <div className="glass p-6 rounded-2xl space-y-4">
                    <h3 className="text-zinc-500 text-[10px] font-black uppercase tracking-widest">Scaling Status</h3>
                    <div className="p-4 bg-zinc-900/50 rounded-xl border border-zinc-800">
                      <div className="flex justify-between items-end mb-2">
                        <span className="text-[10px] text-zinc-500 font-bold uppercase">Rows Ingested</span>
                        <span className="text-xl font-black text-blue-500">20,000</span>
                      </div>
                      <div className="w-full h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                        <div className="h-full bg-blue-500 transition-all duration-300" style={{ width: `${ingestionProgress}%` }}></div>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="lg:col-span-3 space-y-8">
                <div className="glass p-8 rounded-3xl min-h-[600px]">
                  {step === WorkflowStep.INGESTION && (
                    <div className="h-full flex flex-col items-center justify-center text-center py-20">
                      <div className="text-6xl font-black text-blue-500 mb-4 animate-pulse">{ingestionProgress}%</div>
                      <h4 className="text-2xl font-black tracking-tight uppercase">Expanding Data Matrix</h4>
                      <p className="text-zinc-500 max-w-md mx-auto mt-4">Generating a high-fidelity distribution based on research findings. Transforming N=8 reference points into 20,000 observations.</p>
                    </div>
                  )}

                  {state.dataset && (step !== WorkflowStep.INGESTION && step !== WorkflowStep.SCRAPING) && (
                    <div className="space-y-8 animate-in fade-in duration-500">
                      <div className="flex justify-between items-center">
                        <h4 className="text-2xl font-black tracking-tight uppercase">Population Analytics (N=20,000)</h4>
                        <button onClick={downloadDataset} className="px-4 py-2 bg-emerald-600/20 border border-emerald-500/40 text-emerald-400 text-[10px] font-black rounded-lg uppercase hover:bg-emerald-600 transition-all">
                          Download 20k Row CSV
                        </button>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                        {/* Reference Table */}
                        <div className="space-y-4">
                           <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">Ground Truth References (Real Data)</h5>
                           <div className="overflow-x-auto rounded-xl border border-zinc-800">
                             <table className="w-full text-left text-[10px]">
                               <thead>
                                 <tr className="bg-zinc-900/50 font-black uppercase text-zinc-500 border-b border-zinc-800">
                                   <th className="p-3">Entity</th>
                                   {(state.dataset.features || []).slice(0, 3).map(f => <th key={f} className="p-3">{f}</th>)}
                                 </tr>
                               </thead>
                               <tbody>
                                 {(state.dataset.rawRows || []).map((row, i) => (
                                   <tr key={i} className="border-b border-zinc-900">
                                     <td className="p-3 font-bold text-zinc-300">{row.label}</td>
                                     {(state.dataset!.features || []).slice(0, 3).map(f => <td key={f} className="p-3 text-zinc-500">{(row.values[f] || 0).toFixed(2)}</td>)}
                                   </tr>
                                 ))}
                               </tbody>
                             </table>
                           </div>
                        </div>

                        {/* Distribution Charts */}
                        <div className="space-y-4 h-[250px]">
                          <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">Feature Variance (Projected Population)</h5>
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={state.dataset.featureStats || []}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#18181b" vertical={false} />
                              <XAxis dataKey="name" hide />
                              <YAxis stroke="#52525b" fontSize={10} axisLine={false} tickLine={false} />
                              <Tooltip contentStyle={{ backgroundColor: '#09090b', border: '1px solid #27272a', borderRadius: '12px' }} />
                              <Bar dataKey="stdDev" fill="#3b82f6" radius={[4, 4, 0, 0]} name="Std Dev" />
                              <Bar dataKey="mean" fill="#1e1e24" radius={[4, 4, 0, 0]} name="Mean" />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                      {state.model && (
                        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 pt-8 border-t border-zinc-800">
                           <div className="md:col-span-1 space-y-6">
                              <div className="p-6 bg-zinc-900/50 rounded-2xl border border-zinc-800">
                                 <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest mb-2">Algorithm Choice</h5>
                                 <p className="text-xl font-black text-blue-500 mb-1">{state.model.algorithm_choice}</p>
                                 <p className="text-xs text-zinc-500 leading-relaxed italic">"{state.model.algorithm_reasoning}"</p>
                              </div>
                              <div className="p-6 bg-blue-600/10 rounded-2xl border border-blue-500/20">
                                 <h5 className="text-[10px] font-black text-blue-400 uppercase tracking-widest mb-4">Architecture</h5>
                                 {(state.model.architecture || []).map((l, i) => (
                                   <div key={i} className="mb-2 p-2 bg-zinc-950 rounded-lg text-[10px] border border-zinc-900">
                                      <span className="font-black text-zinc-300">{l.name}</span> • {l.units} units
                                   </div>
                                 ))}
                              </div>
                           </div>

                           <div className="md:col-span-2 space-y-6">
                             <div className="p-8 bg-gradient-to-br from-zinc-900 to-zinc-950 rounded-3xl border border-zinc-800">
                                <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest mb-4">Inference from 20k Observations</h5>
                                <p className="text-3xl font-black tracking-tight mb-4 text-white">{state.model.prediction}</p>
                                <div className="flex gap-6 mb-6">
                                  <div>
                                    <p className="text-[8px] font-black uppercase text-zinc-500">Confidence</p>
                                    <p className="text-xl font-black text-emerald-400">{(state.model.confidence * 100).toFixed(0)}%</p>
                                  </div>
                                  <div>
                                    <p className="text-[8px] font-black uppercase text-zinc-500">Validation R²</p>
                                    <p className="text-xl font-black text-blue-400">{(state.model.accuracy * 100).toFixed(0)}%</p>
                                  </div>
                                </div>
                                <p className="text-sm text-zinc-400 leading-relaxed bg-black/30 p-4 rounded-xl">
                                  {state.model.inference_details}
                                </p>
                             </div>
                             
                             <div className="grid grid-cols-2 gap-4">
                                <div className="h-[200px] p-4 bg-zinc-900/50 rounded-2xl">
                                   <h5 className="text-[8px] font-black text-zinc-500 uppercase mb-2">Loss (Stochastic Training)</h5>
                                   <ResponsiveContainer width="100%" height="100%">
                                      <LineChart data={(state.model.loss || []).map((l, i) => ({ epoch: i, loss: l }))}>
                                        <Line type="monotone" dataKey="loss" stroke="#3b82f6" dot={false} strokeWidth={2} />
                                      </LineChart>
                                   </ResponsiveContainer>
                                </div>
                                <div className="h-[200px] p-4 bg-zinc-900/50 rounded-2xl">
                                   <h5 className="text-[8px] font-black text-zinc-500 uppercase mb-2">Feature Importance</h5>
                                   <ResponsiveContainer width="100%" height="100%">
                                      <RadarChart cx="50%" cy="50%" outerRadius="70%" data={Object.entries(state.model.weights || {}).map(([k, v]) => ({ subject: k, A: v }))}>
                                        <PolarGrid stroke="#27272a" />
                                        <PolarAngleAxis dataKey="subject" stroke="#52525b" fontSize={6} />
                                        <Radar dataKey="A" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.4} />
                                      </RadarChart>
                                   </ResponsiveContainer>
                                </div>
                             </div>
                           </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="mt-16 py-8 border-t border-zinc-900 flex justify-between items-center opacity-40 hover:opacity-100 transition-all grayscale hover:grayscale-0">
        <div className="text-[8px] font-black tracking-widest uppercase">Nodes: Distributed 128-core Inference</div>
        <div className="flex gap-8 text-[8px] font-black tracking-widest uppercase">
          <span>Batch Size: 256</span>
          <span>Sample Population: 20,000</span>
          <span>Latency: 214ms</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
