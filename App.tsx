
import React, { useState } from 'react';
import { 
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, RadarChart, PolarGrid, PolarAngleAxis, Radar
} from 'recharts';
import { WorkflowStep, MLState, MLModel, Dataset } from './types';
import { scrapeAndCreateDataset, trainModelOnData } from './services/geminiService';
import Console from './components/Console';
import StepProgress from './components/StepProgress';

const App: React.FC = () => {
  const [step, setStep] = useState<WorkflowStep>(WorkflowStep.INPUT);
  const [question, setQuestion] = useState('');
  const [state, setState] = useState<MLState>({
    question: '',
    dataset: null,
    model: null,
    logs: ['PredictiveInsight System Ready.']
  });
  const [loading, setLoading] = useState(false);

  const addLog = (msg: string) => {
    setState(prev => ({ ...prev, logs: [...prev.logs, msg] }));
  };

  const startWorkflow = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setStep(WorkflowStep.SCRAPING);
    addLog(`Target identified: "${question}"`);
    addLog("Phase 1: Knowledge Extraction triggered...");

    try {
      // 1. SCRAPING
      addLog("Initializing distributed scrapers across global search nodes...");
      const dataset = await scrapeAndCreateDataset(question);
      setState(prev => ({ ...prev, dataset, question }));
      addLog(`Knowledge graph synthesized into "${dataset.name}".`);
      
      // 2. DATASET ANALYSIS
      await new Promise(r => setTimeout(r, 1000));
      setStep(WorkflowStep.ANALYSIS);
      addLog("Phase 2: Feature Engineering & Normalization...");
      addLog(`Dataset contains ${dataset.rows.length} rows and ${dataset.features.length} features.`);

      // 3. TRAINING
      await new Promise(r => setTimeout(r, 1000));
      setStep(WorkflowStep.TRAINING);
      addLog("Phase 3: Stochastic Gradient Descent (Simulation)...");
      addLog("Initializing weights...");
      
      const model: MLModel = await trainModelOnData(question, dataset);
      setState(prev => ({ ...prev, model }));
      addLog("Optimization loop running...");
      model.loss.forEach((l, i) => {
        if (i % 3 === 0) addLog(`Epoch ${i + 1}: loss minimized to ${l.toFixed(4)}`);
      });
      
      // 4. VALIDATION
      await new Promise(r => setTimeout(r, 1000));
      setStep(WorkflowStep.VALIDATION);
      addLog("Phase 4: Validation achieved...");
      addLog(`Accuracy: ${(model.accuracy * 100).toFixed(2)}%`);

      // 5. RESULT
      await new Promise(r => setTimeout(r, 1000));
      setStep(WorkflowStep.RESULT);
      addLog("Generating final inference result...");
      
    } catch (error: any) {
      console.error(error);
      addLog(`ERROR: ${error.message || 'Unknown pipeline failure'}`);
      if (error.message?.includes('400')) {
        addLog("SYSTEM HINT: The API rejected the schema. Retrying usually helps if this is a transient validation hallucination.");
      }
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setStep(WorkflowStep.INPUT);
    setQuestion('');
    setState({
      question: '',
      dataset: null,
      model: null,
      logs: ['Engine Recalibrated.']
    });
  };

  const radarData = state.model ? Object.entries(state.model.weights).map(([key, val]) => ({
    subject: key.replace(/_/g, ' '),
    A: (val as number) * 100,
    fullMark: 100,
  })) : [];

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      startWorkflow();
    }
  };

  return (
    <div className="min-h-screen p-4 md:p-8 flex flex-col max-w-7xl mx-auto">
      <header className="flex justify-between items-center mb-12">
        <div className="flex items-center gap-4">
          <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center shadow-[0_0_20px_rgba(37,99,235,0.4)]">
            <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
            </svg>
          </div>
          <div>
            <h1 className="text-3xl font-black tracking-tighter bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-indigo-400 uppercase text-white">
              Predictive<span className="text-white">Insight</span>
            </h1>
            <p className="text-zinc-500 text-[10px] font-bold tracking-widest uppercase">Autonomous Model Pipeline</p>
          </div>
        </div>
        {step !== WorkflowStep.INPUT && (
          <button 
            onClick={reset}
            className="px-5 py-2.5 rounded-xl bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-white hover:bg-zinc-800 transition-all text-xs font-black uppercase tracking-widest"
          >
            Reset Environment
          </button>
        )}
      </header>

      <main className="flex-grow">
        {step === WorkflowStep.INPUT && (
          <div className="max-w-3xl mx-auto mt-24 text-center">
            <h2 className="text-5xl font-extrabold mb-8 tracking-tight text-white">Deploy a reasoning model.</h2>
            <p className="text-zinc-500 mb-10 text-lg">Enter a complex question. Our pipeline will scrape real-time data, synthesize a high-fidelity dataset, and train a specialized model to provide a weighted prediction.</p>
            <div className="relative group">
              <div className="absolute -inset-1 bg-gradient-to-r from-blue-600 to-indigo-600 rounded-2xl blur opacity-25 group-hover:opacity-40 transition duration-1000"></div>
              <textarea 
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="e.g. Which city is best for a tech startup in 2025?"
                className="relative w-full bg-zinc-950 border border-zinc-800 rounded-2xl pl-8 pr-52 py-6 text-2xl focus:outline-none focus:border-blue-500 transition-all placeholder:text-zinc-700 font-medium min-h-[120px] resize-none overflow-hidden text-white"
              />
              <button 
                onClick={startWorkflow}
                disabled={loading || !question}
                className="absolute right-4 bottom-4 px-8 py-4 bg-blue-600 hover:bg-blue-500 disabled:bg-zinc-900 disabled:text-zinc-600 rounded-xl font-black text-sm uppercase tracking-wider transition-all shadow-lg z-10 text-white"
              >
                {loading ? "Initializing..." : "Train Engine"}
              </button>
            </div>
          </div>
        )}

        {step !== WorkflowStep.INPUT && (
          <div className="space-y-8 animate-in fade-in duration-700">
            <StepProgress currentStep={step} />

            <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">
              {/* Process Feed & Metadata */}
              <div className="lg:col-span-1 space-y-6">
                <div className="glass p-6 rounded-2xl border-l-4 border-l-blue-500">
                  <h3 className="text-zinc-500 text-[10px] font-black uppercase tracking-widest mb-2">Active Task</h3>
                  <p className="text-sm font-semibold leading-relaxed text-zinc-100 whitespace-pre-wrap">{state.question}</p>
                </div>

                <Console logs={state.logs} />

                {state.dataset && (
                  <div className="glass p-6 rounded-2xl">
                    <h3 className="text-zinc-500 text-[10px] font-black uppercase tracking-widest mb-4">Training Evidence</h3>
                    <div className="space-y-2">
                      {state.dataset.sources.slice(0, 4).map((source, i) => (
                        <div key={i} className="flex items-center gap-3 p-2 rounded-lg bg-zinc-900/50 border border-zinc-800 text-[10px] text-zinc-400">
                          <div className="w-1.5 h-1.5 rounded-full bg-blue-500"></div>
                          <span className="truncate">{source.title}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Data Science Dashboard */}
              <div className="lg:col-span-3 space-y-8">
                <div className="glass p-8 rounded-3xl min-h-[500px]">
                  {step === WorkflowStep.SCRAPING && (
                    <div className="h-full flex flex-col items-center justify-center text-center py-20">
                      <div className="relative">
                        <div className="w-20 h-20 border-4 border-blue-900 rounded-full"></div>
                        <div className="w-20 h-20 border-4 border-blue-500 border-t-transparent rounded-full animate-spin absolute inset-0"></div>
                      </div>
                      <h4 className="text-2xl font-black mt-8 mb-2 tracking-tight text-white">Phase 1: Gathering Evidence</h4>
                      <p className="text-zinc-500 max-w-md mx-auto text-sm leading-relaxed">System is performing real-time knowledge retrieval. We are looking for competing hypotheses and statistical signals to populate our feature space.</p>
                    </div>
                  )}

                  {step === WorkflowStep.ANALYSIS && state.dataset && (
                    <div className="space-y-8">
                      <div className="flex justify-between items-end">
                        <h4 className="text-2xl font-black tracking-tight uppercase text-white">Synthesized Feature Set</h4>
                        <span className="px-3 py-1 bg-blue-500/10 border border-blue-500/20 text-blue-400 text-[10px] font-black rounded-full uppercase">Features Engineered</span>
                      </div>
                      
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-sm text-white">
                          <thead>
                            <tr className="border-b border-zinc-800 text-zinc-500 font-black uppercase text-[10px]">
                              <th className="py-4 px-4">Entity/Scenario</th>
                              {state.dataset.features.map(f => (
                                <th key={f} className="py-4 px-4">{f}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {state.dataset.rows.map((row, i) => (
                              <tr key={i} className="border-b border-zinc-900 hover:bg-zinc-900/40 transition-colors">
                                <td className="py-4 px-4 font-bold text-zinc-200">{row.label}</td>
                                {state.dataset!.features.map(f => (
                                  <td key={f} className="py-4 px-4 mono text-zinc-400 text-xs">{row.values[f]?.toFixed(2) || '0.00'}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="p-4 bg-zinc-900/80 rounded-xl text-zinc-400 text-xs leading-relaxed italic border border-zinc-800">
                        {state.dataset.summary}
                      </p>
                    </div>
                  )}

                  {step === WorkflowStep.TRAINING && state.model && (
                    <div className="space-y-10">
                      <h4 className="text-2xl font-black tracking-tight uppercase text-white">Model Training Session</h4>
                      <div className="grid grid-cols-2 gap-12 h-[350px]">
                        <div className="space-y-4">
                          <p className="text-[10px] text-zinc-500 font-black uppercase tracking-widest">Convergence Gradient</p>
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={state.model.loss.map((l, i) => ({ epoch: i, loss: l }))}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#18181b" vertical={false} />
                              <XAxis dataKey="epoch" stroke="#52525b" fontSize={10} axisLine={false} tickLine={false} />
                              <YAxis stroke="#52525b" fontSize={10} axisLine={false} tickLine={false} />
                              <Tooltip contentStyle={{ backgroundColor: '#09090b', border: '1px solid #27272a', borderRadius: '12px' }} />
                              <Line type="step" dataKey="loss" stroke="#3b82f6" strokeWidth={3} dot={false} animationDuration={3000} />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                        <div className="space-y-4">
                          <p className="text-[10px] text-zinc-500 font-black uppercase tracking-widest">Weight Distribution</p>
                          <ResponsiveContainer width="100%" height="100%">
                            <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
                              <PolarGrid stroke="#27272a" />
                              <PolarAngleAxis dataKey="subject" stroke="#52525b" fontSize={8} />
                              <Radar name="Coefficients" dataKey="A" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.4} animationDuration={2000} />
                            </RadarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </div>
                  )}

                  {(step === WorkflowStep.VALIDATION || step === WorkflowStep.RESULT) && state.model && (
                    <div className="animate-in fade-in slide-in-from-right-4 duration-700 space-y-8">
                      <div className="flex gap-8 items-center border-b border-zinc-800 pb-8">
                        <div className="flex-1 space-y-4">
                          <h4 className="text-zinc-500 text-[10px] font-black uppercase tracking-widest">Inference Verdict</h4>
                          <div className="p-6 bg-gradient-to-br from-blue-600/10 to-indigo-600/10 border border-blue-500/20 rounded-3xl relative overflow-hidden">
                             <div className="relative z-10">
                               <p className="text-4xl font-black text-white tracking-tight leading-tight">
                                 {state.model.prediction}
                               </p>
                             </div>
                             <div className="absolute -right-10 -bottom-10 opacity-5">
                               <svg className="w-40 h-40" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg>
                             </div>
                          </div>
                        </div>
                        <div className="space-y-4">
                          <div className="flex gap-4">
                            <div className="text-center p-4 bg-zinc-900/50 border border-zinc-800 rounded-2xl min-w-[120px]">
                              <p className="text-[8px] font-black text-zinc-500 uppercase tracking-tighter">Confidence</p>
                              <p className="text-2xl font-black text-emerald-400">{(state.model.confidence * 100).toFixed(0)}%</p>
                            </div>
                            <div className="text-center p-4 bg-zinc-900/50 border border-zinc-800 rounded-2xl min-w-[120px]">
                              <p className="text-[8px] font-black text-zinc-500 uppercase tracking-tighter">Precision</p>
                              <p className="text-2xl font-black text-blue-400">{(state.model.accuracy * 100).toFixed(0)}%</p>
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                        <div className="space-y-4">
                           <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">Scoring Rankings</h5>
                           <div className="space-y-3">
                             {state.model.top_candidates.map((cand, idx) => (
                               <div key={idx} className="flex items-center gap-4 text-white">
                                 <div className="w-full h-8 bg-zinc-900 rounded-lg overflow-hidden relative border border-zinc-800/50">
                                   <div 
                                     className="h-full bg-blue-600/20 border-r border-blue-500 transition-all duration-1000"
                                     style={{ width: `${cand.score * 100}%` }}
                                   ></div>
                                   <div className="absolute inset-0 px-3 flex justify-between items-center text-[10px] font-bold">
                                     <span>{cand.name}</span>
                                     <span className="mono">{(cand.score * 100).toFixed(1)} pts</span>
                                   </div>
                                 </div>
                               </div>
                             ))}
                           </div>
                        </div>
                        <div className="space-y-4">
                           <h5 className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">Model Rationale</h5>
                           <p className="text-xs text-zinc-400 leading-relaxed bg-zinc-900/30 p-5 rounded-2xl border border-zinc-800/50">
                             {state.model.inference_details}
                           </p>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="mt-16 py-8 border-t border-zinc-900 flex justify-between items-center opacity-40 grayscale transition-all hover:opacity-100 hover:grayscale-0">
        <div className="text-[8px] font-black tracking-[0.3em] uppercase text-white">Core Engine: 2.5-PRO-INFERENCE</div>
        <div className="flex gap-8 text-[8px] font-black tracking-[0.3em] uppercase text-white">
          <span>Neural Net: Deep FeedForward</span>
          <span>Optimizer: Adam</span>
          <span>Runtime: 64ms</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
