
import React from 'react';
import { WorkflowStep } from '../types';

interface StepProgressProps {
  currentStep: WorkflowStep;
}

const steps = [
  { id: WorkflowStep.INPUT, label: 'Target' },
  { id: WorkflowStep.SCRAPING, label: 'Research' },
  { id: WorkflowStep.ANALYSIS, label: 'Analysis' },
  { id: WorkflowStep.INGESTION, label: 'Ingestion' },
  { id: WorkflowStep.TRAINING, label: 'Training' },
  { id: WorkflowStep.VALIDATION, label: 'Validation' },
  { id: WorkflowStep.RESULT, label: 'Result' },
];

const StepProgress: React.FC<StepProgressProps> = ({ currentStep }) => {
  const currentIndex = steps.findIndex(s => s.id === currentStep);

  return (
    <div className="w-full mb-8">
      <div className="flex justify-between items-center relative">
        <div className="absolute top-1/2 left-0 w-full h-0.5 bg-zinc-800 -translate-y-1/2 z-0"></div>
        {steps.map((step, idx) => {
          const isActive = idx <= currentIndex;
          const isCurrent = step.id === currentStep;

          return (
            <div key={step.id} className="relative z-10 flex flex-col items-center">
              <div 
                className={`w-10 h-10 rounded-full flex items-center justify-center transition-all duration-500 border-2 ${
                  isCurrent 
                    ? 'bg-blue-600 border-blue-400 shadow-[0_0_15px_rgba(37,99,235,0.6)]' 
                    : isActive 
                      ? 'bg-zinc-900 border-emerald-500' 
                      : 'bg-zinc-900 border-zinc-700'
                }`}
              >
                {isActive && idx < currentIndex ? (
                   <svg className="w-5 h-5 text-emerald-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" />
                  </svg>
                ) : (
                  <span className={`text-sm font-bold ${isActive ? 'text-white' : 'text-zinc-500'}`}>{idx + 1}</span>
                )}
              </div>
              <span className={`absolute -bottom-7 text-[8px] uppercase tracking-widest font-black whitespace-nowrap ${
                isActive ? 'text-zinc-300' : 'text-zinc-600'
              }`}>
                {step.label}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default StepProgress;
