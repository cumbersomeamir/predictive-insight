
import React, { useEffect, useRef } from 'react';

interface ConsoleProps {
  logs: string[];
}

const Console: React.FC<ConsoleProps> = ({ logs }) => {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  return (
    <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-4 h-48 overflow-y-auto mono text-xs leading-relaxed">
      <div className="flex items-center gap-2 mb-2 border-b border-zinc-800 pb-2">
        <div className="w-3 h-3 rounded-full bg-red-500/20 border border-red-500/50"></div>
        <div className="w-3 h-3 rounded-full bg-yellow-500/20 border border-yellow-500/50"></div>
        <div className="w-3 h-3 rounded-full bg-green-500/20 border border-green-500/50"></div>
        <span className="text-zinc-500 ml-2 font-bold uppercase tracking-widest">Process Output</span>
      </div>
      {logs.map((log, i) => (
        <div key={i} className="mb-1">
          <span className="text-emerald-500 mr-2">[{new Date().toLocaleTimeString()}]</span>
          <span className={log.startsWith('ERROR') ? 'text-red-400' : 'text-zinc-300'}>
            {log}
          </span>
        </div>
      ))}
      <div ref={endRef} />
    </div>
  );
};

export default Console;
