import React from 'react';

const TextResult = ({ data, activeModel, setActiveModel }) => {
  const text = data.map(item => item.text).join(' ');
  const borderColor = activeModel === 'grcnn' ? 'border-cyan-500' : 'border-fuchsia-500';
  const textColor = activeModel === 'grcnn' ? 'text-cyan-400' : 'text-fuchsia-400';

  return (
    <div className={`w-full max-w-4xl bg-slate-900 border-l-4 ${borderColor} rounded-r-xl shadow-lg mb-8 p-1`}>
      <div className="bg-slate-800/80 p-4 rounded-r-lg">
        <div className="flex justify-between items-center mb-3">
          <div className="flex items-center gap-4">
            <h3 className="text-sm font-bold text-slate-300">>> TEXT OUTPUT</h3>
            <div className="flex gap-1 text-xs">
               <button onClick={() => setActiveModel('grcnn')} className={`px-3 py-1 rounded transition ${activeModel === 'grcnn' ? 'bg-cyan-500 text-black font-bold' : 'text-slate-500 hover:text-cyan-400'}`}>GRCNN</button>
               <button onClick={() => setActiveModel('crnn')} className={`px-3 py-1 rounded transition ${activeModel === 'crnn' ? 'bg-fuchsia-500 text-black font-bold' : 'text-slate-500 hover:text-fuchsia-400'}`}>CRNN</button>
            </div>
          </div>
          <button onClick={() => navigator.clipboard.writeText(text)} className="text-xs font-bold text-slate-400 hover:text-white border border-slate-600 px-3 py-1 rounded hover:bg-slate-700 transition">
            COPY
          </button>
        </div>
        
        <textarea
          className={`w-full p-4 bg-black/50 border border-slate-700 rounded-lg font-mono text-sm h-32 focus:ring-1 focus:ring-cyan-500 outline-none resize-y ${textColor}`}
          readOnly
          value={text}
        />
      </div>
    </div>
  );
};

export default TextResult;