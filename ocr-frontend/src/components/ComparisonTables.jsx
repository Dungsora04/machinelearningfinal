import React from 'react';

const TableColumn = ({ title, colorClass, data, borderColor }) => (
  <div className={`bg-slate-800 rounded-xl overflow-hidden border-t-2 ${borderColor} shadow-lg flex flex-col h-full`}>
    <div className="p-3 bg-slate-900/50 border-b border-slate-700 flex justify-between items-center">
      <h3 className={`font-bold ${colorClass} tracking-widest text-sm`}>{title}</h3>
      <span className="text-slate-500 text-xs font-mono">[{data.length} LINES]</span>
    </div>
    <div className="max-h-96 overflow-y-auto custom-scrollbar">
      <table className="w-full text-sm text-left border-collapse">
        <tbody className="divide-y divide-slate-700">
          {data.map((item, idx) => (
            <tr key={idx} className="hover:bg-slate-700/50 transition duration-150 group">
              <td className="p-3 font-mono text-slate-300 group-hover:text-white truncate max-w-[200px]">{item.text}</td>
              <td className={`p-3 text-right text-xs font-bold ${colorClass}`}>
                {(item.confidence * 100).toFixed(0)}%
              </td>
            </tr>
          ))}
          {data.length === 0 && (
            <tr><td colSpan="2" className="p-4 text-center text-slate-600 italic">NO DATA DETECTED</td></tr>
          )}
        </tbody>
      </table>
    </div>
  </div>
);

const ComparisonTables = ({ dataGRCNN, dataCRNN }) => {
  return (
    <div className="w-full max-w-6xl grid grid-cols-2 gap-6 pb-20">
      <TableColumn 
        title=">> GRCNN" 
        colorClass="text-cyan-400" 
        borderColor="border-cyan-500"
        data={dataGRCNN} 
      />
      <TableColumn 
        title=">> CRNN" 
        colorClass="text-fuchsia-400" 
        borderColor="border-fuchsia-500"
        data={dataCRNN} 
      />
    </div>
  );
};

export default ComparisonTables;