import React, { useState, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import axios from 'axios';

const UploadSection = ({ onFileSelect, imageFile, loading, runOCR, setVisualMode }) => {
  // State for the Test File Drawer
  const [showDrawer, setShowDrawer] = useState(false);
  const [testFiles, setTestFiles] = useState([]);

  // Fetch file list when opening drawer
  const toggleDrawer = async () => {
    if (!showDrawer) {
      try {
        const res = await axios.get('http://localhost:5000/test-files');
        setTestFiles(res.data);
      } catch (err) {
        console.error("Failed to load test files", err);
      }
    }
    setShowDrawer(!showDrawer);
  };

  // Load a specific file from the server and convert to a JS File object
  const loadTestFile = async (filename) => {
    try {
      const response = await fetch(`http://localhost:5000/test-images/${filename}`);
      const blob = await response.blob();
      const file = new File([blob], filename, { type: blob.type });
      
      // Update the parent state (just like drag-and-drop)
      onFileSelect(file);
      setShowDrawer(false);
    } catch (err) {
      console.error("Failed to load image", err);
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({ 
    onDrop: (files) => onFileSelect(files[0]) 
  });

  return (
    <div className="w-full max-w-4xl bg-slate-800/50 backdrop-blur-sm border border-slate-700 rounded-xl shadow-[0_0_20px_rgba(0,0,0,0.5)] p-6 mb-8 relative">
      
      {/* --- NEW: TEST FILE DRAWER (Absolute Positioned) --- */}
      {showDrawer && (
        <div className="absolute top-0 right-0 z-50 mt-16 mr-6 w-64 bg-slate-800 border border-slate-600 rounded-lg shadow-2xl overflow-hidden">
          <div className="bg-slate-900 p-2 border-b border-slate-700 flex justify-between items-center">
            <span className="text-xs font-bold text-cyan-400">TEST FOLDER</span>
            <button onClick={() => setShowDrawer(false)} className="text-slate-500 hover:text-white">✕</button>
          </div>
          <div className="max-h-48 overflow-y-auto custom-scrollbar p-1">
            {testFiles.length === 0 && <p className="text-slate-500 text-xs p-2">No files found in /test</p>}
            {testFiles.map(file => (
              <button
                key={file}
                onClick={() => loadTestFile(file)}
                className="w-full text-left text-sm text-slate-300 hover:bg-cyan-900/30 hover:text-cyan-400 p-2 rounded transition flex items-center gap-2"
              >
                📄 {file}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Drag & Drop Area */}
      <div 
        {...getRootProps()} 
        className={`border-2 border-dashed rounded-lg p-10 text-center cursor-pointer transition-all duration-300 relative
          ${isDragActive 
            ? 'border-cyan-400 bg-cyan-900/20 shadow-[inset_0_0_20px_rgba(34,211,238,0.2)]' 
            : 'border-slate-600 hover:border-cyan-500/50 hover:bg-slate-700/50'
          }`}
      >
        <input {...getInputProps()} />
        <p className="text-cyan-100 font-mono text-lg">
          {imageFile ? `>> FILE LOADED: ${imageFile.name}` : '>> CLICK TO UPLOAD [OR DRAG FILE HERE]'}
        </p>

        {/* --- NEW: QUICK LOAD BUTTON (Inside the drop zone) --- */}
        <button 
          onClick={(e) => { e.stopPropagation(); toggleDrawer(); }}
          className="absolute top-3 right-3 text-xs bg-slate-700 hover:bg-slate-600 text-slate-300 px-3 py-1 rounded border border-slate-500 flex items-center gap-1 z-10"
        >
          📂 Quick Load
        </button>
      </div>

      {/* Controls */}
      <div className="flex justify-between items-center mt-6">
        <div className="flex space-x-3">
          <button 
            onClick={() => { setVisualMode('grcnn'); runOCR('single', 'grcnn'); }} 
            disabled={!imageFile || loading}
            className="px-4 py-2 bg-slate-900 border border-cyan-500 text-cyan-400 rounded hover:bg-cyan-500 hover:text-black transition-all shadow-[0_0_10px_rgba(6,182,212,0.2)] disabled:opacity-30 disabled:cursor-not-allowed font-bold text-sm"
          >
            EXECUTE GRCNN
          </button>
          
          <button 
            onClick={() => { setVisualMode('crnn'); runOCR('single', 'crnn'); }} 
            disabled={!imageFile || loading}
            className="px-4 py-2 bg-slate-900 border border-fuchsia-500 text-fuchsia-400 rounded hover:bg-fuchsia-500 hover:text-black transition-all shadow-[0_0_10px_rgba(217,70,239,0.2)] disabled:opacity-30 disabled:cursor-not-allowed font-bold text-sm"
          >
            EXECUTE CRNN
          </button>
        </div>

        <button 
          onClick={() => runOCR('compare')}
          disabled={!imageFile || loading}
          className="px-6 py-2 bg-gradient-to-r from-emerald-500 to-teal-500 text-black rounded hover:shadow-[0_0_20px_rgba(16,185,129,0.6)] transform hover:scale-105 transition-all disabled:opacity-30 font-bold tracking-wider"
        >
          {loading ? 'PROCESSING...' : '⚡ RUN BOTH ⚡'}
        </button>
      </div>
    </div>
  );
};

export default UploadSection;