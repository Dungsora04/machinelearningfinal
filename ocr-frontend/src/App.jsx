import React, { useState } from 'react';
import axios from 'axios';
import UploadSection from './components/UploadSection';
import ImagePreview from './components/ImagePreview';
import TextResult from './components/TextResult';
import ComparisonTables from './components/ComparisonTables';

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imageFile, setImageFile] = useState(null);
  const [loading, setLoading] = useState(false);
  
  const [ocrDataGRCNN, setOcrDataGRCNN] = useState([]);
  const [ocrDataCRNN, setOcrDataCRNN] = useState([]);
  const [activeVisual, setActiveVisual] = useState('grcnn'); 

  const handleFileSelect = (file) => {
    setImageFile(file);
    setSelectedImage(URL.createObjectURL(file));
    setOcrDataGRCNN([]);
    setOcrDataCRNN([]);
  };

  // --- FIXED FUNCTION ---
  // We added a second argument: specificModel
  const runOCR = async (mode, specificModel = null) => {
    if (!imageFile) return;
    setLoading(true);

    const formData = new FormData();
    formData.append('file', imageFile);
    const config = { headers: { 'Content-Type': 'multipart/form-data' } };

    // Determine which model to run. 
    // If specificModel is passed (e.g. 'crnn'), use it. 
    // Otherwise, fallback to whatever is currently active.
    const targetModel = specificModel || activeVisual;

    try {
      if (mode === 'single') {
        const endpoint = targetModel === 'grcnn' 
          ? 'http://localhost:5000/ocr/grcnn' 
          : 'http://localhost:5000/ocr/crnn';
        
        const res = await axios.post(endpoint, formData, config);
        
        // Save to the correct state based on what we actually ran
        if (targetModel === 'grcnn') setOcrDataGRCNN(res.data.data);
        else setOcrDataCRNN(res.data.data);
        
      } else {
        // Compare Mode runs both regardless
        const req1 = axios.post('http://localhost:5000/ocr/grcnn', formData, config);
        const req2 = axios.post('http://localhost:5000/ocr/crnn', formData, config);
        const [res1, res2] = await Promise.all([req1, req2]);
        
        setOcrDataGRCNN(res1.data.data);
        setOcrDataCRNN(res2.data.data);
        setActiveVisual('grcnn'); 
      }
    } catch (error) {
      console.error(error);
      alert("Error connecting to server.");
    } finally {
      setLoading(false);
    }
  };

  const hasData = ocrDataGRCNN.length > 0 || ocrDataCRNN.length > 0;

  return (
    <div className="min-h-screen bg-slate-900 text-gray-100 flex flex-col items-center p-8 font-mono selection:bg-cyan-500 selection:text-black">
      <h1 className="text-4xl font-black mb-10 text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-purple-500 drop-shadow-[0_0_10px_rgba(34,211,238,0.5)] tracking-tighter">
        OCR SYSTEM
      </h1>

      <UploadSection 
        onFileSelect={handleFileSelect} 
        imageFile={imageFile} 
        loading={loading} 
        runOCR={runOCR}
        setVisualMode={setActiveVisual}
      />

      <ImagePreview 
        imageSrc={selectedImage}
        data={activeVisual === 'grcnn' ? ocrDataGRCNN : ocrDataCRNN}
        activeModel={activeVisual}
        setActiveModel={setActiveVisual}
        hasData={hasData}
      />

      {hasData && (
        <TextResult 
          data={activeVisual === 'grcnn' ? ocrDataGRCNN : ocrDataCRNN}
          activeModel={activeVisual}
          setActiveModel={setActiveVisual}
        />
      )}

      {hasData && (
        <ComparisonTables 
          dataGRCNN={ocrDataGRCNN} 
          dataCRNN={ocrDataCRNN} 
        />
      )}
    </div>
  );
}

export default App;