import React, { useRef, useEffect, useState } from 'react';

const ImagePreview = ({ imageSrc, data, activeModel, setActiveModel, hasData }) => {
  const imageRef = useRef(null);
  const canvasRef = useRef(null);
  const [hoveredBox, setHoveredBox] = useState(null);
  const [showBoxes, setShowBoxes] = useState(false);

  // --- DRAWING LOGIC ---
  useEffect(() => {
    // 1. Safety Checks
    const img = imageRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas || !imageSrc) return;

    if (img.clientWidth === 0 || img.clientHeight === 0) return;

    canvas.width = img.clientWidth;
    canvas.height = img.clientHeight;

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!showBoxes || !data || data.length === 0) return;

    const scaleX = img.clientWidth / img.naturalWidth;
    const scaleY = img.clientHeight / img.naturalHeight;
    
    const baseColor = activeModel === 'grcnn' ? '#22d3ee' : '#e879f9';

    data.forEach((item, index) => {
      const [x, y, w, h] = item.box;
      
      const rectX = x * scaleX;
      const rectY = y * scaleY;
      const rectW = w * scaleX;
      const rectH = h * scaleY;

      // Glow effect
      ctx.shadowBlur = hoveredBox === index ? 15 : 0;
      ctx.shadowColor = baseColor;

      ctx.strokeStyle = hoveredBox === index ? '#FFFFFF' : baseColor;
      ctx.lineWidth = hoveredBox === index ? 3 : 2;
      ctx.strokeRect(rectX, rectY, rectW, rectH);

      // --- TEXT LABEL FIX ---
      if (hoveredBox === index) {
        ctx.shadowBlur = 0; 
        
        // 1. SET FONT FIRST (So we measure correctly)
        ctx.font = 'bold 14px monospace'; 
        
        // 2. MEASURE TEXT
        const textMetrics = ctx.measureText(item.text);
        const textWidth = textMetrics.width;
        const padding = 8; // Extra space on sides
        
        // 3. DRAW BACKGROUND (Width = Text + Padding * 2)
        ctx.fillStyle = baseColor;
        // Draw rect slightly higher (-26) to fit 14px font
        ctx.fillRect(rectX, rectY - 26, textWidth + (padding * 2), 26);
        
        // 4. DRAW TEXT
        ctx.fillStyle = '#000000';
        // Draw text with left padding
        ctx.fillText(item.text, rectX + padding, rectY - 8);
      }
    });
  }, [data, activeModel, hoveredBox, imageSrc, showBoxes]);

  // --- MOUSE LOGIC ---
  const handleMouseMove = (e) => {
    if (!showBoxes || !data || !imageRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;
    
    const scaleX = imageRef.current.clientWidth / imageRef.current.naturalWidth;
    const scaleY = imageRef.current.clientHeight / imageRef.current.naturalHeight;

    let found = null;
    data.forEach((item, index) => {
      const [x, y, w, h] = item.box;
      // Apply scale to hitbox check too!
      const rectX = x * scaleX;
      const rectY = y * scaleY;
      const rectW = w * scaleX;
      const rectH = h * scaleY;

      if (mouseX >= rectX && mouseX <= rectX + rectW &&
          mouseY >= rectY && mouseY <= rectY + rectH) {
        found = index;
      }
    });
    setHoveredBox(found);
  };

  if (!imageSrc) return null;

  return (
    <div className="w-full max-w-4xl bg-slate-800 border border-slate-700 p-1 rounded-xl shadow-2xl mb-8 relative group">
      {/* Header */}
      <div className="flex justify-between items-center mb-2 px-4 py-2 border-b border-slate-700 bg-slate-900/50 rounded-t-lg">
        <div className="flex items-center gap-4">
          <h3 className="font-bold text-cyan-500 tracking-wider text-sm">>> VISUAL FEED</h3>
          
          <label className="flex items-center cursor-pointer">
            <div className="relative">
              <input type="checkbox" className="sr-only" checked={showBoxes} onChange={() => setShowBoxes(!showBoxes)} />
              <div className={`block w-10 h-6 rounded-full transition border ${showBoxes ? 'bg-cyan-900 border-cyan-500' : 'bg-slate-700 border-slate-600'}`}></div>
              <div className={`dot absolute left-1 top-1 w-4 h-4 rounded-full transition transform ${showBoxes ? 'translate-x-4 bg-cyan-400 shadow-[0_0_10px_#22d3ee]' : 'bg-slate-400'}`}></div>
            </div>
            <div className="ml-3 text-xs font-bold text-slate-400">OVERLAY</div>
          </label>
        </div>

        {showBoxes && hasData && (
          <div className="flex gap-2">
            <button onClick={() => setActiveModel('grcnn')} className={`text-xs px-3 py-1 rounded border ${activeModel === 'grcnn' ? 'bg-cyan-500/20 border-cyan-500 text-cyan-400' : 'border-slate-600 text-slate-500'}`}>GRCNN</button>
            <button onClick={() => setActiveModel('crnn')} className={`text-xs px-3 py-1 rounded border ${activeModel === 'crnn' ? 'bg-fuchsia-500/20 border-fuchsia-500 text-fuchsia-400' : 'border-slate-600 text-slate-500'}`}>CRNN</button>
          </div>
        )}
      </div>

      {/* --- IMAGE CONTAINER (FIXED ALIGNMENT) --- */}
      {/* We use 'flex justify-center' on the outer box, but the inner 'relative' div is 'w-fit'. 
          This forces the canvas to sit exactly on top of the image pixels, no whitespace. */}
      <div className="bg-black/90 p-4 rounded-b-lg flex justify-center overflow-auto">
        <div className="relative w-fit h-fit shadow-2xl"> 
           <img 
             ref={imageRef} 
             src={imageSrc} 
             alt="Preview" 
             className="block max-h-[500px] w-auto"
             // Trigger redraw when image actually loads and takes up space
             onLoad={() => setShowBoxes(showBoxes)} 
           />
           <canvas 
             ref={canvasRef} 
             className="absolute inset-0 w-full h-full cursor-crosshair" 
             onMouseMove={handleMouseMove} 
             onMouseLeave={() => setHoveredBox(null)} 
           />
        </div>
      </div>

    </div>
  );
};

export default ImagePreview;