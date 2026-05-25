import React, { useState, useRef, useEffect } from "react";
import { UploadCloud, Image as ImageIcon } from "lucide-react";

// Dynamic imports are done inside useEffect for Tauri compatibility

interface UploadZoneProps {
  onImageSelect: (file: File) => void;
}

export function UploadZone({ onImageSelect }: UploadZoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let unlistenDrop: (() => void) | undefined;
    let unlistenHover: (() => void) | undefined;
    let unlistenCancel: (() => void) | undefined;

    const setupTauriEvents = async () => {
      try {
        const core = await import("@tauri-apps/api/core");
        const event = await import("@tauri-apps/api/event");
        const { listen } = event;
        const { convertFileSrc } = core;

        unlistenDrop = await listen("tauri://drop", async (e: any) => {
          setIsDragging(false);
          const paths = e.payload.paths || e.payload; // v1/v2 compatibility
          if (Array.isArray(paths) && paths.length > 0) {
            const filePath = paths[0];
            try {
              const assetUrl = convertFileSrc(filePath);
              const response = await fetch(assetUrl);
              const blob = await response.blob();
              // Infer type
              let type = blob.type;
              if (!type) {
                 if (filePath.toLowerCase().endsWith('.png')) type = 'image/png';
                 else if (filePath.toLowerCase().endsWith('.jpg') || filePath.toLowerCase().endsWith('.jpeg')) type = 'image/jpeg';
              }
              const file = new File([blob], filePath.split(/[/\\]/).pop() || 'image.jpg', { type });
              if (type === "image/jpeg" || type === "image/png") {
                onImageSelect(file);
              } else {
                alert("Please upload a valid .jpg or .png image.");
              }
            } catch (error) {
              console.error("Failed to load dropped file via Tauri:", error);
            }
          }
        });

        unlistenHover = await listen("tauri://drag-enter", () => {
          setIsDragging(true);
        });

        unlistenCancel = await listen("tauri://drag-leave", () => {
          setIsDragging(false);
        });
        // also listen to old event names
        await listen("tauri://drag-drop", () => setIsDragging(false));
      } catch (err) {
        // Not running in Tauri environment or API missing, gracefully ignore
      }
    };

    setupTauriEvents();

    return () => {
      if (unlistenDrop) unlistenDrop();
      if (unlistenHover) unlistenHover();
      if (unlistenCancel) unlistenCancel();
    };
  }, [onImageSelect]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files);
    }
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(e.target.files);
    }
  };

  const handleFiles = (files: FileList) => {
    const file = files[0];
    // Validate that the file is an image (jpeg or png)
    if (file.type === "image/jpeg" || file.type === "image/png") {
      onImageSelect(file);
    } else {
      alert("Please upload a valid .jpg or .png image.");
    }
  };

  return (
    <div className="w-full max-w-2xl mx-auto mt-12 p-6">
      <div className="text-center mb-8">
        <h2 className="text-3xl font-bold text-slate-800 mb-2">Upload MRI Scan</h2>
        <p className="text-slate-500">Please upload a standard T1/T2 weighted MRI scan in .jpg or .png format.</p>
      </div>

      <div
        className={`relative border-2 border-dashed rounded-2xl p-12 transition-all duration-200 ease-in-out cursor-pointer flex flex-col items-center justify-center bg-white shadow-sm hover:shadow-md
          ${isDragging ? "border-primary bg-emerald-50" : "border-slate-300 hover:border-slate-400"}
        `}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileInput}
          accept="image/jpeg, image/png"
          className="hidden"
        />

        <div className={`p-4 rounded-full mb-4 ${isDragging ? "bg-emerald-100 text-primary" : "bg-slate-100 text-slate-500"}`}>
          {isDragging ? <UploadCloud size={48} /> : <ImageIcon size={48} />}
        </div>
        
        <h3 className="text-xl font-semibold text-slate-700 mb-2">
          {isDragging ? "Drop your image here" : "Drag & drop an image"}
        </h3>
        <p className="text-sm text-slate-400">or click to browse your files</p>
      </div>
    </div>
  );
}
