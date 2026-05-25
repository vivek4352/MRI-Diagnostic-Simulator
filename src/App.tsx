import { useState } from "react";
import { UploadZone } from "./components/UploadZone";
import { ProcessingScreen } from "./components/ProcessingScreen";
import { ResultsDashboard } from "./components/ResultsDashboard";
import { runInference, InferenceResult } from "./lib/InferenceEngine";

type AppState = "UPLOAD" | "PROCESSING" | "RESULTS";

function App() {
  const [appState, setAppState] = useState<AppState>("UPLOAD");
  const [selectedImage, setSelectedImage] = useState<File | null>(null);
  const [inferenceResult, setInferenceResult] = useState<InferenceResult | null>(null);

  const handleImageSelect = async (file: File) => {
    setSelectedImage(file);
    setAppState("PROCESSING");

    // Start inference (with a slight artificial delay for UX so they see the processing screen)
    setTimeout(async () => {
      try {
        const result = await runInference(file);
        setInferenceResult(result);
        setAppState("RESULTS");
      } catch (error) {
        console.error("Error running inference:", error);
        alert("An error occurred during analysis. Please try again.");
        setAppState("UPLOAD");
      }
    }, 2000);
  };

  const handleReset = () => {
    setSelectedImage(null);
    setInferenceResult(null);
    setAppState("UPLOAD");
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col font-sans">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between sticky top-0 z-10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-emerald-500 flex items-center justify-center text-white font-bold text-xl">
            +
          </div>
          <h1 className="text-xl font-bold text-slate-800 tracking-tight">Swasthya Sathi</h1>
        </div>
        <div className="text-sm font-medium text-slate-500 bg-slate-100 px-3 py-1 rounded-full">
          MRI Diagnostic Simulator
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col items-center justify-center p-6">
        {appState === "UPLOAD" && <UploadZone onImageSelect={handleImageSelect} />}
        {appState === "PROCESSING" && <ProcessingScreen />}
        {appState === "RESULTS" && selectedImage && inferenceResult && (
          <ResultsDashboard
            imageFile={selectedImage}
            result={inferenceResult}
            onReset={handleReset}
          />
        )}
      </main>

      {/* Global Disclaimer Footer */}
      <footer className="bg-slate-900 text-slate-400 py-6 px-4 text-center mt-auto border-t border-slate-800">
        <p className="max-w-3xl mx-auto text-sm leading-relaxed">
          <strong className="text-slate-300">Important Disclaimer:</strong> Swasthya Sathi is an academic prototype and simulator created for educational purposes. 
          It is <span className="text-rose-400">NOT a medical diagnostic tool</span>. The inference results are simulated or experimental and must never be used to make health or medical decisions. 
          Always consult a qualified healthcare professional for medical advice, diagnosis, and treatment.
        </p>
      </footer>
    </div>
  );
}

export default App;
