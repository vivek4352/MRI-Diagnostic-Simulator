
import { Cpu } from "lucide-react";

export function ProcessingScreen() {
  return (
    <div className="w-full max-w-2xl mx-auto mt-20 p-8 text-center flex flex-col items-center justify-center">
      <div className="relative mb-8">
        <div className="w-24 h-24 bg-blue-50 rounded-full flex items-center justify-center animate-pulse">
          <Cpu className="w-12 h-12 text-secondary animate-bounce" />
        </div>
        {/* Subtle scanning ring animation */}
        <div className="absolute inset-0 border-4 border-secondary/30 rounded-full animate-ping"></div>
      </div>
      
      <h2 className="text-2xl font-bold text-slate-800 mb-3">Analyzing Scan...</h2>
      <p className="text-slate-500 max-w-md">
        Processing on-device via Apple Neural Engine. Your data never leaves your device.
      </p>
      
      {/* Progress bar mock */}
      <div className="w-full max-w-xs bg-slate-200 rounded-full h-2 mt-8 overflow-hidden relative">
        <div className="bg-secondary h-2 rounded-full w-full animate-[progress_2s_ease-in-out_infinite]"></div>
      </div>
    </div>
  );
}
