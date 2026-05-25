import { useRef, useState, useEffect } from "react";
import { Download, AlertTriangle, Info, CheckCircle, RotateCcw } from "lucide-react";
import jsPDF from "jspdf";
import html2canvas from "html2canvas";

import { InferenceResult } from "../lib/InferenceEngine";

interface ResultsDashboardProps {
  imageFile: File;
  result: InferenceResult;
  onReset: () => void;
}

export function ResultsDashboard({ imageFile, result, onReset }: ResultsDashboardProps) {
  const dashboardRef = useRef<HTMLDivElement>(null);
  const [imageUrl, setImageUrl] = useState<string>("");

  useEffect(() => {
    const url = URL.createObjectURL(imageFile);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [imageFile]);

  // Traffic Light Logic based on Class
  let statusColor = "";
  let icon = null;
  let title = "";
  let description = "";

  if (result.className === "No Tumor (Healthy)") {
    statusColor = "text-emerald-600 bg-emerald-50 border-emerald-200";
    icon = <CheckCircle className="w-8 h-8 text-emerald-500" />;
    title = "No Tumor Detected (Healthy)";
    description = `The AI model detected no tumor with ${(result.confidence * 100).toFixed(1)}% confidence. However, please consult a doctor if you feel unwell.`;
  } else if (result.className === "Pituitary Tumor" || result.className === "Meningioma Tumor") {
    statusColor = "text-amber-600 bg-amber-50 border-amber-200";
    icon = <Info className="w-8 h-8 text-amber-500" />;
    title = `Warning: ${result.className} Detected`;
    description = `The system detected signs of ${result.className} with ${(result.confidence * 100).toFixed(1)}% confidence. A professional review is strongly recommended.`;
  } else {
    // Glioma Tumor or unknown
    statusColor = "text-rose-600 bg-rose-50 border-rose-200";
    icon = <AlertTriangle className="w-8 h-8 text-rose-500" />;
    title = `High Risk: ${result.className} Detected`;
    description = `Urgent: The system detected signs of ${result.className} with ${(result.confidence * 100).toFixed(1)}% confidence. Please consult a doctor immediately.`;
  }

  const handleDownloadReport = async () => {
    if (!dashboardRef.current) return;
    try {
      const canvas = await html2canvas(dashboardRef.current, { scale: 2 });
      const imgData = canvas.toDataURL("image/png");
      const pdf = new jsPDF("p", "mm", "a4");
      const pdfWidth = pdf.internal.pageSize.getWidth();
      const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
      
      pdf.addImage(imgData, "PNG", 0, 0, pdfWidth, Math.min(pdfHeight, pdf.internal.pageSize.getHeight()));
      pdf.save("Swasthya-Sathi-Report.pdf");
    } catch (error) {
      console.error("Failed to generate PDF", error);
      alert("Failed to generate PDF report.");
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto mt-8 p-4">
      {/* Container to be captured for PDF */}
      <div ref={dashboardRef} className="bg-white rounded-2xl shadow-sm border border-slate-200 p-8 mb-6">
        
        {/* Header */}
        <div className="border-b border-slate-100 pb-6 mb-8 text-center">
          <h2 className="text-3xl font-bold text-slate-800">Swasthya Sathi Analysis Report</h2>
          <p className="text-slate-500 mt-2">Generated on {new Date().toLocaleDateString()}</p>
        </div>

        {/* Traffic Light Banner */}
        <div className={`rounded-xl p-6 mb-8 flex items-start gap-4 border ${statusColor}`}>
          <div className="mt-1">{icon}</div>
          <div>
            <h3 className="text-xl font-bold mb-1">{title}</h3>
            <p className="opacity-90 leading-relaxed">{description}</p>
          </div>
        </div>

        {/* Visual Proof */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-8">
          <div>
            <h4 className="text-lg font-semibold text-slate-700 mb-4">Original Scan</h4>
            <div className="bg-slate-100 rounded-xl overflow-hidden aspect-square flex items-center justify-center relative">
              {imageUrl && <img src={imageUrl} alt="Uploaded MRI" className="object-cover w-full h-full" />}
            </div>
          </div>
          <div>
            <h4 className="text-lg font-semibold text-slate-700 mb-4">AI Heatmap Focus</h4>
            <div className="bg-slate-100 rounded-xl overflow-hidden aspect-square flex items-center justify-center relative group">
              {imageUrl && (
                <>
                  <img src={imageUrl} alt="Uploaded MRI Base" className="object-cover w-full h-full absolute inset-0 z-0" />
                  {/* Mock Heatmap Overlay */}
                  <div 
                    className="absolute inset-0 z-10 opacity-60 mix-blend-multiply"
                    style={{
                      background: result.className !== "No Tumor (Healthy)" 
                        ? "radial-gradient(circle at 50% 50%, rgba(239, 68, 68, 0.8) 0%, rgba(245, 158, 11, 0.5) 30%, transparent 60%)" 
                        : "radial-gradient(circle at 50% 50%, rgba(16, 185, 129, 0.2) 0%, transparent 50%)"
                    }}
                  ></div>
                </>
              )}
            </div>
            <p className="text-xs text-slate-400 mt-2 text-center">Simulated overlay highlighting regions of interest.</p>
          </div>
        </div>

        {/* Probability Breakdown */}
        <div className="mb-8 bg-slate-50 border border-slate-100 rounded-xl p-6">
          <h4 className="text-lg font-semibold text-slate-700 mb-4">Probability Breakdown</h4>
          <div className="space-y-4">
            {Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).map(([className, probability]) => (
              <div key={className}>
                <div className="flex justify-between text-sm font-medium mb-1">
                  <span className="text-slate-700">{className}</span>
                  <span className="text-slate-600">{(probability * 100).toFixed(1)}%</span>
                </div>
                <div className="w-full bg-slate-200 rounded-full h-2">
                  <div 
                    className={`h-2 rounded-full ${className === "No Tumor (Healthy)" ? "bg-emerald-500" : "bg-rose-500"}`} 
                    style={{ width: `${Math.max(1, probability * 100)}%` }}
                  ></div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Next Steps */}
        <div className="bg-slate-50 rounded-xl p-6 border border-slate-100">
          <h4 className="text-lg font-semibold text-slate-700 mb-4">Recommended Next Steps</h4>
          <ul className="space-y-3">
            <li className="flex items-center gap-3 text-slate-600">
              <div className="w-6 h-6 rounded-full bg-slate-200 text-slate-600 flex items-center justify-center text-sm font-medium">1</div>
              Download and save this preliminary report.
            </li>
            <li className="flex items-center gap-3 text-slate-600">
              <div className="w-6 h-6 rounded-full bg-slate-200 text-slate-600 flex items-center justify-center text-sm font-medium">2</div>
              Schedule an appointment with a registered medical practitioner.
            </li>
            <li className="flex items-center gap-3 text-slate-600">
              <div className="w-6 h-6 rounded-full bg-slate-200 text-slate-600 flex items-center justify-center text-sm font-medium">3</div>
              Share this report and your original scan with your doctor.
            </li>
          </ul>
        </div>
      </div>

      {/* Action Buttons (Not included in PDF) */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
        <button
          onClick={onReset}
          className="flex items-center justify-center gap-2 px-6 py-3 rounded-lg font-medium text-slate-600 bg-white border border-slate-300 hover:bg-slate-50 transition-colors w-full sm:w-auto"
        >
          <RotateCcw size={18} />
          Analyze Another Scan
        </button>
        <button
          onClick={handleDownloadReport}
          className="flex items-center justify-center gap-2 px-6 py-3 rounded-lg font-medium text-white bg-slate-900 hover:bg-slate-800 transition-colors w-full sm:w-auto"
        >
          <Download size={18} />
          Download PDF Report
        </button>
      </div>
    </div>
  );
}
