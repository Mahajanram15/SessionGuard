import React, { useState } from 'react';
import { Download, FileText, FileCode, Loader2, ChevronDown } from 'lucide-react';
import { apiClient } from '../services/api';

interface ReportDownloadButtonProps {
  sessionId: string;
  disabled?: boolean;
}

export const ReportDownloadButton: React.FC<ReportDownloadButtonProps> = ({
  sessionId,
  disabled = false,
}) => {
  const [isOpen, setIsOpen] = useState(false);
  const [downloadingFormat, setDownloadingFormat] = useState<'json' | 'markdown' | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const handleDownload = async (format: 'json' | 'markdown') => {
    if (!sessionId || disabled || downloadingFormat) return;
    setDownloadingFormat(format);
    setDownloadError(null);
    setIsOpen(false);

    try {
      await apiClient.downloadSessionReport(sessionId, format);
    } catch (err: any) {
      console.error(`Failed to download ${format} report:`, err);
      setDownloadError(err?.message || `Failed to download ${format} report.`);
    } finally {
      setDownloadingFormat(null);
    }
  };

  return (
    <div className="relative inline-block text-left">
      <div className="flex items-center rounded-lg shadow-sm">
        <button
          type="button"
          onClick={() => handleDownload('markdown')}
          disabled={disabled || downloadingFormat !== null}
          className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-l-lg bg-primary-600 hover:bg-primary-500 disabled:opacity-50 text-white text-xs font-semibold tracking-wide transition-colors cursor-pointer border border-primary-500/80"
          title="Download comprehensive session audit report in Markdown format"
        >
          {downloadingFormat ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Download className="w-3.5 h-3.5" />
          )}
          <span>{downloadingFormat ? 'Generating...' : 'Download Report'}</span>
        </button>

        <button
          type="button"
          onClick={() => setIsOpen(!isOpen)}
          disabled={disabled || downloadingFormat !== null}
          className="inline-flex items-center px-2 py-1.5 rounded-r-lg bg-primary-700 hover:bg-primary-600 disabled:opacity-50 text-white text-xs transition-colors cursor-pointer border-t border-r border-b border-primary-500/80 border-l border-primary-600/50"
          title="Choose report format"
        >
          <ChevronDown className={`w-3.5 h-3.5 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
        </button>
      </div>

      {isOpen && (
        <div
          className="origin-top-right absolute right-0 mt-1.5 w-52 rounded-xl glass-panel border border-border shadow-2xl z-50 py-1.5 animate-in fade-in zoom-in-95 duration-100"
          onMouseLeave={() => setIsOpen(false)}
        >
          <button
            type="button"
            onClick={() => handleDownload('markdown')}
            className="w-full text-left px-3.5 py-2 text-xs text-slate-200 hover:bg-primary-500/15 flex items-center space-x-2.5 transition-colors cursor-pointer"
          >
            <FileText className="w-4 h-4 text-primary-400 shrink-0" />
            <div>
              <div className="font-semibold text-slate-100">Markdown (.md)</div>
              <div className="text-[10px] text-slate-400">Human-readable audit report</div>
            </div>
          </button>

          <button
            type="button"
            onClick={() => handleDownload('json')}
            className="w-full text-left px-3.5 py-2 text-xs text-slate-200 hover:bg-primary-500/15 flex items-center space-x-2.5 transition-colors cursor-pointer border-t border-border/40"
          >
            <FileCode className="w-4 h-4 text-cyber-cyan shrink-0" />
            <div>
              <div className="font-semibold text-slate-100">JSON (.json)</div>
              <div className="text-[10px] text-slate-400">Structured data &amp; full features</div>
            </div>
          </button>
        </div>
      )}

      {downloadError && (
        <div className="absolute top-full right-0 mt-2 w-64 p-2 bg-rose-500/20 border border-rose-500/40 rounded text-rose-300 text-[11px] z-50">
          {downloadError}
        </div>
      )}
    </div>
  );
};
