import React, { useState } from 'react';
import { Download, Loader2 } from 'lucide-react';
import { apiClient } from '../services/api';

interface ReportDownloadButtonProps {
  sessionId: string;
  disabled?: boolean;
}

export const ReportDownloadButton: React.FC<ReportDownloadButtonProps> = ({
  sessionId,
  disabled = false,
}) => {
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const handleDownload = async () => {
    if (!sessionId || disabled || downloading) return;
    setDownloading(true);
    setDownloadError(null);

    try {
      await apiClient.downloadSessionReport(sessionId);
    } catch (err: any) {
      console.error('Failed to download PDF report:', err);
      setDownloadError(err?.message || 'Failed to download PDF report.');
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="relative inline-block text-left">
      <button
        type="button"
        onClick={handleDownload}
        disabled={disabled || downloading}
        className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-lg bg-primary-600 hover:bg-primary-500 disabled:opacity-50 text-white text-xs font-semibold tracking-wide transition-colors cursor-pointer border border-primary-500/80 shadow-sm"
        title="Download session audit report (PDF)"
      >
        {downloading ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
        ) : (
          <Download className="w-3.5 h-3.5" />
        )}
        <span>{downloading ? 'Generating PDF...' : 'Download PDF Report'}</span>
      </button>

      {downloadError && (
        <div className="absolute top-full right-0 mt-2 w-64 p-2 bg-rose-500/20 border border-rose-500/40 rounded text-rose-300 text-[11px] z-50">
          {downloadError}
        </div>
      )}
    </div>
  );
};
