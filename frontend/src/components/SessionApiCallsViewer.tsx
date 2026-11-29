import React, { useState } from 'react';
import {
  Globe,
  AlertTriangle,
  CheckCircle2,
  Lock,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { SessionApiCallsResponse } from '../types';

interface SessionApiCallsViewerProps {
  apiData: SessionApiCallsResponse | null;
  loading: boolean;
  error: string | null;
}

export const SessionApiCallsViewer: React.FC<SessionApiCallsViewerProps> = ({
  apiData,
  loading,
  error,
}) => {
  const [isExpanded, setIsExpanded] = useState(true);

  if (loading) {
    return (
      <div className="p-5 rounded-xl glass-panel border border-border/80 text-slate-400 text-xs flex items-center space-x-2">
        <div className="w-4 h-4 border-2 border-primary-500 border-t-transparent rounded-full animate-spin" />
        <span>Loading session API telemetry &amp; burst analytics...</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center space-x-2">
        <AlertTriangle className="w-4 h-4 shrink-0" />
        <span>{error}</span>
      </div>
    );
  }

  if (!apiData) return null;

  const { total_calls, records, analysis } = apiData;

  return (
    <div className="rounded-xl glass-panel border border-border/80 overflow-hidden">
      {/* Header */}
      <div className="p-4 flex items-center justify-between border-b border-border/60">
        <div className="flex items-center space-x-2.5">
          <div className="w-8 h-8 rounded-lg bg-cyber-cyan/10 border border-cyber-cyan/20 flex items-center justify-center text-cyber-cyan">
            <Globe className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Session API Telemetry &amp; Burst Analysis
              </span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-primary-500/15 text-primary-300 border border-primary-500/30">
                {total_calls} Calls Recorded
              </span>
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Chronologically captured for both HUMAN and BOT sessions. Evaluates call cadence, route progression, and sub-100ms bursts.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setIsExpanded(!isExpanded)}
          className="p-1.5 rounded-lg bg-surface hover:bg-surface-elevated text-slate-400 hover:text-white transition-colors cursor-pointer border border-border/50"
          title={isExpanded ? 'Collapse section' : 'Expand section'}
        >
          {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>
      </div>

      {isExpanded && (
        <div className="p-4 space-y-4">
          {/* Top Metric Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs font-mono">
            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Call Rate</span>
              <span className="text-sm font-bold text-white mt-1 block">
                {analysis.call_rate_per_sec.toFixed(2)} <span className="text-[10px] text-slate-400 font-normal">req/s</span>
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Burst &lt; 250ms</span>
              <span className={`text-sm font-bold mt-1 block ${analysis.burst_count_250ms > 0 ? 'text-amber-400' : 'text-slate-200'}`}>
                {analysis.burst_count_250ms}
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Rapid &lt; 100ms</span>
              <span className={`text-sm font-bold mt-1 block ${analysis.rapid_burst_count_100ms > 0 ? 'text-rose-400' : 'text-slate-200'}`}>
                {analysis.rapid_burst_count_100ms}
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Min Interval</span>
              <span className="text-sm font-bold text-slate-200 mt-1 block">
                {analysis.min_interval_ms !== null && analysis.min_interval_ms !== undefined
                  ? `${analysis.min_interval_ms.toFixed(0)} ms`
                  : 'N/A'}
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Mean Dwell</span>
              <span className="text-sm font-bold text-slate-200 mt-1 block">
                {analysis.mean_interval_ms !== null && analysis.mean_interval_ms !== undefined
                  ? `${analysis.mean_interval_ms.toFixed(0)} ms`
                  : 'N/A'}
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Endpoints</span>
              <span className="text-sm font-bold text-cyber-cyan mt-1 block">
                {analysis.unique_endpoints_count}
              </span>
            </div>
          </div>

          {/* Privacy Safeguard Notice */}
          <div className="p-2.5 rounded-lg bg-surface/50 border border-border/40 text-[11px] text-slate-400 flex items-center space-x-2">
            <Lock className="w-3.5 h-3.5 text-cyber-emerald shrink-0" />
            <span>
              <strong>Zero-Payload Privacy Guarantee:</strong> CrossTrace persists parameter keys and JSON payload keys only. Actual query values, body contents, bearer tokens, and session cookies are never recorded.
            </span>
          </div>

          {/* Patterns Analysis Summary */}
          {(analysis.human_like_patterns.length > 0 || analysis.suspicious_patterns.length > 0) && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              {analysis.human_like_patterns.length > 0 && (
                <div className="p-3 rounded-lg bg-emerald-500/5 border border-emerald-500/20 space-y-1">
                  <div className="font-semibold text-emerald-400 flex items-center space-x-1.5">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    <span>Observed Human-Paced Patterns</span>
                  </div>
                  <ul className="space-y-0.5 text-[11px] text-slate-300">
                    {analysis.human_like_patterns.map((p, i) => (
                      <li key={i} className="flex items-start space-x-1.5">
                        <span className="text-emerald-400">•</span>
                        <span>{p}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {analysis.suspicious_patterns.length > 0 && (
                <div className="p-3 rounded-lg bg-rose-500/5 border border-rose-500/20 space-y-1">
                  <div className="font-semibold text-rose-400 flex items-center space-x-1.5">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    <span>Observed Automated Burst Anomalies</span>
                  </div>
                  <ul className="space-y-0.5 text-[11px] text-slate-300">
                    {analysis.suspicious_patterns.map((p, i) => (
                      <li key={i} className="flex items-start space-x-1.5">
                        <span className="text-rose-400">•</span>
                        <span>{p}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {/* Calls Table */}
          {records.length > 0 ? (
            <div className="border border-border/60 rounded-lg overflow-x-auto max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-surface/90 text-slate-400 text-[10px] uppercase tracking-wider sticky top-0 border-b border-border/60 z-10">
                  <tr>
                    <th className="py-2 px-3">#</th>
                    <th className="py-2 px-3">Method</th>
                    <th className="py-2 px-3">Endpoint Path</th>
                    <th className="py-2 px-3">Status</th>
                    <th className="py-2 px-3">Duration</th>
                    <th className="py-2 px-3">Param Keys</th>
                    <th className="py-2 px-3">Payload Keys</th>
                    <th className="py-2 px-3">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/40 text-slate-300">
                  {records.map((r) => {
                    const isSuccess = r.status_code >= 200 && r.status_code < 300;
                    const isError = r.status_code >= 400;

                    return (
                      <tr key={r.request_id || r.sequence_number} className="hover:bg-surface-elevated/40 transition-colors">
                        <td className="py-1.5 px-3 text-slate-500">{r.sequence_number}</td>
                        <td className="py-1.5 px-3">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                              r.http_method === 'GET'
                                ? 'bg-cyber-cyan/15 text-cyber-cyan'
                                : r.http_method === 'POST'
                                ? 'bg-purple-500/15 text-purple-300'
                                : 'bg-slate-500/15 text-slate-300'
                            }`}
                          >
                            {r.http_method}
                          </span>
                        </td>
                        <td className="py-1.5 px-3 font-semibold text-slate-200 max-w-[200px] truncate" title={r.endpoint}>
                          {r.endpoint}
                        </td>
                        <td className="py-1.5 px-3">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                              isSuccess
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : isError
                                ? 'bg-rose-500/15 text-rose-300'
                                : 'bg-amber-500/15 text-amber-300'
                            }`}
                          >
                            {r.status_code}
                          </span>
                        </td>
                        <td className="py-1.5 px-3 text-slate-300">{r.response_time_ms.toFixed(1)} ms</td>
                        <td className="py-1.5 px-3 text-slate-400">
                          {r.param_keys.length > 0 ? (
                            <div className="flex flex-wrap gap-1">
                              {r.param_keys.map((k) => (
                                <span key={k} className="px-1 py-0.2 rounded bg-surface border border-border/50 text-[9px] text-slate-300">
                                  {k}
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="text-slate-600">—</span>
                          )}
                        </td>
                        <td className="py-1.5 px-3 text-slate-400">
                          {r.payload_keys.length > 0 ? (
                            <div className="flex flex-wrap gap-1">
                              {r.payload_keys.map((k) => (
                                <span key={k} className="px-1 py-0.2 rounded bg-surface border border-border/50 text-[9px] text-purple-300">
                                  {k}
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="text-slate-600">—</span>
                          )}
                        </td>
                        <td className="py-1.5 px-3 text-slate-500 text-[10px] whitespace-nowrap">
                          {r.timestamp ? r.timestamp.split('T')[1]?.replace('Z', '') : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="p-4 rounded-lg bg-surface/50 border border-border/50 text-slate-500 text-xs text-center italic">
              No application API calls recorded for this session.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
