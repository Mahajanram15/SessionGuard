import React, { useState, useCallback, useRef, useMemo } from 'react';
import {
  AlertTriangle,
  Search,
  Cpu,
  BarChart2,
  Sparkles,
  Info,
  Loader2,
  HelpCircle,
  RefreshCw,
  Clock,
  Shield,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import {
  DashboardStats,
  HealthResponse,
  RiskResponse,
  ExplanationResponse,
  Phase1BenchmarkResponse,
  SessionFeaturesResponse,
  SessionApiCallsResponse,
  FlaggedSessionSummary,
} from '../types';
import { apiClient } from '../services/api';
import { Phase1BenchmarkPanel } from '../components/Phase1BenchmarkPanel';
import { ReportDownloadButton } from '../components/ReportDownloadButton';
import { MultiSignalExplanationPanel } from '../components/MultiSignalExplanationPanel';
import { SessionApiCallsViewer } from '../components/SessionApiCallsViewer';
import { BehavioralFeaturesViewer } from '../components/BehavioralFeaturesViewer';

interface DashboardShellProps {
  stats: DashboardStats | null;
  health?: HealthResponse | null;
  loading: boolean;
  currentSessionId?: string | null;
}

const PAGE_SIZE = 10;

export const DashboardShell: React.FC<DashboardShellProps> = ({
  stats,
  loading: _loading,
  currentSessionId: _currentSessionId,
}) => {
  // Initial page load: no session is selected by default
  const [inspectSessionId, setInspectSessionId] = useState<string>('');
  const [searchInput, setSearchInput] = useState<string>('');
  const [inspectLoading, setInspectLoading] = useState<boolean>(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [riskData, setRiskData] = useState<RiskResponse | null>(null);
  const [explanationData, setExplanationData] = useState<ExplanationResponse | null>(null);
  const [currentPage, setCurrentPage] = useState<number>(1);

  // Phase 1 live telemetry benchmark diagnostic state
  const [benchmarkData, setBenchmarkData] = useState<Phase1BenchmarkResponse | null>(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState<boolean>(false);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);
  const activeBenchmarkSessionRef = useRef<string>('');
  const activeInspectSessionRef = useRef<string>('');

  // Multi-signal behavioral evidence and 76 features state
  const [sessionFeatures, setSessionFeatures] = useState<SessionFeaturesResponse | null>(null);
  const [featuresLoading, setFeaturesLoading] = useState<boolean>(false);
  const [featuresError, setFeaturesError] = useState<string | null>(null);

  const [sessionApiCalls, setSessionApiCalls] = useState<SessionApiCallsResponse | null>(null);
  const [apiCallsLoading, setApiCallsLoading] = useState<boolean>(false);
  const [apiCallsError, setApiCallsError] = useState<string | null>(null);
  const activeEvidenceSessionRef = useRef<string>('');

  const fetchEvidence = useCallback(async (sessionId: string) => {
    const sId = sessionId.trim();
    if (!sId) return;
    activeEvidenceSessionRef.current = sId;
    setFeaturesLoading(true);
    setFeaturesError(null);
    setApiCallsLoading(true);
    setApiCallsError(null);

    // Fetch features
    apiClient.getSessionFeatures(sId)
      .then((data) => {
        if (activeEvidenceSessionRef.current === sId) {
          setSessionFeatures(data);
        }
      })
      .catch((err) => {
        if (activeEvidenceSessionRef.current === sId) {
          console.error('Session features fetch failed:', err);
          setFeaturesError(err?.message || 'Failed to retrieve session features.');
          setSessionFeatures(null);
        }
      })
      .finally(() => {
        if (activeEvidenceSessionRef.current === sId) {
          setFeaturesLoading(false);
        }
      });

    // Fetch API calls
    apiClient.getSessionApiCalls(sId)
      .then((data) => {
        if (activeEvidenceSessionRef.current === sId) {
          setSessionApiCalls(data);
        }
      })
      .catch((err) => {
        if (activeEvidenceSessionRef.current === sId) {
          console.error('Session API calls fetch failed:', err);
          setApiCallsError(err?.message || 'Failed to retrieve session API telemetry.');
          setSessionApiCalls(null);
        }
      })
      .finally(() => {
        if (activeEvidenceSessionRef.current === sId) {
          setApiCallsLoading(false);
        }
      });
  }, []);

  const fetchBenchmark = useCallback(async (sessionId: string) => {
    const sId = sessionId.trim();
    if (!sId) return;
    activeBenchmarkSessionRef.current = sId;
    setBenchmarkLoading(true);
    setBenchmarkError(null);
    try {
      const data = await apiClient.getPhase1Benchmark(sId);
      if (activeBenchmarkSessionRef.current === sId) {
        setBenchmarkData(data);
      }
    } catch (err: any) {
      if (activeBenchmarkSessionRef.current === sId) {
        console.error('Phase 1 benchmark fetch failed:', err);
        setBenchmarkError(err?.message || 'Failed to retrieve Phase 1 benchmark diagnostics.');
        setBenchmarkData(null);
      }
    } finally {
      if (activeBenchmarkSessionRef.current === sId) {
        setBenchmarkLoading(false);
      }
    }
  }, []);

  const handleInspectSession = async (targetId?: string) => {
    const sId = (targetId || searchInput || inspectSessionId).trim();
    if (!sId) {
      setInspectError('Please select or enter a valid session ID to inspect.');
      return;
    }

    setInspectSessionId(sId);
    activeInspectSessionRef.current = sId;
    setInspectLoading(true);
    setInspectError(null);

    // Concurrently fetch offline Phase 1 benchmark diagnostics
    fetchBenchmark(sId);

    // Concurrently fetch multi-signal features and session API calls
    fetchEvidence(sId);

    try {
      const [riskRes, explRes] = await Promise.all([
        apiClient.getRiskScore(sId),
        apiClient.getExplanation(sId),
      ]);
      if (activeInspectSessionRef.current === sId) {
        setRiskData(riskRes);
        setExplanationData(explRes);
      }
    } catch (err: any) {
      if (activeInspectSessionRef.current === sId) {
        console.error('Session inspection failed:', err);
        setInspectError(err?.message || 'Failed to retrieve session risk and ML explanation.');
        setRiskData(null);
        setExplanationData(null);
      }
    } finally {
      if (activeInspectSessionRef.current === sId) {
        setInspectLoading(false);
      }
    }
  };

  // Safe Start Time Formatter
  const formatStartTime = (rawTime?: string | null): string => {
    if (!rawTime) return '—';
    try {
      const d = new Date(rawTime);
      if (isNaN(d.getTime())) return '—';
      return d.toISOString().replace('T', ' ').substring(0, 19) + ' UTC';
    } catch {
      return '—';
    }
  };

  // Strict sorting by session start timestamp (newest first, invalid/missing at bottom)
  const sortedSessions = useMemo(() => {
    const list = stats?.recent_flagged_sessions || [];
    return [...list].sort((a, b) => {
      const getStartTimeMs = (item: FlaggedSessionSummary): number => {
        const raw = item.start_time || item.timestamp;
        if (!raw) return -1;
        const t = new Date(raw).getTime();
        return isNaN(t) ? -1 : t;
      };

      const timeA = getStartTimeMs(a);
      const timeB = getStartTimeMs(b);

      // Both valid: newest first
      if (timeA > 0 && timeB > 0) {
        return timeB - timeA;
      }
      // Valid before invalid
      if (timeA > 0 && timeB <= 0) return -1;
      if (timeA <= 0 && timeB > 0) return 1;

      return 0;
    });
  }, [stats?.recent_flagged_sessions]);

  // Client-side search filter
  const filteredSessions = useMemo(() => {
    const query = searchInput.trim().toLowerCase();
    if (!query) return sortedSessions;
    return sortedSessions.filter((s) =>
      s.session_id.toLowerCase().includes(query) ||
      (s.classification && s.classification.toLowerCase().includes(query)) ||
      (s.decision && s.decision.toLowerCase().includes(query))
    );
  }, [sortedSessions, searchInput]);

  // Pagination calculation
  const totalPages = Math.max(1, Math.ceil(filteredSessions.length / PAGE_SIZE));
  const currentPageSafe = Math.min(currentPage, totalPages);
  const paginatedSessions = useMemo(() => {
    const start = (currentPageSafe - 1) * PAGE_SIZE;
    return filteredSessions.slice(start, start + PAGE_SIZE);
  }, [filteredSessions, currentPageSafe]);

  return (
    <div className="space-y-6">
      {/* Sessions Table Section */}
      <div className="glass-panel p-6 rounded-xl border border-border/80 space-y-5">
        {/* Header & Search / Inspector Control */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-border/80">
          <div>
            <h1 className="text-xl font-bold text-white tracking-tight flex items-center space-x-2">
              <Shield className="w-5 h-5 text-primary-400" />
              <span>Sessions</span>
            </h1>
            <p className="text-xs text-slate-400 font-mono mt-0.5">
              Click Inspect on any session to review behavioral signals and inference details.
            </p>
          </div>

          <div className="flex items-center space-x-2 w-full md:w-auto">
            <div className="relative flex-1 md:w-72">
              <input
                type="text"
                placeholder="Search or enter Session ID..."
                value={searchInput}
                onChange={(e) => {
                  setSearchInput(e.target.value);
                  setCurrentPage(1);
                }}
                onKeyDown={(e) => e.key === 'Enter' && searchInput.trim() && handleInspectSession(searchInput.trim())}
                className="w-full bg-surface-elevated/70 border border-border/80 rounded-lg px-3.5 py-1.5 text-xs font-mono text-white placeholder-slate-500 focus:outline-none focus:border-primary-500"
              />
            </div>
            <button
              onClick={() => searchInput.trim() && handleInspectSession(searchInput.trim())}
              disabled={inspectLoading || !searchInput.trim()}
              className="px-3.5 py-1.5 rounded-lg bg-primary-600 hover:bg-primary-500 disabled:opacity-40 text-white text-xs font-semibold shadow-md transition-all flex items-center space-x-1.5 shrink-0 cursor-pointer"
            >
              {inspectLoading ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Loading...</span>
                </>
              ) : (
                <>
                  <Search className="w-3.5 h-3.5" />
                  <span>Inspect</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Sessions Table */}
        <div className="overflow-x-auto rounded-lg border border-border/60 bg-surface/50">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-border/80 bg-surface-elevated/50 text-[11px] font-mono uppercase tracking-wider text-slate-400">
                <th className="py-3 px-4">Session ID</th>
                <th className="py-3 px-4">Start Time</th>
                <th className="py-3 px-4">Classification</th>
                <th className="py-3 px-4">Risk Score</th>
                <th className="py-3 px-4">Decision</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/40 font-mono">
              {paginatedSessions.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-8 text-center text-slate-500 text-xs">
                    No matching sessions found.
                  </td>
                </tr>
              ) : (
                paginatedSessions.map((session) => {
                  const isSelected = inspectSessionId === session.session_id;
                  const classification =
                    session.classification === 'HUMAN'
                      ? 'HUMAN'
                      : session.classification === 'AUTOMATED' || session.classification === 'BOT'
                      ? 'AUTOMATED'
                      : 'UNKNOWN';
                  const decision = session.decision || 'ALLOW';
                  const startDisplay = formatStartTime(session.start_time || session.timestamp);

                  return (
                    <tr
                      key={session.session_id}
                      onClick={() => {
                        handleInspectSession(session.session_id);
                      }}
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-primary-500/15 border-l-2 border-primary-500 text-white font-medium'
                          : 'hover:bg-surface-elevated/40 text-slate-300'
                      }`}
                    >
                      <td className="py-3 px-4 font-semibold text-slate-200">
                        <span className="break-all">{session.session_id}</span>
                      </td>
                      <td className="py-3 px-4 text-slate-400 whitespace-nowrap">
                        <span className="flex items-center space-x-1.5">
                          <Clock className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                          <span>{startDisplay}</span>
                        </span>
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold border ${
                            classification === 'HUMAN'
                              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                              : classification === 'AUTOMATED'
                              ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                              : 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                          }`}
                        >
                          {classification}
                        </span>
                      </td>
                      <td className="py-3 px-4 font-bold text-white">
                        {session.risk_score.toFixed(3)}
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold border ${
                            decision === 'BLOCK'
                              ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                              : decision === 'CHALLENGE'
                              ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                              : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                          }`}
                        >
                          {decision}
                        </span>
                      </td>
                      <td className="py-3 px-4 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            handleInspectSession(session.session_id);
                          }}
                          className={`px-3 py-1 rounded text-[11px] font-medium transition-all cursor-pointer ${
                            isSelected
                              ? 'bg-primary-500 text-white shadow font-semibold'
                              : 'bg-surface-elevated hover:bg-primary-500/20 text-slate-300 border border-border/70 hover:text-white'
                          }`}
                        >
                          {isSelected ? 'Inspecting' : 'Inspect'}
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Bar */}
        {filteredSessions.length > PAGE_SIZE && (
          <div className="flex items-center justify-between text-xs font-mono text-slate-400 pt-1">
            <span>
              Showing {(currentPageSafe - 1) * PAGE_SIZE + 1}–
              {Math.min(currentPageSafe * PAGE_SIZE, filteredSessions.length)} of {filteredSessions.length} sessions
            </span>
            <div className="flex items-center space-x-2">
              <button
                onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                disabled={currentPageSafe <= 1}
                className="p-1.5 rounded-lg border border-border/70 bg-surface-elevated hover:bg-surface-elevated/80 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                title="Previous page"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="px-2 py-1 text-slate-300">
                Page {currentPageSafe} / {totalPages}
              </span>
              <button
                onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                disabled={currentPageSafe >= totalPages}
                className="p-1.5 rounded-lg border border-border/70 bg-surface-elevated hover:bg-surface-elevated/80 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                title="Next page"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}

        {/* Inspection Error (only if error occurred) */}
        {inspectError && (
          <div className="p-3.5 bg-rose-500/10 border border-rose-500/30 rounded-lg text-rose-300 text-xs flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{inspectError}</span>
          </div>
        )}
      </div>

      {/* Detailed Inspection Panel: Strictly hidden until a session is inspected */}
      {inspectSessionId && (
        <div className="space-y-6">
          {/* Main Inspection Card */}
          <div className="glass-panel p-6 rounded-xl border border-border/80 space-y-5">
            {/* Selected Session Control Bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-border/70">
              <div className="flex items-center space-x-2.5">
                <span className="text-xs font-mono uppercase tracking-wider text-slate-400">Inspecting Session:</span>
                <span className="text-xs font-mono font-bold text-cyber-cyan bg-surface-elevated px-2.5 py-1 rounded border border-border/60">
                  {inspectSessionId}
                </span>
              </div>
              <div className="flex items-center space-x-2">
                <button
                  onClick={() => handleInspectSession(inspectSessionId)}
                  disabled={inspectLoading}
                  className="px-2.5 py-1.5 rounded bg-surface-elevated hover:bg-surface-elevated/80 border border-border/70 text-slate-300 text-xs font-mono flex items-center space-x-1.5 transition-colors cursor-pointer"
                  title="Refresh inspection"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${inspectLoading ? 'animate-spin' : ''}`} />
                  <span>Refresh</span>
                </button>
                <ReportDownloadButton
                  sessionId={inspectSessionId}
                  disabled={inspectLoading}
                />
              </div>
            </div>

            {/* Loading indicator while inspection is fetching */}
            {inspectLoading && !riskData && (
              <div className="p-8 rounded-lg bg-surface/50 border border-border/50 text-slate-400 text-xs flex items-center justify-center space-x-2">
                <Loader2 className="w-4 h-4 text-primary-400 animate-spin shrink-0" />
                <span>Loading session inspection details...</span>
              </div>
            )}

            {/* Multi-Signal Behavioral Evidence & Classification Explanation */}
            {riskData && (
              <MultiSignalExplanationPanel
                sessionId={inspectSessionId}
                explanation={explanationData}
                risk={riskData}
              />
            )}

            {/* Session Metadata vs Actual ML Model Output Comparison */}
            {riskData && (() => {
              const isSessionExpB = riskData.ml_inference?.active_model === 'experiment_b';
              return (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Left Column: Risk Signals & Decision */}
                  <div className="p-4 rounded-xl bg-surface-elevated/50 border border-border/80 space-y-3">
                    <div className="flex items-center justify-between pb-2 border-b border-border/60">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center space-x-1.5">
                        <BarChart2 className="w-3.5 h-3.5 text-cyber-cyan" />
                        <span>Risk Signals</span>
                      </span>
                    </div>

                    <div className="space-y-2 text-xs font-mono">
                      <div className="flex justify-between items-center text-slate-300">
                        <span>Integrity Score:</span>
                        <span className="text-sm font-bold text-white">
                          {riskData.behavioral_integrity_score.toFixed(3)}
                        </span>
                      </div>
                      <div className="flex justify-between items-center text-slate-400">
                        <span>Browser Motor Anomaly Score:</span>
                        <span className="text-slate-200">{riskData.signals.browser_score.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between items-center text-slate-400">
                        <span>API Semantic Anomaly Score:</span>
                        <span className="text-slate-200">{riskData.signals.api_anomaly_score.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between items-center text-slate-400">
                        <span>Sequence Transition Anomaly:</span>
                        <span className="text-slate-200">{riskData.signals.sequence_score.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between items-center text-slate-400">
                        <span>Cross-Layer Discordance:</span>
                        <span className="text-cyber-cyan font-bold">{riskData.signals.cross_layer_discordance.toFixed(3)}</span>
                      </div>
                    </div>

                    <div className="pt-2 border-t border-border/50 text-[11px] text-slate-400">
                      <span className="font-semibold text-slate-300">Score: </span>
                      <span>Risk index [0.0 - 1.0] from combined signals.</span>
                    </div>
                  </div>

                  {/* Right Column: Model Inference Detail */}
                  <div className="p-4 rounded-xl bg-surface-elevated/50 border border-border/80 space-y-3">
                    <div className="flex items-center justify-between pb-2 border-b border-border/60">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center space-x-1.5">
                        <Cpu className="w-3.5 h-3.5 text-primary-400" />
                        <span>{isSessionExpB ? 'Model Inference (Exp B)' : 'Model Inference (Exp A)'}</span>
                      </span>
                      {riskData.ml_inference && (
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-primary-500/10 text-primary-300 border border-primary-500/20">
                          {riskData.ml_inference.model_version || (isSessionExpB ? '1.0.0-candidate' : '3.4.1')}
                        </span>
                      )}
                    </div>

                    {riskData.ml_inference ? (
                      <div className="space-y-2 text-xs font-mono">
                        <div className="flex justify-between items-center text-slate-300">
                          <span className="text-slate-400">Model Score (Human):</span>
                          <span className="text-emerald-400 font-bold">
                            {riskData.ml_inference.probability_human !== undefined
                              ? `${(riskData.ml_inference.probability_human * 100).toFixed(1)}%`
                              : 'N/A'}
                          </span>
                        </div>

                        <div className="flex justify-between items-center text-slate-300">
                          <span className="text-slate-400">Model Score (Auto):</span>
                          <span className="text-rose-400 font-bold">
                            {riskData.ml_inference.probability_automated !== undefined
                              ? `${(riskData.ml_inference.probability_automated * 100).toFixed(1)}%`
                              : 'N/A'}
                          </span>
                        </div>

                        <div className="flex justify-between items-center text-slate-400">
                          <span>Threshold:</span>
                          <span className="text-slate-200">
                            {riskData.ml_inference.decision_threshold?.toFixed(2) || '0.50'}
                          </span>
                        </div>

                        <div className="flex justify-between items-center text-slate-400">
                          <span>Status:</span>
                          <span className="text-cyber-emerald capitalize">
                            {riskData.ml_inference.status}
                          </span>
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs text-slate-400 py-3 text-center">
                        No ML inference evaluation available for this session.
                      </div>
                    )}

                    <div className="pt-2 border-t border-border/50 text-[11px] text-slate-400 flex items-start space-x-1.5">
                      <Info className="w-3.5 h-3.5 text-primary-400 shrink-0 mt-0.5" />
                      <span>
                        Prediction computed strictly from feature vector.
                      </span>
                    </div>
                  </div>
                </div>
              );
            })()}

            {/* Model Explainability Breakdown */}
            {riskData && (() => {
              const isSessionExpB = riskData.ml_inference?.active_model === 'experiment_b';
              const nonzeroContribs =
                explanationData?.shap_contributions?.filter(
                  (feat) => Math.abs(feat.shap_value) >= 0.0001
                ) || [];

              return (
                <div className="p-4 rounded-xl bg-surface-elevated/40 border border-border/80 space-y-3">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-2 border-b border-border/60 gap-1">
                    <div>
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-200 flex items-center space-x-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-primary-400" />
                        <span>Contributing Features</span>
                      </span>
                      <p className="text-[10px] text-slate-400 mt-0.5">
                        {isSessionExpB
                          ? 'Tree SHAP feature attributions are unavailable for Experiment B.'
                          : 'SHAP values indicate feature contributions to model score.'}
                      </p>
                    </div>
                    {!isSessionExpB && explanationData && explanationData.ml_inference?.status === 'available' && (
                      <span className="text-[10px] font-mono text-slate-400 shrink-0">
                        Contributors: {nonzeroContribs.length}
                      </span>
                    )}
                  </div>

                  {inspectLoading ? (
                    <div className="p-4 rounded-lg bg-surface/60 border border-border/50 text-slate-400 text-xs flex items-center space-x-2">
                      <Loader2 className="w-4 h-4 text-primary-400 animate-spin shrink-0" />
                      <span>Loading feature explanations...</span>
                    </div>
                  ) : isSessionExpB ? (
                    <div className="p-3.5 rounded-lg bg-surface/60 border border-border/50 text-slate-300 text-xs flex items-center space-x-2">
                      <HelpCircle className="w-4 h-4 text-purple-400 shrink-0" />
                      <span>
                        Feature attribution explanations are not currently supported for Experiment B (Kinematic Classifier).
                      </span>
                    </div>
                  ) : !explanationData || explanationData.ml_inference?.status !== 'available' ? (
                    <div className="p-3.5 rounded-lg bg-surface/60 border border-border/50 text-slate-400 text-xs flex items-center space-x-2">
                      <HelpCircle className="w-4 h-4 text-slate-500 shrink-0" />
                      <span>
                        Explanation data is unavailable for this session.
                      </span>
                    </div>
                  ) : nonzeroContribs.length > 0 ? (
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                      {nonzeroContribs.map((feat, idx) => {
                        const isPositive = feat.shap_value >= 0;
                        return (
                          <div
                            key={idx}
                            className="p-3 rounded-lg bg-surface/80 border border-border/70 flex flex-col justify-between space-y-2"
                          >
                            <div className="flex items-start justify-between gap-1">
                              <span className="text-xs font-bold font-mono text-slate-200 truncate" title={feat.feature_name}>
                                {feat.feature_name}
                              </span>
                              <span
                                className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded ${
                                  isPositive
                                    ? 'bg-rose-500/20 text-rose-300'
                                    : 'bg-emerald-500/20 text-emerald-300'
                                }`}
                              >
                                {isPositive ? '+' : ''}{feat.shap_value.toFixed(3)}
                              </span>
                            </div>

                            <div className="text-[11px] text-slate-400 font-mono">
                              <span>Value: </span>
                              <span className="text-slate-200 font-semibold">{feat.feature_value.toFixed(2)}</span>
                            </div>

                            <p className="text-[10px] text-slate-400 leading-tight">
                              {feat.description}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="p-3.5 rounded-lg bg-surface/60 border border-border/50 text-slate-400 text-xs flex items-center space-x-2">
                      <HelpCircle className="w-4 h-4 text-slate-500 shrink-0" />
                      <span>
                        No feature had non-zero attribution for this prediction.
                      </span>
                    </div>
                  )}
                </div>
              );
            })()}
          </div>

          {/* Session API Telemetry & Burst Analysis */}
          <SessionApiCallsViewer
            apiData={sessionApiCalls}
            loading={apiCallsLoading}
            error={apiCallsError}
          />

          {/* Complete Behavioral Feature Vector (76 Features) */}
          <BehavioralFeaturesViewer
            featuresData={sessionFeatures}
            loading={featuresLoading}
            error={featuresError}
          />

          {/* Dedicated Diagnostic View: Phase 1 Live Telemetry Benchmark */}
          <Phase1BenchmarkPanel
            sessionId={inspectSessionId}
            data={benchmarkData}
            loading={benchmarkLoading}
            error={benchmarkError}
            onRefresh={() => fetchBenchmark(inspectSessionId)}
          />

          {/* Compact Score Guide */}
          {riskData && (
            <div className="p-5 rounded-xl glass-panel border border-border/80 space-y-3">
              <div className="flex items-center space-x-2 pb-2 border-b border-border/60">
                <HelpCircle className="w-4 h-4 text-primary-400 shrink-0" />
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                  Score Guide
                </h3>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-2 text-xs">
                <div className="text-slate-300">
                  <strong className="text-white font-semibold">Integrity Score:</strong>{' '}
                  Overall behavioral risk score from 0 to 1; higher values indicate greater risk.
                </div>
                {riskData.signals && (
                  <>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">Browser Motor:</strong>{' '}
                      Measures unusual mouse movement and interaction patterns.
                    </div>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">API Anomaly:</strong>{' '}
                      Measures unusual API request behavior.
                    </div>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">Navigation Sequence:</strong>{' '}
                      Measures unusual page-navigation patterns.
                    </div>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">Call Structure:</strong>{' '}
                      Measures unusual API call sequences and structure.
                    </div>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">Burst Frequency:</strong>{' '}
                      Measures how frequently API requests occur in short intervals.
                    </div>
                    <div className="text-slate-300">
                      <strong className="text-white font-semibold">Discordance:</strong>{' '}
                      Measures disagreement between browser and API behavior.
                    </div>
                  </>
                )}
                <div className="text-slate-300">
                  <strong className="text-white font-semibold">Risk Score:</strong>{' '}
                  Combined risk value used by the existing policy decision.
                </div>
                {riskData.ml_inference && (
                  <div className="text-slate-300">
                    <strong className="text-white font-semibold">Model Score:</strong>{' '}
                    Raw output from the ML model; not a calibrated probability.
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
