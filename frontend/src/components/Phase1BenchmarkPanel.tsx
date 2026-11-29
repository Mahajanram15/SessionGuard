import React from 'react';
import {
  AlertTriangle,
  CheckCircle,
  AlertCircle,
  Info,
  Loader2,
  RefreshCw,
  Compass,
  Layers,
  Activity,
  XCircle,
} from 'lucide-react';
import { Phase1BenchmarkResponse } from '../types';

export interface Phase1BenchmarkPanelProps {
  sessionId?: string;
  data: Phase1BenchmarkResponse | null;
  loading: boolean;
  error: string | null;
  onRefresh?: () => void;
}

interface FeatureDefinition {
  key: string;
  label: string;
  category: 'Distance' | 'Speed' | 'Entropy & Jumps' | 'Normalized Rates' | 'Temporal';
  unit?: string;
  decimals?: number;
  description: string;
}

const PHASE1_FEATURES: FeatureDefinition[] = [
  {
    key: 'step_dist_median',
    label: 'Step Distance (Median)',
    category: 'Distance',
    unit: 'px',
    decimals: 2,
    description: 'Median euclidean step displacement between consecutive movements.',
  },
  {
    key: 'step_dist_iqr',
    label: 'Step Distance (IQR)',
    category: 'Distance',
    unit: 'px',
    decimals: 2,
    description: 'Interquartile range (P75 - P25) of movement step distances.',
  },
  {
    key: 'step_dist_p95',
    label: 'Step Distance (P95)',
    category: 'Distance',
    unit: 'px',
    decimals: 2,
    description: '95th percentile step distance measuring long-stroke transitions.',
  },
  {
    key: 'step_speed_median',
    label: 'Step Speed (Median)',
    category: 'Speed',
    unit: 'px/ms',
    decimals: 4,
    description: 'Median instantaneous speed across positive-time transitions.',
  },
  {
    key: 'step_speed_iqr',
    label: 'Step Speed (IQR)',
    category: 'Speed',
    unit: 'px/ms',
    decimals: 4,
    description: 'Velocity dispersion measuring human motor variability.',
  },
  {
    key: 'step_speed_p95',
    label: 'Step Speed (P95)',
    category: 'Speed',
    unit: 'px/ms',
    decimals: 4,
    description: '95th percentile velocity capturing ballistic movement bursts.',
  },
  {
    key: 'direction_entropy',
    label: 'Direction Entropy',
    category: 'Entropy & Jumps',
    unit: 'bits',
    decimals: 4,
    description: 'Shannon entropy across 8 directional octant bins [0.0 - 3.0 bits].',
  },
  {
    key: 'jumps_per_1000_moves',
    label: 'Jumps / 1k Moves',
    category: 'Entropy & Jumps',
    decimals: 2,
    description: 'Step transitions exceeding training jump threshold D_jump (79.01 px).',
  },
  {
    key: 'scrolls_per_1000_moves',
    label: 'Scrolls / 1k Moves',
    category: 'Normalized Rates',
    decimals: 2,
    description: 'Total session scroll actions normalized per 1,000 movement events.',
  },
  {
    key: 'clicks_per_1000_moves',
    label: 'Clicks / 1k Moves',
    category: 'Normalized Rates',
    decimals: 2,
    description: 'Total session click actions normalized per 1,000 movement events.',
  },
  {
    key: 'iei_p95',
    label: 'Inter-Event Interval (P95)',
    category: 'Temporal',
    unit: 'ms',
    decimals: 1,
    description: '95th percentile interval across consecutive positive-time movements.',
  },
];

export const Phase1BenchmarkPanel: React.FC<Phase1BenchmarkPanelProps> = ({
  sessionId,
  data,
  loading,
  error,
  onRefresh,
}) => {
  if (!sessionId) {
    return (
      <div className="glass-panel p-6 rounded-xl border border-border/80">
        <div className="flex items-center space-x-2 text-slate-400 text-xs font-mono">
          <Compass className="w-4 h-4 text-primary-400" />
          <span>Select or inspect a session above to view Phase 1 Live Telemetry Benchmark diagnostics.</span>
        </div>
      </div>
    );
  }

  return (
    <div className="glass-panel p-6 rounded-xl border border-border/80 space-y-5">
      {/* 1. Header & Mandatory Research Disclaimer Banner */}
      <div className="space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-border/60 gap-2">
          <div className="flex items-center space-x-2.5">
            <div className="w-8 h-8 rounded-lg bg-primary-500/10 border border-primary-500/20 flex items-center justify-center text-primary-400">
              <Compass className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                  Phase 1 Live Telemetry Benchmark
                </h3>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                  Frozen v2.1
                </span>
              </div>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Scale-free motor dynamics feature extraction against frozen benchmark specification.
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-2">
            {onRefresh && (
              <button
                type="button"
                onClick={onRefresh}
                disabled={loading}
                className="px-2.5 py-1 rounded bg-surface/80 hover:bg-surface text-slate-300 hover:text-white border border-border text-xs font-mono flex items-center space-x-1 transition-colors disabled:opacity-50"
                title="Re-extract Phase 1 Benchmark Diagnostics"
              >
                <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin text-primary-400' : ''}`} />
                <span>Refresh</span>
              </button>
            )}
          </div>
        </div>

        {/* ALWAYS VISIBLE Mandatory Offline Benchmark Disclaimer Banner */}
        <div className="p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs space-y-1.5">
          <div className="flex items-center space-x-2 font-bold text-amber-300">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
            <span className="tracking-wide uppercase text-[11px]">
              Offline Benchmark Diagnostic — Not for Production Security Gating.
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-amber-100/90">
            Live browser SDK telemetry has known distribution differences from the offline dataset
            (e.g., click/scroll interaction density, hardware polling rates, DOM layout context).
            These extracted features are provided strictly for offline comparative diagnostics and must
            never be used for production bot probability scoring or access control decisions.
          </p>
        </div>
      </div>

      {/* 2. Loading State */}
      {loading && (
        <div className="p-8 rounded-xl bg-surface-elevated/40 border border-border/60 flex flex-col items-center justify-center space-y-2 text-slate-300">
          <Loader2 className="w-6 h-6 animate-spin text-primary-400" />
          <span className="text-xs font-mono">Extracting frozen Phase 1 benchmark features...</span>
          <span className="text-[11px] text-slate-400">Processing stored session events through fail-closed telemetry adapter</span>
        </div>
      )}

      {/* 3. Error State */}
      {!loading && error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-200 text-xs space-y-2">
          <div className="flex items-center space-x-2 text-rose-300 font-bold">
            <XCircle className="w-4 h-4 shrink-0" />
            <span>Benchmark Diagnostic Retrieval Failed</span>
          </div>
          <p className="text-[11px] text-rose-100/90">{error}</p>
        </div>
      )}

      {/* 3b. Idle / Not Yet Inspected State */}
      {!loading && !error && !data && (
        <div className="p-6 rounded-xl bg-surface-elevated/40 border border-border/60 flex flex-col items-center justify-center space-y-2 text-slate-300 text-center">
          <Activity className="w-5 h-5 text-primary-400" />
          <span className="text-xs font-mono">No benchmark diagnostics loaded for session {sessionId}.</span>
          <p className="text-[11px] text-slate-400 max-w-md">
            Click &quot;Inspect&quot; or &quot;Refresh&quot; to extract frozen Phase 1 features from this session&apos;s live telemetry events.
          </p>
        </div>
      )}

      {/* 4. Loaded Data View */}
      {!loading && !error && data && (() => {
        const isSuitable = data.is_suitable_for_extraction;
        const status = data.status || (isSuitable ? 'OK' : 'REJECTED_SEQUENCE_BREAK');
        const features = data.features;
        const counts = data.observation_counts;
        const diag = data.diagnostics || {};
        const meta = data.metadata || {};

        return (
          <div className="space-y-4">
            {/* Status & Session Overview Bar */}
            <div className="p-3.5 rounded-xl bg-surface-elevated/50 border border-border/80 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
              <div className="flex flex-wrap items-center gap-3">
                <span className="text-slate-400">
                  Session: <span className="text-slate-200 font-bold">{data.session_id}</span>
                </span>
                <span className="text-slate-500">|</span>
                <div className="flex items-center space-x-1.5">
                  <span className="text-slate-400">Extraction Suitability:</span>
                  <span
                    className={`inline-flex items-center space-x-1 px-2 py-0.5 rounded font-bold text-[11px] ${
                      isSuitable
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                        : 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
                    }`}
                  >
                    {isSuitable ? (
                      <>
                        <CheckCircle className="w-3 h-3 text-emerald-400" />
                        <span>SUITABLE</span>
                      </>
                    ) : (
                      <>
                        <XCircle className="w-3 h-3 text-rose-400" />
                        <span>UNSUITABLE (FAIL-CLOSED)</span>
                      </>
                    )}
                  </span>
                </div>
              </div>

              <div className="flex items-center space-x-2">
                <span className="text-slate-400">Adapter Status:</span>
                <span
                  className={`px-2 py-0.5 rounded font-bold text-[11px] ${
                    status === 'OK'
                      ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                      : 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                  }`}
                >
                  {status}
                </span>
              </div>
            </div>

            {/* 5. Rejected Session State (Fail-Closed Callout) */}
            {(!isSuitable || !features) && (
              <div className="p-4 rounded-xl bg-surface-elevated/40 border border-rose-500/30 space-y-3">
                <div className="flex items-start space-x-2.5">
                  <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <h4 className="text-xs font-bold text-rose-300 uppercase tracking-wider">
                      Session Unsuitable for Phase 1 Feature Extraction
                    </h4>
                    <p className="text-[11px] text-slate-300 leading-relaxed">
                      {data.rejection_reason ||
                        'A sequence break or malformed movement event occurred during this session. To prevent calculating artificial step transitions across non-contiguous events or skewing normalized movement denominators, the Phase 1 live adapter has failed closed.'}
                    </p>
                    <p className="text-[10px] text-slate-400 font-mono pt-1">
                      Guarantee: Partial-session feature vectors are strictly suppressed. No incomplete movement data is passed to benchmark extractors.
                    </p>
                  </div>
                </div>

                {/* Diagnostics of Preserved Valid Segments */}
                {diag && (
                  <div className="p-3 rounded-lg bg-surface/60 border border-border/60 text-xs font-mono space-y-2">
                    <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">
                      Preserved Movement Diagnostics (For Offline Audit)
                    </span>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                      <div className="bg-surface/80 p-2 rounded border border-border/40">
                        <span className="text-slate-400 block text-[10px]">Sequence Breaks</span>
                        <span className="text-rose-400 font-bold">{diag.n_sequence_breaks ?? 0}</span>
                      </div>
                      <div className="bg-surface/80 p-2 rounded border border-border/40">
                        <span className="text-slate-400 block text-[10px]">Valid Segments</span>
                        <span className="text-slate-200 font-bold">{diag.segments_count ?? 0}</span>
                      </div>
                      <div className="bg-surface/80 p-2 rounded border border-border/40">
                        <span className="text-slate-400 block text-[10px]">Valid Movement Events</span>
                        <span className="text-slate-200 font-bold">{diag.total_valid_movement_events ?? 0}</span>
                      </div>
                      <div className="bg-surface/80 p-2 rounded border border-border/40">
                        <span className="text-slate-400 block text-[10px]">Longest Segment</span>
                        <span className="text-slate-200 font-bold">{diag.longest_segment_length ?? 0}</span>
                      </div>
                    </div>
                    {Array.isArray(diag.valid_segments_lengths) && diag.valid_segments_lengths.length > 0 && (
                      <div className="text-[10px] text-slate-400">
                        <span>Segment lengths: </span>
                        <span className="text-slate-300">[{diag.valid_segments_lengths.join(', ')}]</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* 6. Extracted Features Grid (For Suitable Sessions) */}
            {isSuitable && features && (
              <div className="space-y-3">
                <div className="flex items-center justify-between pb-1 border-b border-border/50">
                  <div className="flex items-center space-x-2">
                    <Activity className="w-3.5 h-3.5 text-primary-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-200">
                      11 Frozen Phase 1 Benchmark Features
                    </span>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400">
                    D_jump Threshold: {meta.d_jump_applied ?? 79.01} px
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                  {PHASE1_FEATURES.map((feat) => {
                    const rawVal = features[feat.key];
                    const isAvailable = rawVal !== null && rawVal !== undefined && !Number.isNaN(rawVal);
                    const formattedVal = isAvailable
                      ? rawVal.toFixed(feat.decimals ?? 4)
                      : null;

                    return (
                      <div
                        key={feat.key}
                        className="p-3 rounded-lg bg-surface/70 border border-border/70 flex flex-col justify-between space-y-2 hover:border-border transition-colors"
                      >
                        <div className="flex items-start justify-between gap-1">
                          <span className="text-xs font-bold font-mono text-slate-200 truncate" title={feat.key}>
                            {feat.label}
                          </span>
                          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-surface-elevated text-slate-400 border border-border/50 shrink-0">
                            {feat.category}
                          </span>
                        </div>

                        <div className="flex items-baseline justify-between pt-1">
                          {isAvailable ? (
                            <div className="flex items-baseline space-x-1 font-mono">
                              <span className="text-base font-bold text-cyber-cyan tracking-tight">
                                {formattedVal}
                              </span>
                              {feat.unit && (
                                <span className="text-[10px] text-slate-400">{feat.unit}</span>
                              )}
                            </div>
                          ) : (
                            <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-slate-800 text-amber-300/80 border border-amber-500/20">
                              Unavailable
                            </span>
                          )}
                          <span className="text-[9px] font-mono text-slate-500 truncate">
                            {feat.key}
                          </span>
                        </div>

                        <p className="text-[10px] text-slate-400 leading-tight">
                          {feat.description}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* 7. Observation Counts & Denominators Subsection */}
            {counts && (
              <div className="p-3.5 rounded-xl bg-surface-elevated/40 border border-border/70 space-y-2">
                <div className="flex items-center space-x-2 pb-1 border-b border-border/50">
                  <Layers className="w-3.5 h-3.5 text-cyber-cyan" />
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                    Observation Counts &amp; Denominators
                  </span>
                  <span className="text-[10px] text-slate-400 font-mono">
                    (Raw denominator bases for rate calculation)
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs font-mono">
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Moves (N_moves)</span>
                    <span className="text-slate-100 font-bold">{counts.n_moves ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Transitions (N_trans)</span>
                    <span className="text-slate-100 font-bold">{counts.n_transitions ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Pos Δt (N_pos)</span>
                    <span className="text-slate-100 font-bold">{counts.n_pos_intervals ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Angle Trans (N_ang)</span>
                    <span className="text-slate-100 font-bold">{counts.n_angle_transitions ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Clicks (N_clicks)</span>
                    <span className="text-slate-100 font-bold">{counts.n_clicks ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/60 border border-border/40">
                    <span className="text-[10px] text-slate-400 block">Scrolls (N_scrolls)</span>
                    <span className="text-slate-100 font-bold">{counts.n_scrolls ?? 0}</span>
                  </div>
                </div>
              </div>
            )}

            {/* 8. Adapter Diagnostics & Telemetry Health */}
            {diag && Object.keys(diag).length > 0 && (
              <div className="p-3.5 rounded-xl bg-surface-elevated/30 border border-border/60 space-y-2 text-xs font-mono">
                <div className="flex items-center justify-between pb-1 border-b border-border/50">
                  <div className="flex items-center space-x-2">
                    <Info className="w-3.5 h-3.5 text-slate-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                      Adapter Telemetry Diagnostics
                    </span>
                  </div>
                  <span className="text-[10px] text-slate-400">
                    Wall Clock Span: {diag.wall_clock_span_ms != null ? `${diag.wall_clock_span_ms} ms` : 'N/A'}
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                  <div className="p-2 rounded bg-surface/50 border border-border/30">
                    <span className="text-slate-400 block text-[10px]">Raw Events</span>
                    <span className="text-slate-200 font-bold">{diag.n_raw_events ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/50 border border-border/30">
                    <span className="text-slate-400 block text-[10px]">Duplicate Timestamps</span>
                    <span className="text-slate-200 font-bold">{diag.n_duplicate_timestamps ?? 0}</span>
                  </div>
                  <div className="p-2 rounded bg-surface/50 border border-border/30">
                    <span className="text-slate-400 block text-[10px]">Negative Δt</span>
                    <span className={`font-bold ${(diag.n_negative_dt ?? 0) > 0 ? 'text-amber-400' : 'text-slate-200'}`}>
                      {diag.n_negative_dt ?? 0}
                    </span>
                  </div>
                  <div className="p-2 rounded bg-surface/50 border border-border/30">
                    <span className="text-slate-400 block text-[10px]">Zero Distance Moves</span>
                    <span className="text-slate-200 font-bold">{diag.n_zero_distance_moves ?? 0}</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        );
      })()}
    </div>
  );
};
