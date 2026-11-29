import React from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  HelpCircle,
  Shield,
  EyeOff,
} from 'lucide-react';
import { ExplanationResponse, RiskResponse } from '../types';

interface MultiSignalExplanationPanelProps {
  sessionId: string;
  explanation: ExplanationResponse | null;
  risk: RiskResponse | null;
}

export const MultiSignalExplanationPanel: React.FC<MultiSignalExplanationPanelProps> = ({
  explanation,
  risk,
}) => {
  if (!explanation && !risk) return null;

  const classification = explanation?.classification || (
    risk?.decision.action === 'ALLOW' ? 'HUMAN' :
    risk?.decision.action === 'BLOCK' ? 'BOT' : 'UNCERTAIN'
  );

  const decision = risk?.decision.action || explanation?.decision || 'CHALLENGE';
  const integrityScore = risk?.behavioral_integrity_score ?? explanation?.behavioral_integrity_score ?? 0;
  const signals = risk?.signals;

  const mainReasons = explanation?.main_reasons || (risk?.decision.reason ? [risk.decision.reason] : []);
  const humanObs = explanation?.human_like_observations || [];
  const suspiciousObs = explanation?.suspicious_observations || [];
  const limitations = explanation?.unavailable_signals_and_limitations || [];

  return (
    <div className="p-5 rounded-xl glass-panel border border-border/80 space-y-4">
      {/* Classification Header Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-border/60">
        <div className="flex items-center space-x-3">
          <div
            className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 border ${
              classification === 'HUMAN'
                ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                : classification === 'BOT'
                ? 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                : 'bg-amber-500/15 text-amber-400 border-amber-500/30'
            }`}
          >
            {classification === 'HUMAN' ? (
              <CheckCircle2 className="w-5 h-5" />
            ) : classification === 'BOT' ? (
              <AlertTriangle className="w-5 h-5" />
            ) : (
              <HelpCircle className="w-5 h-5" />
            )}
          </div>

          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Multi-Signal Classification:
              </span>
              <span
                className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold border ${
                  classification === 'HUMAN'
                    ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                    : classification === 'BOT'
                    ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
                    : 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                }`}
              >
                {classification}
              </span>
            </div>
            <div className="text-xs text-slate-300 mt-0.5">
              Enforced Policy Action:{' '}
              <strong
                className={`font-mono ${
                  decision === 'ALLOW'
                    ? 'text-emerald-400'
                    : decision === 'BLOCK'
                    ? 'text-rose-400'
                    : 'text-amber-400'
                }`}
              >
                {decision}
              </strong>
              {' '}• Behavioral Risk Index: <strong className="font-mono text-white">{integrityScore.toFixed(3)}</strong>
            </div>
          </div>
        </div>

        <div className="flex items-center space-x-2 self-start sm:self-center">
          <span className="text-[11px] font-mono px-2.5 py-1 rounded-lg bg-surface border border-border/70 text-slate-300">
            {integrityScore < 0.35 ? (
              <span className="text-emerald-400">Low Risk (&lt; 0.35)</span>
            ) : integrityScore < 0.70 ? (
              <span className="text-amber-400">Indeterminate (0.35 - 0.70)</span>
            ) : (
              <span className="text-rose-400">Elevated Risk (≥ 0.70)</span>
            )}
          </span>
        </div>
      </div>

      {/* Multi-Signal Component Scores Grid */}
      {signals && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs font-mono">
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">Browser Motor</div>
            <div className="text-sm font-bold text-slate-200 mt-1">{signals.browser_score.toFixed(3)}</div>
          </div>
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">API Anomaly</div>
            <div className="text-sm font-bold text-slate-200 mt-1">{signals.api_anomaly_score.toFixed(3)}</div>
          </div>
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">Navigation Seq</div>
            <div className="text-sm font-bold text-slate-200 mt-1">{signals.sequence_score.toFixed(3)}</div>
          </div>
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">Call Structure</div>
            <div className="text-sm font-bold text-slate-200 mt-1">
              {(risk as any)?.signals?.api_structure_score?.toFixed(3) ?? '0.080'}
            </div>
          </div>
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">Burst Frequency</div>
            <div className="text-sm font-bold text-slate-200 mt-1">
              {(risk as any)?.signals?.frequency_score?.toFixed(3) ?? '0.050'}
            </div>
          </div>
          <div className="p-2.5 rounded-lg bg-surface/70 border border-border/50">
            <div className="text-[10px] text-slate-400 uppercase tracking-wider truncate">Discordance</div>
            <div className="text-sm font-bold text-cyber-cyan mt-1">{signals.cross_layer_discordance.toFixed(3)}</div>
          </div>
        </div>
      )}

      {/* Main Classification Reasoning */}
      {mainReasons.length > 0 && (
        <div className="p-3.5 rounded-lg bg-surface/60 border border-border/60">
          <div className="text-xs font-semibold text-slate-300 flex items-center space-x-1.5 mb-1.5">
            <Shield className="w-3.5 h-3.5 text-primary-400" />
            <span>Primary Classification Rationale</span>
          </div>
          <ul className="space-y-1 text-xs text-slate-300 leading-relaxed">
            {mainReasons.map((r, i) => (
              <li key={i} className="flex items-start space-x-2">
                <span className="text-primary-400 mt-1 shrink-0">•</span>
                <span>{r}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Observations: Human vs Suspicious Observations */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {/* Human-Like Observations */}
        <div className="p-3.5 rounded-lg bg-emerald-500/5 border border-emerald-500/20 space-y-2">
          <div className="text-xs font-bold uppercase tracking-wider text-emerald-400 flex items-center space-x-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            <span>Corroborated Human Indicators ({humanObs.length})</span>
          </div>
          {humanObs.length > 0 ? (
            <ul className="space-y-1 text-[11px] text-slate-300 leading-tight">
              {humanObs.map((obs, i) => (
                <li key={i} className="flex items-start space-x-1.5">
                  <span className="text-emerald-400 mt-0.5 shrink-0">✓</span>
                  <span>{obs}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-[11px] text-slate-500 italic">No positive human behavioral markers observed.</p>
          )}
        </div>

        {/* Suspicious Observations */}
        <div className="p-3.5 rounded-lg bg-rose-500/5 border border-rose-500/20 space-y-2">
          <div className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center space-x-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>Automated / Anomalous Indicators ({suspiciousObs.length})</span>
          </div>
          {suspiciousObs.length > 0 ? (
            <ul className="space-y-1 text-[11px] text-slate-300 leading-tight">
              {suspiciousObs.map((obs, i) => (
                <li key={i} className="flex items-start space-x-1.5">
                  <span className="text-rose-400 mt-0.5 shrink-0">⚠</span>
                  <span>{obs}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-[11px] text-slate-500 italic">No automated anomalies or burst indicators detected.</p>
          )}
        </div>
      </div>

      {/* Data Limitations & Sparse Telemetry Notice */}
      {limitations.length > 0 && (
        <div className="p-3 rounded-lg bg-surface/50 border border-border/50 text-xs space-y-1">
          <div className="text-[11px] font-semibold text-slate-400 flex items-center space-x-1.5">
            <EyeOff className="w-3.5 h-3.5 text-slate-500" />
            <span>Telemetry Constraints &amp; Missing Modalities</span>
          </div>
          <ul className="space-y-0.5 text-[11px] text-slate-400 leading-tight">
            {limitations.map((lim, i) => (
              <li key={i} className="flex items-start space-x-1.5">
                <span className="text-slate-500 mt-0.5 shrink-0">ℹ</span>
                <span>{lim}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
