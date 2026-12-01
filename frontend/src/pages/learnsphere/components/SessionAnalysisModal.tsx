import React from 'react';
import {
  X,
  Cpu,
  BarChart2,
  ExternalLink,
  CheckCircle2,
  Bot,
  User,
  AlertTriangle,
  HelpCircle,
} from 'lucide-react';
import { RiskResponse, ExplanationResponse } from '../../../types';

interface SessionAnalysisModalProps {
  isOpen: boolean;
  onClose: () => void;
  scenarioType?: 'manual' | 'synthetic_automation';
  sessionId: string;
  totalEvents: number;
  riskData: RiskResponse | null;
  explanationData: ExplanationResponse | null;
  onNavigateToMatrix?: () => void;
}

export const SessionAnalysisModal: React.FC<SessionAnalysisModalProps> = ({
  isOpen,
  onClose,
  sessionId,
  totalEvents,
  riskData,
  explanationData,
  onNavigateToMatrix,
}) => {
  if (!isOpen) return null;

  const ml = riskData?.ml_inference;
  const probAuto = ml?.probability_automated !== undefined ? ml.probability_automated : null;
  const probHuman = ml?.probability_human !== undefined ? ml.probability_human : null;
  const isExpB = ml?.active_model === 'experiment_b';

  const finalClassification: 'HUMAN' | 'AUTOMATED' | 'UNKNOWN' =
    explanationData?.classification === 'HUMAN'
      ? 'HUMAN'
      : explanationData?.classification === 'AUTOMATED'
      ? 'AUTOMATED'
      : 'UNKNOWN';

  const recordedScenario =
    explanationData?.execution_scenario ||
    (finalClassification === 'HUMAN'
      ? 'Manual Session'
      : finalClassification === 'AUTOMATED'
      ? 'Synthetic Bot'
      : 'Unknown');

  // Genuine non-zero SHAP contributors only (Task 3)
  const nonzeroContributions =
    explanationData?.shap_contributions?.filter(
      (feat) => Math.abs(feat.shap_value) >= 0.0001
    ) || [];

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto animate-in fade-in duration-150">
      <div className="bg-white rounded-[28px] max-w-3xl w-full border border-slate-100 shadow-2xl overflow-hidden flex flex-col max-h-[92vh]">
        {/* Header */}
        <div className="p-6 bg-gradient-to-r from-purple-50 via-slate-50 to-indigo-50 border-b border-slate-100 flex items-start justify-between">
          <div className="flex items-center space-x-3.5">
            <div className="w-12 h-12 rounded-2xl bg-purple-600 text-white flex items-center justify-center shadow-md shadow-purple-600/20 shrink-0">
              <Cpu className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2 mb-1">
                <span className="px-2.5 py-0.5 rounded-full bg-purple-100 text-purple-800 text-xs font-bold font-mono">
                  Integrity Check
                </span>
                <span className="text-xs text-slate-400">•</span>
                <span className="text-xs text-slate-600 font-mono font-medium truncate max-w-[200px] sm:max-w-xs">
                  {sessionId}
                </span>
              </div>
              <h2 className="text-lg sm:text-xl font-bold text-slate-900 leading-tight">
                Session Verification
              </h2>
            </div>
          </div>

          <button
            onClick={onClose}
            className="w-8 h-8 rounded-full bg-white hover:bg-slate-100 text-slate-400 hover:text-slate-600 flex items-center justify-center border border-slate-200 transition-colors shrink-0 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 overflow-y-auto flex-1 space-y-5">
          {/* Single Authoritative Final Classification */}
          <div className="p-5 rounded-2xl bg-slate-900 text-white shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="flex items-center space-x-3.5">
              <div className={`w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
                finalClassification === 'HUMAN'
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : finalClassification === 'AUTOMATED'
                  ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
                  : 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
              }`}>
                {finalClassification === 'HUMAN' ? <User className="w-5 h-5" /> : finalClassification === 'AUTOMATED' ? <Bot className="w-5 h-5" /> : <AlertTriangle className="w-5 h-5" />}
              </div>
              <div>
                <div className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                  Session Classification
                </div>
                <div className="mt-1 flex items-center space-x-2.5">
                  <span className={`px-3.5 py-1 rounded-xl text-base font-extrabold font-mono tracking-wide ${
                    finalClassification === 'HUMAN'
                      ? 'bg-emerald-500/25 text-emerald-300 border border-emerald-500/50'
                      : finalClassification === 'AUTOMATED'
                      ? 'bg-rose-500/25 text-rose-300 border border-rose-500/50'
                      : 'bg-amber-500/25 text-amber-300 border border-amber-500/50'
                  }`}>
                    {finalClassification}
                  </span>
                </div>
              </div>
            </div>

            <div className="text-left sm:text-right font-mono text-xs space-y-1">
              <div className="text-slate-300">
                <span className="text-slate-400">Model Score (Auto): </span>
                <span className="font-bold text-rose-400">
                  {probAuto !== null ? `${(probAuto * 100).toFixed(1)}%` : 'N/A'}
                </span>
                <span className="mx-2 text-slate-600">|</span>
                <span className="text-slate-400">Human: </span>
                <span className="font-bold text-emerald-400">
                  {probHuman !== null ? `${(probHuman * 100).toFixed(1)}%` : 'N/A'}
                </span>
              </div>
              <div className="text-[10px] text-slate-400">
                {isExpB ? 'Exp B' : 'Exp A'} • Threshold: {ml?.decision_threshold?.toFixed(2) || '0.50'}
              </div>
            </div>
          </div>

          {/* Telemetry & Execution Context */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between">
              <span className="text-[10px] text-slate-400 font-semibold uppercase">Scenario</span>
              <span className="text-xs font-bold text-slate-800 mt-1 flex items-center space-x-1.5">
                {finalClassification === 'HUMAN' ? (
                  <User className="w-3.5 h-3.5 text-purple-600 shrink-0" />
                ) : finalClassification === 'AUTOMATED' ? (
                  <Bot className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
                ) : (
                  <HelpCircle className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                )}
                <span>{recordedScenario}</span>
              </span>
            </div>

            <div className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between">
              <span className="text-[10px] text-slate-400 font-semibold uppercase">Events</span>
              <span className="text-xs font-bold text-slate-800 mt-1 font-mono">
                {totalEvents} Events
              </span>
            </div>

            <div className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between">
              <span className="text-[10px] text-slate-400 font-semibold uppercase">Features</span>
              {ml?.status === 'available' ? (
                <span className="text-xs font-bold text-emerald-700 mt-1 flex items-center space-x-1 font-mono">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  <span>{isExpB ? '12 Kinematic' : '64 Features'}</span>
                </span>
              ) : ml?.status === 'prediction_not_ready' ? (
                <span className="text-xs font-bold text-amber-700 mt-1 flex items-center space-x-1 font-mono">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
                  <span>Finalizing</span>
                </span>
              ) : ml?.status === 'insufficient_telemetry' ? (
                <span className="text-xs font-bold text-rose-700 mt-1 flex items-center space-x-1 font-mono">
                  <AlertTriangle className="w-3.5 h-3.5 text-rose-600" />
                  <span>Insufficient Events</span>
                </span>
              ) : (
                <span className="text-xs font-bold text-slate-500 mt-1 flex items-center space-x-1 font-mono">
                  <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
                  <span>Unavailable</span>
                </span>
              )}
            </div>
          </div>

          {/* Contributing Features */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="space-y-0.5">
                <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                  <BarChart2 className="w-4 h-4 text-purple-600" />
                  <span>Contributing Features</span>
                </h4>
                <p className="text-[10px] text-slate-500">
                  {isExpB
                    ? 'Experiment B evaluates kinematic trajectories. Tree SHAP is suppressed.'
                    : 'SHAP values indicate feature contributions to the model score.'}
                </p>
              </div>
              {explanationData && explanationData.ml_inference?.status === 'available' && !isExpB && (
                <span className="text-[10px] text-slate-400 font-mono shrink-0">
                  Contributors: {nonzeroContributions.length}
                </span>
              )}
            </div>

            {isExpB ? (
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/70 text-slate-600 text-xs flex items-center space-x-2">
                <HelpCircle className="w-4 h-4 text-purple-500 shrink-0" />
                <span>
                  Feature attributions are unavailable for Experiment B.
                </span>
              </div>
            ) : !explanationData || explanationData.ml_inference?.status !== 'available' ? (
              /* State 2: Explanation unavailable or failed */
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/70 text-slate-500 text-xs flex items-center space-x-2">
                <HelpCircle className="w-4 h-4 text-slate-400 shrink-0" />
                <span>
                  Explanation data is unavailable for this session.
                </span>
              </div>
            ) : nonzeroContributions.length > 0 ? (
              /* State 1: Non-zero attribution available */
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                {nonzeroContributions.map((feat, idx) => {
                  const isPositive = feat.shap_value >= 0;
                  return (
                    <div
                      key={idx}
                      className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between space-y-1.5"
                    >
                      <div className="flex items-start justify-between gap-1">
                        <span className="text-xs font-bold font-mono text-slate-800 truncate" title={feat.feature_name}>
                          {feat.feature_name}
                        </span>
                        <span
                          className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded ${
                            isPositive
                              ? 'bg-rose-100 text-rose-700'
                              : 'bg-emerald-100 text-emerald-700'
                          }`}
                        >
                          {isPositive ? '+' : ''}{feat.shap_value.toFixed(3)}
                        </span>
                      </div>

                      <div className="text-[11px] text-slate-600 font-mono">
                        <span>Value: </span>
                        <span className="text-slate-900 font-bold">{feat.feature_value.toFixed(2)}</span>
                      </div>

                      <p className="text-[10px] text-slate-500 leading-tight">
                        {feat.description}
                      </p>
                    </div>
                  );
                })}
              </div>
            ) : (
              /* State 3: Valid explanation with all-zero feature contributions */
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/70 text-slate-500 text-xs flex items-center space-x-2">
                <HelpCircle className="w-4 h-4 text-slate-400 shrink-0" />
                <span>
                  No feature had non-zero attribution for this prediction.
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Modal Footer */}
        <div className="p-4 bg-slate-50 border-t border-slate-100 flex flex-wrap items-center justify-end gap-2.5">
          {onNavigateToMatrix && (
            <button
              onClick={() => {
                onClose();
                onNavigateToMatrix();
              }}
              className="px-4 py-2 rounded-full text-xs font-bold bg-white hover:bg-slate-100 text-purple-700 border border-purple-200 shadow-sm transition-all cursor-pointer flex items-center space-x-1.5"
            >
              <span>System Matrix</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </button>
          )}

          <button
            onClick={onClose}
            className="px-5 py-2 rounded-full text-xs font-bold bg-[#6941C6] hover:bg-[#53389E] text-white shadow-md shadow-purple-600/20 transition-all cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
