import React, { useState, useMemo } from 'react';
import {
  Layers,
  Search,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Cpu,
} from 'lucide-react';
import { SessionFeaturesResponse } from '../types';

interface BehavioralFeaturesViewerProps {
  featuresData: SessionFeaturesResponse | null;
  loading: boolean;
  error: string | null;
}

export const BehavioralFeaturesViewer: React.FC<BehavioralFeaturesViewerProps> = ({
  featuresData,
  loading,
  error,
}) => {
  const [selectedCategory, setSelectedCategory] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [modelUsedOnly, setModelUsedOnly] = useState<boolean>(false);
  const [isExpanded, setIsExpanded] = useState<boolean>(true);

  const categories = useMemo(() => {
    if (!featuresData?.features) return [];
    const set = new Set<string>();
    featuresData.features.forEach((f) => set.add(f.category));
    return Array.from(set).sort();
  }, [featuresData]);

  const filteredFeatures = useMemo(() => {
    if (!featuresData?.features) return [];
    return featuresData.features.filter((f) => {
      // Category filter
      if (selectedCategory !== 'ALL' && f.category !== selectedCategory) {
        return false;
      }
      // Model-used filter
      if (modelUsedOnly && !f.is_model_used) {
        return false;
      }
      // Search query filter
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchKey = f.key.toLowerCase().includes(q);
        const matchLabel = f.label.toLowerCase().includes(q);
        const matchDesc = f.description.toLowerCase().includes(q);
        if (!matchKey && !matchLabel && !matchDesc) return false;
      }
      return true;
    });
  }, [featuresData, selectedCategory, modelUsedOnly, searchQuery]);

  if (loading) {
    return (
      <div className="p-5 rounded-xl glass-panel border border-border/80 text-slate-400 text-xs flex items-center space-x-2">
        <div className="w-4 h-4 border-2 border-primary-500 border-t-transparent rounded-full animate-spin" />
        <span>Loading all 76 behavioral feature metrics...</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center space-x-2">
        <AlertCircle className="w-4 h-4 shrink-0" />
        <span>{error}</span>
      </div>
    );
  }

  if (!featuresData) return null;

  const { total_features_count, available_features_count, active_model } = featuresData;

  return (
    <div className="rounded-xl glass-panel border border-border/80 overflow-hidden">
      {/* Header */}
      <div className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-border/60">
        <div className="flex items-center space-x-2.5">
          <div className="w-8 h-8 rounded-lg bg-primary-500/10 border border-primary-500/20 flex items-center justify-center text-primary-400">
            <Layers className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Complete Behavioral Feature Vector
              </span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-primary-500/15 text-primary-300 border border-primary-500/30">
                {available_features_count} / {total_features_count} Available
              </span>
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Comprehensive 76-metric matrix. Distinguishes active model-used inputs from diagnostic observables. Missing modalities are explicitly flagged as Unavailable.
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-2 self-end sm:self-center">
          <span className="text-[11px] font-mono text-slate-400 px-2 py-1 rounded bg-surface border border-border/60">
            Active: <strong className="text-slate-200">{active_model}</strong>
          </span>
          <button
            type="button"
            onClick={() => setIsExpanded(!isExpanded)}
            className="p-1.5 rounded-lg bg-surface hover:bg-surface-elevated text-slate-400 hover:text-white transition-colors cursor-pointer border border-border/50"
            title={isExpanded ? 'Collapse section' : 'Expand section'}
          >
            {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {isExpanded && (
        <div className="p-4 space-y-4">
          {/* Controls: Search, Category Filters, Model-Used Toggle */}
          <div className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-2.5 items-stretch sm:items-center justify-between">
              {/* Search input */}
              <div className="relative flex-1">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  placeholder="Filter by feature name, key, or category..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full bg-surface/80 border border-border/70 rounded-lg pl-9 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-primary-500/70 font-mono"
                />
              </div>

              {/* Model-used toggle */}
              <button
                type="button"
                onClick={() => setModelUsedOnly(!modelUsedOnly)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono font-medium flex items-center space-x-1.5 transition-colors cursor-pointer border ${
                  modelUsedOnly
                    ? 'bg-purple-500/20 text-purple-300 border-purple-500/40'
                    : 'bg-surface hover:bg-surface-elevated text-slate-400 hover:text-slate-200 border-border/60'
                }`}
              >
                <Cpu className="w-3.5 h-3.5" />
                <span>Model-Used Only</span>
              </button>
            </div>

            {/* Category Pills */}
            <div className="flex flex-wrap gap-1.5 text-xs font-mono">
              <button
                type="button"
                onClick={() => setSelectedCategory('ALL')}
                className={`px-2.5 py-1 rounded-md transition-colors cursor-pointer ${
                  selectedCategory === 'ALL'
                    ? 'bg-primary-600 text-white font-bold'
                    : 'bg-surface hover:bg-surface-elevated text-slate-400 hover:text-slate-200 border border-border/50'
                }`}
              >
                All (76)
              </button>
              {categories.map((cat) => {
                const count = featuresData.features.filter((f) => f.category === cat).length;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setSelectedCategory(cat)}
                    className={`px-2.5 py-1 rounded-md transition-colors cursor-pointer ${
                      selectedCategory === cat
                        ? 'bg-primary-600 text-white font-bold'
                        : 'bg-surface hover:bg-surface-elevated text-slate-400 hover:text-slate-200 border border-border/50'
                    }`}
                  >
                    {cat} ({count})
                  </button>
                );
              })}
            </div>
          </div>

          {/* Features Grid */}
          {filteredFeatures.length > 0 ? (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 max-h-96 overflow-y-auto pr-1">
              {filteredFeatures.map((feat) => {
                const isAvail = feat.is_available && feat.value !== null;

                return (
                  <div
                    key={feat.key}
                    className={`p-3 rounded-lg border transition-all ${
                      feat.is_model_used
                        ? 'bg-surface/90 border-purple-500/30 hover:border-purple-500/60'
                        : 'bg-surface/60 border-border/60 hover:border-border'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-1.5 mb-1.5">
                      <span className="text-xs font-semibold text-slate-200 truncate" title={feat.label}>
                        {feat.label}
                      </span>
                      <div className="flex items-center space-x-1 shrink-0">
                        {feat.is_model_used ? (
                          <span className="px-1.5 py-0.2 rounded text-[9px] font-mono font-bold bg-purple-500/20 text-purple-300 border border-purple-500/40">
                            Model Used
                          </span>
                        ) : (
                          <span className="px-1.5 py-0.2 rounded text-[9px] font-mono text-slate-400 bg-surface border border-border/50">
                            Diagnostic
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="flex items-baseline justify-between mb-1.5">
                      <span className="text-[10px] font-mono text-slate-400">{feat.category}</span>
                      {isAvail ? (
                        <span className="text-sm font-bold font-mono text-white">
                          {feat.value?.toFixed(3)}{' '}
                          {feat.unit && <span className="text-[10px] font-normal text-slate-400">{feat.unit}</span>}
                        </span>
                      ) : (
                        <span className="text-[11px] font-mono font-semibold px-2 py-0.5 rounded bg-slate-800/80 text-slate-500 border border-slate-700/60">
                          Unavailable
                        </span>
                      )}
                    </div>

                    <p className="text-[10px] text-slate-400 leading-tight line-clamp-2" title={feat.description}>
                      {feat.description}
                    </p>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="p-6 rounded-lg bg-surface/40 border border-border/50 text-center text-slate-500 text-xs italic">
              No behavioral features match the selected filter criteria.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
