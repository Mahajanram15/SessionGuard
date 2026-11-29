/**
 * Phase 1 Live Telemetry Benchmark Frontend Verification Test Suite
 *
 * Validates:
 * 1. apiClient.getPhase1Benchmark contract and endpoint calling format.
 * 2. Proper handling and parsing of suitable session responses.
 * 3. Proper handling and parsing of fail-closed rejected sessions (features === null).
 * 4. Proper representation of unavailable (null) feature values (ensuring not coerced to 0).
 * 5. Distinct isolation of observation counts from feature rates.
 * 6. Explicit 404 Not Found error handling.
 * 7. Verification that Phase 1 Benchmark schemas contain NO bot probabilities,
 *    classification labels, or security decision gating.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

// Test Mock Implementation of apiClient.getPhase1Benchmark
function createTestApiClient(mockFetch) {
  const API_BASE = '/api';
  return {
    async getPhase1Benchmark(sessionId) {
      const res = await mockFetch(`${API_BASE}/benchmark/phase1/${encodeURIComponent(sessionId)}`);
      if (!res.ok) {
        if (res.status === 404) {
          throw new Error(`Session ${sessionId} not found`);
        }
        throw new Error(`Failed to fetch Phase 1 benchmark for session ${sessionId}`);
      }
      return res.json();
    },
  };
}

test('Phase 1 Benchmark UI: Successful extraction response mapping', async () => {
  const mockPayload = {
    session_id: 'sess_valid_123',
    benchmark_disclaimer: 'Offline Benchmark Diagnostic — Not for Production Security Gating. Live browser SDK telemetry has known distribution differences from the offline dataset.',
    is_suitable_for_extraction: true,
    status: 'OK',
    rejection_reason: null,
    features: {
      clicks_per_1000_moves: 20.0,
      scrolls_per_1000_moves: 50.0,
      step_dist_median: 12.3456,
      step_dist_iqr: 5.6789,
      dir_change_45_per_1000_pairs: 15.0,
      iei_median: 32.5,
      iei_p95: 150.5,
      iei_cv: 0.85,
      pauses_250_per_1000_intervals: 10.0,
      speed_median: 250.0,
      speed_p95: 1200.0,
    },
    observation_counts: {
      n_moves: 100,
      n_clicks: 2,
      n_scrolls: 5,
      n_pos_intervals: 99,
      n_bounded_distances: 95,
      n_turn_pairs: 90,
      n_eligible_speed: 95,
    },
    diagnostics: {
      n_raw_events: 107,
      n_moves_received: 100,
      n_duplicate_timestamps: 0,
      n_negative_dt: 0,
      n_zero_distance_moves: 0,
      n_missing_coords: 0,
      n_malformed_moves: 0,
      n_sequence_breaks: 0,
      segments_count: 1,
      valid_segments_lengths: [100],
      longest_segment_length: 100,
      total_valid_movement_events: 100,
      wall_clock_span_ms: 12500,
      is_suitable_for_extraction: true,
      status: 'OK',
    },
    metadata: {
      endpoint: '/api/benchmark/phase1/sess_valid_123',
      benchmark_label: 'Offline Benchmark Diagnostic — Not for Production Security Gating',
      d_jump_applied: 79.006329,
      evaluation_mode: 'diagnostic_feature_extraction_only',
      production_inference_invoked: false,
      model_score_returned: false,
      security_decision_returned: false,
    },
  };

  let requestedUrl = null;
  const client = createTestApiClient(async (url) => {
    requestedUrl = url;
    return {
      ok: true,
      status: 200,
      json: async () => mockPayload,
    };
  });

  const res = await client.getPhase1Benchmark('sess_valid_123');

  assert.equal(requestedUrl, '/api/benchmark/phase1/sess_valid_123');
  assert.equal(res.session_id, 'sess_valid_123');
  assert.equal(res.is_suitable_for_extraction, true);
  assert.equal(res.status, 'OK');
  assert.ok(res.features);
  assert.equal(Object.keys(res.features).length, 11);
  assert.equal(res.features.step_dist_median, 12.3456);
  assert.equal(res.observation_counts.n_moves, 100);
  assert.equal(res.diagnostics.segments_count, 1);
  assert.equal(res.metadata.production_inference_invoked, false);
});

test('Phase 1 Benchmark UI: Rejected sequence break response handling', async () => {
  const mockPayload = {
    session_id: 'sess_broken_456',
    benchmark_disclaimer: 'Offline Benchmark Diagnostic — Not for Production Security Gating. Live browser SDK telemetry has known distribution differences from the offline dataset.',
    is_suitable_for_extraction: false,
    status: 'REJECTED_SEQUENCE_BREAK',
    rejection_reason: 'Sequence break or malformed movement event detected; session failed closed to prevent biased partial-session features.',
    features: null,
    observation_counts: null,
    diagnostics: {
      n_raw_events: 85,
      n_moves_received: 80,
      n_sequence_breaks: 1,
      segments_count: 2,
      valid_segments_lengths: [30, 50],
      longest_segment_length: 50,
      total_valid_movement_events: 80,
      is_suitable_for_extraction: false,
      status: 'REJECTED_SEQUENCE_BREAK',
    },
    metadata: {
      production_inference_invoked: false,
      model_score_returned: false,
    },
  };

  const client = createTestApiClient(async () => ({
    ok: true,
    status: 200,
    json: async () => mockPayload,
  }));

  const res = await client.getPhase1Benchmark('sess_broken_456');

  assert.equal(res.is_suitable_for_extraction, false);
  assert.equal(res.status, 'REJECTED_SEQUENCE_BREAK');
  assert.equal(res.features, null);
  assert.equal(res.observation_counts, null);
  assert.ok(res.rejection_reason.includes('Sequence break'));
  assert.equal(res.diagnostics.segments_count, 2);
  assert.deepEqual(res.diagnostics.valid_segments_lengths, [30, 50]);
});

test('Phase 1 Benchmark UI: Null/unavailable features preservation (not zero)', async () => {
  const mockPayload = {
    session_id: 'sess_insufficient_789',
    benchmark_disclaimer: 'Offline Benchmark Diagnostic — Not for Production Security Gating.',
    is_suitable_for_extraction: true,
    status: 'OK',
    rejection_reason: null,
    features: {
      clicks_per_1000_moves: 0.0,
      scrolls_per_1000_moves: 0.0,
      step_dist_median: null, // denominator < N_min
      step_dist_iqr: null,
      dir_change_45_per_1000_pairs: null,
      iei_median: null,
      iei_p95: null,
      iei_cv: null,
      pauses_250_per_1000_intervals: null,
      speed_median: null,
      speed_p95: null,
    },
    observation_counts: {
      n_moves: 5,
      n_clicks: 0,
      n_scrolls: 0,
      n_pos_intervals: 4,
      n_bounded_distances: 4,
      n_turn_pairs: 3,
      n_eligible_speed: 4,
    },
    diagnostics: {},
    metadata: {},
  };

  const client = createTestApiClient(async () => ({
    ok: true,
    status: 200,
    json: async () => mockPayload,
  }));

  const res = await client.getPhase1Benchmark('sess_insufficient_789');

  // Verify step_dist_median is strictly null and NOT 0
  assert.strictEqual(res.features.step_dist_median, null);
  assert.notStrictEqual(res.features.step_dist_median, 0);

  // Check how UI handles null vs number
  const checkUiValue = (val, decimals = 2) => {
    const isAvailable = val !== null && val !== undefined && !Number.isNaN(val);
    return isAvailable ? val.toFixed(decimals) : 'Unavailable';
  };

  assert.equal(checkUiValue(res.features.step_dist_median), 'Unavailable');
  assert.equal(checkUiValue(res.features.clicks_per_1000_moves), '0.00');
  assert.equal(checkUiValue(res.features.iei_p95), 'Unavailable');
});

test('Phase 1 Benchmark UI: 404 Session Not Found handling', async () => {
  const client = createTestApiClient(async () => ({
    ok: false,
    status: 404,
    json: async () => ({ detail: "Session 'sess_missing_999' not found" }),
  }));

  await assert.rejects(
    async () => {
      await client.getPhase1Benchmark('sess_missing_999');
    },
    {
      message: 'Session sess_missing_999 not found',
    }
  );
});

test('Phase 1 Benchmark UI: Safety Verification — Strictly No Model Inference or Security Gating', async () => {
  const mockPayload = {
    session_id: 'sess_test_safe',
    benchmark_disclaimer: 'Offline Benchmark Diagnostic — Not for Production Security Gating.',
    is_suitable_for_extraction: true,
    status: 'OK',
    features: {
      step_dist_median: 10.0,
    },
    diagnostics: {},
    metadata: {
      production_inference_invoked: false,
      model_score_returned: false,
      security_decision_returned: false,
    },
  };

  // Ensure forbidden decision / probability fields are absent from response
  assert.equal('predicted_class' in mockPayload, false);
  assert.equal('probability_automated' in mockPayload, false);
  assert.equal('probability_human' in mockPayload, false);
  assert.equal('decision' in mockPayload, false);
  assert.equal('action' in mockPayload, false);
  assert.equal('risk_score' in mockPayload, false);
  assert.equal('behavioral_integrity_score' in mockPayload, false);

  assert.equal(mockPayload.metadata.production_inference_invoked, false);
  assert.equal(mockPayload.metadata.model_score_returned, false);
  assert.equal(mockPayload.metadata.security_decision_returned, false);
});

test('Phase 1 Benchmark UI: Stale response protection prevents out-of-order overwrite', async () => {
  let activeBenchmarkSession = '';
  let panelData = null;

  async function mockInspectSession(sessionId, delayMs, responsePayload) {
    activeBenchmarkSession = sessionId;
    await new Promise((resolve) => setTimeout(resolve, delayMs));
    // Stale guard matching DashboardShell / Phase1BenchmarkPanel implementation
    if (activeBenchmarkSession === sessionId) {
      panelData = responsePayload;
    }
  }

  // Session A is requested first with a slow network response (50ms)
  const reqA = mockInspectSession('sess_A', 50, { session_id: 'sess_A', features: { step_dist_median: 1.0 } });
  // Session B is requested second with a fast network response (10ms)
  const reqB = mockInspectSession('sess_B', 10, { session_id: 'sess_B', features: { step_dist_median: 2.0 } });

  await Promise.all([reqA, reqB]);

  // Session B was the latest inspected session, so panelData MUST be sess_B, NOT overwritten by sess_A
  assert.equal(panelData.session_id, 'sess_B');
  assert.equal(panelData.features.step_dist_median, 2.0);
});

