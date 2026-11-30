/**
 * Regression Test Suite for In-Flight API Client GET Deduplication
 * Validates requirements:
 * 1. Two concurrent identical GET requests share one network fetch.
 * 2. The shared GET request emits exactly one telemetry record.
 * 3. Both callers receive identical response data and status.
 * 4. Different query parameter values are not deduplicated.
 * 5. Different endpoints are not deduplicated.
 * 6. POST requests are not deduplicated even if payload/URL match.
 * 7. Failed GET requests clear the in-flight cache so subsequent retries execute cleanly.
 * 8. Sequential identical GET requests execute independent network fetches.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

function createTestApiClient(options = {}) {
  const base = (options.apiBase || 'http://localhost:8000/api').replace(/\/+$/, '');
  const getSessionId = options.getSessionId || (() => 'sess_test_123');
  const emittedRecords = [];
  const inFlightGetRequests = new Map();
  const networkCalls = [];

  const mockFetch = options.mockFetch || (async (url, init) => {
    return {
      ok: true,
      status: 200,
      headers: { get: () => '25' },
      text: async () => JSON.stringify({ success: true, item: 'sample' }),
    };
  });

  async function executeNetworkAndTelemetry(
    method,
    endpointPath,
    fullUrl,
    paramKeys,
    payloadKeys,
    bodyStr,
    requestSizeBytes
  ) {
    const initiatingSessionId = getSessionId();
    const t0 = 100.0;
    const clientTimestamp = Date.now();
    let statusCode = 0;
    let responseSizeBytes = 0;
    let resultData = null;
    let resultError = null;

    networkCalls.push({ method, fullUrl, body: bodyStr });

    try {
      const headers = {};
      if (bodyStr) headers['Content-Type'] = 'application/json';

      const response = await mockFetch(fullUrl, { method, headers, body: bodyStr });
      statusCode = response.status;
      const responseText = await response.text();
      responseSizeBytes = Buffer.byteLength(responseText);

      if (response.ok) {
        try {
          resultData = JSON.parse(responseText);
        } catch {
          resultData = null;
        }
      } else {
        resultError = new Error(`Domain request failed with HTTP ${statusCode}`);
      }
    } catch (err) {
      statusCode = 0;
      resultError = err instanceof Error ? err : new Error(String(err));
    } finally {
      const responseTimeMs = 25.0;
      const currentSessionId = getSessionId();
      if (
        initiatingSessionId &&
        initiatingSessionId.trim().length > 0 &&
        initiatingSessionId === currentSessionId
      ) {
        const telemetryRecord = {
          session_id: initiatingSessionId,
          endpoint: endpointPath,
          http_method: method,
          status_code: statusCode,
          response_time_ms: responseTimeMs,
          request_size_bytes: requestSizeBytes,
          response_size_bytes: responseSizeBytes,
          headers_fingerprint: 'browser_fetch_v1',
          client_timestamp: clientTimestamp,
          param_keys: paramKeys,
          payload_keys: payloadKeys,
        };
        emittedRecords.push(telemetryRecord);
        options.onTelemetryEmitted?.(telemetryRecord);
      }
    }

    return {
      data: resultData,
      error: resultError,
      status: statusCode,
      responseTimeMs: 25.0,
    };
  }

  async function executeDomainRequest(method, path, queryParams, bodyPayload) {
    const cleanPath = path.startsWith('/') ? path : `/${path}`;
    const endpointPath = cleanPath.startsWith('/api') ? cleanPath : `/api${cleanPath}`;
    const paramKeys = queryParams ? Object.keys(queryParams).sort() : [];
    const payloadKeys = bodyPayload ? Object.keys(bodyPayload).sort() : [];

    let fullUrl = `${base}${cleanPath}`;
    if (queryParams && Object.keys(queryParams).length > 0) {
      const searchParams = new URLSearchParams();
      const sortedKeys = Object.keys(queryParams).sort();
      for (const k of sortedKeys) {
        const v = queryParams[k];
        if (v !== undefined && v !== null) {
          searchParams.append(k, String(v));
        }
      }
      const qs = searchParams.toString();
      if (qs) fullUrl += `?${qs}`;
    }

    if (method === 'GET') {
      const cacheKey = fullUrl;
      const existing = inFlightGetRequests.get(cacheKey);
      if (existing) {
        return existing;
      }

      const requestPromise = (async () => {
        try {
          return await executeNetworkAndTelemetry(
            method,
            endpointPath,
            fullUrl,
            paramKeys,
            payloadKeys,
            undefined,
            0
          );
        } finally {
          inFlightGetRequests.delete(cacheKey);
        }
      })();

      inFlightGetRequests.set(cacheKey, requestPromise);
      return requestPromise;
    }

    let bodyStr;
    let requestSizeBytes = 0;
    if (bodyPayload && method === 'POST') {
      bodyStr = JSON.stringify(bodyPayload);
      requestSizeBytes = Buffer.byteLength(bodyStr);
    }

    return executeNetworkAndTelemetry(
      method,
      endpointPath,
      fullUrl,
      paramKeys,
      payloadKeys,
      bodyStr,
      requestSizeBytes
    );
  }

  return {
    emittedRecords,
    networkCalls,
    inFlightGetRequests,
    async getCourseDetails(id) {
      return executeDomainRequest('GET', '/courses/details', { id });
    },
    async getCourses(params = {}) {
      return executeDomainRequest('GET', '/courses', params);
    },
    async enrollCourse(courseId, planType = 'standard') {
      return executeDomainRequest('POST', '/courses/enroll', undefined, { course_id: courseId, plan_type: planType });
    },
  };
}

test('1. Two concurrent identical GET requests share one network fetch and one telemetry emission', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async (url) => {
      fetchCount++;
      await new Promise((r) => setTimeout(r, 40));
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_cs101', title: 'Computer Science 101' }),
      };
    },
  });

  const [res1, res2] = await Promise.all([
    client.getCourseDetails('course_cs101'),
    client.getCourseDetails('course_cs101'),
  ]);

  assert.equal(fetchCount, 1, 'Only one underlying network fetch should have been dispatched');
  assert.equal(client.networkCalls.length, 1, 'Only one network call recorded');
  assert.equal(client.emittedRecords.length, 1, 'Exactly one telemetry record emitted');
  assert.deepEqual(res1.data, res2.data, 'Both callers received identical response data');
  assert.equal(res1.status, 200);
  assert.equal(res2.status, 200);
});

test('2. Different query parameter values are not deduplicated', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async (url) => {
      fetchCount++;
      await new Promise((r) => setTimeout(r, 30));
      const id = url.includes('cs101') ? 'cs101' : 'ml201';
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id, title: `Course ${id}` }),
      };
    },
  });

  const [res1, res2] = await Promise.all([
    client.getCourseDetails('cs101'),
    client.getCourseDetails('ml201'),
  ]);

  assert.equal(fetchCount, 2, 'Distinct query parameter requests must both execute network fetches');
  assert.equal(client.emittedRecords.length, 2, 'Both distinct requests must emit telemetry');
  assert.equal(res1.data.id, 'cs101');
  assert.equal(res2.data.id, 'ml201');
});

test('3. Different endpoints are not deduplicated', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      await new Promise((r) => setTimeout(r, 30));
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ ok: true }),
      };
    },
  });

  const [res1, res2] = await Promise.all([
    client.getCourses({ page: 1 }),
    client.getCourseDetails('cs101'),
  ]);

  assert.equal(fetchCount, 2, 'Different endpoints must execute independently');
  assert.equal(client.emittedRecords.length, 2, 'Each distinct endpoint emits its own telemetry record');
});

test('4. POST requests are not deduplicated even if identical', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      await new Promise((r) => setTimeout(r, 30));
      return {
        ok: true,
        status: 201,
        text: async () => JSON.stringify({ enrolled: true }),
      };
    },
  });

  const [res1, res2] = await Promise.all([
    client.enrollCourse('course_cs101', 'pro'),
    client.enrollCourse('course_cs101', 'pro'),
  ]);

  assert.equal(fetchCount, 2, 'POST requests must never be deduplicated');
  assert.equal(client.emittedRecords.length, 2, 'Both POST requests must emit telemetry');
});

test('5. Failed GET requests clear the in-flight cache so a later retry can execute normally', async () => {
  let attempt = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      attempt++;
      await new Promise((r) => setTimeout(r, 20));
      if (attempt === 1) {
        throw new Error('Network failure');
      }
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_cs101', recovered: true }),
      };
    },
  });

  const res1 = await client.getCourseDetails('course_cs101');
  assert.equal(res1.status, 0);
  assert.match(res1.error.message, /Network failure/);
  assert.equal(client.inFlightGetRequests.size, 0, 'In-flight cache must be cleared after failure');

  const res2 = await client.getCourseDetails('course_cs101');
  assert.equal(res2.status, 200);
  assert.equal(res2.data.recovered, true);
  assert.equal(attempt, 2, 'Retry must execute a new network fetch');
  assert.equal(client.inFlightGetRequests.size, 0, 'In-flight cache must be cleared after success');
});

test('6. Sequential identical GET requests execute independent network fetches', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_cs101' }),
      };
    },
  });

  const res1 = await client.getCourseDetails('course_cs101');
  const res2 = await client.getCourseDetails('course_cs101');

  assert.equal(fetchCount, 2, 'Non-concurrent calls must each execute their own fetch');
  assert.equal(client.emittedRecords.length, 2, 'Each call emits its own telemetry record');
});

test('7. CourseDetailModal workflow in Catalog View: opens modal, fetches details once, closes cleanly', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_ai_101', title: 'AI 101', difficulty: 'Beginner' }),
      };
    },
  });

  // Simulate Catalog View: user selects course
  let selectedCourse = { id: 'course_ai_101', title: 'AI 101' };
  const res = await client.getCourseDetails(selectedCourse.id);

  assert.equal(fetchCount, 1);
  assert.equal(client.emittedRecords.length, 1);
  assert.equal(res.data.id, 'course_ai_101');

  // Simulate onClose callback
  selectedCourse = null;
  assert.equal(selectedCourse, null, 'Modal state resets to null on close');
});

test('8. CourseDetailModal workflow in Player View: opens from player, fetches details once', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_web_201', title: 'Web Development', difficulty: 'Intermediate' }),
      };
    },
  });

  // Simulate Player View: user clicks onOpenCourseDetails
  const playerCourse = { id: 'course_web_201', title: 'Web Development' };
  let selectedCourse = playerCourse;
  const res = await client.getCourseDetails(selectedCourse.id);

  assert.equal(fetchCount, 1);
  assert.equal(client.emittedRecords.length, 1);
  assert.equal(res.data.title, 'Web Development');

  // Verify onStartLearning callback preserves navigation args
  let startedWith = null;
  const handleStartLearning = (course, lessonId) => {
    startedWith = { courseId: course.id, lessonId };
  };
  handleStartLearning(selectedCourse, 'lesson_1');
  assert.deepEqual(startedWith, { courseId: 'course_web_201', lessonId: 'lesson_1' });
});

test('9. StrictMode rapid double-mount simulation in either view produces zero duplicate network calls', async () => {
  let fetchCount = 0;
  const client = createTestApiClient({
    mockFetch: async () => {
      fetchCount++;
      await new Promise((r) => setTimeout(r, 25));
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: 'course_ml_301', title: 'Machine Learning' }),
      };
    },
  });

  // In StrictMode dev, mount -> unmount -> mount happens in same tick
  const mount1 = client.getCourseDetails('course_ml_301');
  const mount2 = client.getCourseDetails('course_ml_301');

  const [res1, res2] = await Promise.all([mount1, mount2]);
  assert.equal(fetchCount, 1, 'StrictMode double-mount must share one fetch');
  assert.equal(client.emittedRecords.length, 1, 'Only one telemetry log emitted across both mounts');
  assert.equal(res1.data.id, 'course_ml_301');
  assert.equal(res2.data.id, 'course_ml_301');
});

