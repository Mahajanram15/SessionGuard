import {
  HealthResponse,
  DashboardStats,
  RiskResponse,
  ExplanationResponse,
  ModelStatusResponse,
  ProductListResponse,
  ProductDetailResponse,
  SearchResponse,
  SearchFilterResponse,
  CatalogResponse,
  CartItemResponse,
  CheckoutVerifyResponse,
  ApiTelemetryRecord,
  DomainApiResult,
  CourseListResponse,
  CourseDetailResponse,
  CourseSearchResponse,
  EnrollmentResponse,
  Phase1BenchmarkResponse,
  SessionFeaturesResponse,
  SessionApiCallsResponse,
  SessionReportResponse,
} from '../types';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '');

// ------------------------------------------------------------------------------
// 1. Existing System Health & Dashboard API Client
// ------------------------------------------------------------------------------

export const apiClient = {
  async getHealth(): Promise<HealthResponse> {
    const res = await fetch('/health');
    if (!res.ok) throw new Error('Health check failed');
    return res.json();
  },

  async getDashboardStats(): Promise<DashboardStats> {
    const res = await fetch(`${API_BASE}/dashboard/stats`);
    if (!res.ok) throw new Error('Failed to fetch dashboard statistics');
    return res.json();
  },

  async getRiskScore(sessionId: string): Promise<RiskResponse> {
    const res = await fetch(`${API_BASE}/risk/${encodeURIComponent(sessionId)}`);
    if (!res.ok) throw new Error(`Failed to fetch risk score for session ${sessionId}`);
    return res.json();
  },

  async getExplanation(sessionId: string): Promise<ExplanationResponse> {
    const res = await fetch(`${API_BASE}/explanation/${encodeURIComponent(sessionId)}`);
    if (!res.ok) throw new Error(`Failed to fetch explanation for session ${sessionId}`);
    return res.json();
  },

  async getModelStatus(): Promise<ModelStatusResponse> {
    const res = await fetch(`${API_BASE}/model/status`);
    if (!res.ok) throw new Error('Failed to fetch model status');
    return res.json();
  },

  async getPhase1Benchmark(sessionId: string): Promise<Phase1BenchmarkResponse> {
    const res = await fetch(`${API_BASE}/benchmark/phase1/${encodeURIComponent(sessionId)}`);
    if (!res.ok) {
      if (res.status === 404) {
        throw new Error(`Session ${sessionId} not found`);
      }
      throw new Error(`Failed to fetch Phase 1 benchmark for session ${sessionId}`);
    }
    return res.json();
  },

  async getSessionFeatures(sessionId: string): Promise<SessionFeaturesResponse> {
    const res = await fetch(`${API_BASE}/session/${encodeURIComponent(sessionId)}/features`);
    if (!res.ok) {
      if (res.status === 404) {
        throw new Error(`Session ${sessionId} not found`);
      }
      throw new Error(`Failed to fetch features for session ${sessionId}`);
    }
    return res.json();
  },

  async getSessionApiCalls(sessionId: string): Promise<SessionApiCallsResponse> {
    const res = await fetch(`${API_BASE}/session/${encodeURIComponent(sessionId)}/api-calls`);
    if (!res.ok) {
      if (res.status === 404) {
        throw new Error(`Session ${sessionId} not found`);
      }
      throw new Error(`Failed to fetch API calls for session ${sessionId}`);
    }
    return res.json();
  },

  async getSessionReport(sessionId: string, format: 'json' | 'markdown' = 'json'): Promise<SessionReportResponse | string> {
    const res = await fetch(`${API_BASE}/session/${encodeURIComponent(sessionId)}/report?format=${format}`);
    if (!res.ok) {
      if (res.status === 404) {
        throw new Error(`Session ${sessionId} not found`);
      }
      throw new Error(`Failed to generate report for session ${sessionId}`);
    }
    if (format === 'markdown') {
      return res.text();
    }
    return res.json();
  },

  async downloadSessionReport(sessionId: string, format: 'json' | 'markdown' = 'json'): Promise<void> {
    const res = await fetch(`${API_BASE}/session/${encodeURIComponent(sessionId)}/report?format=${format}`);
    if (!res.ok) {
      if (res.status === 404) {
        throw new Error(`Session ${sessionId} not found`);
      }
      throw new Error(`Failed to download report for session ${sessionId}`);
    }
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.style.display = 'none';
    a.href = url;
    a.download = format === 'markdown' ? `crosstrace-report-${sessionId}.md` : `crosstrace-report-${sessionId}.json`;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
  },
};


// ------------------------------------------------------------------------------
// 2. Instrumented Application Domain API Client (Experiment B)
// Captures timing and structural metadata for genuine application traffic.
// PRIVACY: Never stores query values, payload values, auth tokens, or PII.
// ------------------------------------------------------------------------------

export interface AppApiClientOptions {
  apiBase?: string;
  getSessionId?: () => string | null;
  onTelemetryEmitted?: (record: ApiTelemetryRecord) => void;
}

export interface AppApiClient {
  getProducts(params?: { category?: string; page?: number; page_size?: number }): Promise<DomainApiResult<ProductListResponse>>;
  getProductDetails(id: string): Promise<DomainApiResult<ProductDetailResponse>>;
  search(q: string, limit?: number): Promise<DomainApiResult<SearchResponse>>;
  filterSearch(filter: string, sort?: string): Promise<DomainApiResult<SearchFilterResponse>>;
  getCatalog(category?: string): Promise<DomainApiResult<CatalogResponse>>;
  addCartItem(itemId: string, quantity: number): Promise<DomainApiResult<CartItemResponse>>;
  verifyCheckout(shippingMethod: string, currency: string): Promise<DomainApiResult<CheckoutVerifyResponse>>;
  getCourses(params?: { category?: string; difficulty?: string; page?: number; page_size?: number }): Promise<DomainApiResult<CourseListResponse>>;
  getCourseDetails(id: string): Promise<DomainApiResult<CourseDetailResponse>>;
  searchCourses(q: string, limit?: number): Promise<DomainApiResult<CourseSearchResponse>>;
  enrollCourse(courseId: string, planType?: string, learnerName?: string): Promise<DomainApiResult<EnrollmentResponse>>;
}

/**
 * Creates an instrumented domain API client.
 * Calls application endpoints and emits privacy-preserving telemetry to POST /api/api-requests.
 */
export function createAppApiClient(options: AppApiClientOptions = {}): AppApiClient {
  const base = (options.apiBase || API_BASE).replace(/\/+$/, '');
  const getSessionId = options.getSessionId || (() => null);

  // In-flight promise cache for concurrent identical idempotent GET requests
  const inFlightGetRequests = new Map<string, Promise<DomainApiResult<any>>>();

  /**
   * Internal helper executing network dispatch and telemetry emission.
   */
  async function executeNetworkAndTelemetry<T>(
    method: 'GET' | 'POST',
    endpointPath: string,
    fullUrl: string,
    paramKeys: string[],
    payloadKeys: string[],
    bodyStr: string | undefined,
    requestSizeBytes: number
  ): Promise<DomainApiResult<T>> {
    // Capture active session ID at the beginning of domain request (before await)
    const initiatingSessionId = getSessionId();

    const t0 = performance.now();
    const clientTimestamp = Date.now();
    let statusCode = 0;
    let responseSizeBytes = 0;
    let resultData: T | null = null;
    let resultError: Error | null = null;

    try {
      const headers: Record<string, string> = {};
      if (bodyStr) {
        headers['Content-Type'] = 'application/json';
      }

      const response = await fetch(fullUrl, {
        method,
        headers,
        body: bodyStr,
      });

      statusCode = response.status;

      // Extract response size safely if available
      const cl = response.headers.get('content-length');
      if (cl && !isNaN(parseInt(cl, 10))) {
        responseSizeBytes = parseInt(cl, 10);
      }

      const responseText = await response.text();
      if (!responseSizeBytes && responseText) {
        responseSizeBytes = new Blob([responseText]).size;
      }

      if (response.ok) {
        try {
          resultData = JSON.parse(responseText) as T;
        } catch {
          resultData = null;
        }
      } else {
        resultError = new Error(`Domain request to ${endpointPath} failed with HTTP ${statusCode}: ${responseText}`);
      }
    } catch (err: any) {
      statusCode = 0; // Network failure or dropped connection
      resultError = err instanceof Error ? err : new Error(String(err));
    } finally {
      const responseTimeMs = Math.round((performance.now() - t0) * 100) / 100;

      // Emit API Telemetry ONLY if initiating session is still the active session
      const currentSessionId = getSessionId();
      if (
        initiatingSessionId &&
        initiatingSessionId.trim().length > 0 &&
        initiatingSessionId === currentSessionId
      ) {
        const telemetryRecord: ApiTelemetryRecord = {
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

        // Submit via direct fetch() to /api/api-requests (NON-RECURSIVE)
        sendTelemetryRecord(base, telemetryRecord)
          .then(() => {
            options.onTelemetryEmitted?.(telemetryRecord);
          })
          .catch((tErr) => {
            console.warn('[Telemetry] API access log emission failed:', tErr);
          });
      }
    }

    return {
      data: resultData,
      error: resultError,
      status: statusCode,
      responseTimeMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  }

  /**
   * Internal helper executing domain HTTP requests and logging sanitized telemetry.
   * Telemetry submission is strictly isolated to prevent recursive instrumentation loops.
   */
  async function executeDomainRequest<T>(
    method: 'GET' | 'POST',
    path: string,
    queryParams?: Record<string, any>,
    bodyPayload?: Record<string, any>
  ): Promise<DomainApiResult<T>> {
    // 1. Normalize endpoint path (without query parameters)
    const cleanPath = path.startsWith('/') ? path : `/${path}`;
    const endpointPath = cleanPath.startsWith('/api') ? cleanPath : `/api${cleanPath}`;

    // 2. Extract parameter names ONLY (privacy safeguard)
    const paramKeys = queryParams ? Object.keys(queryParams).sort() : [];

    // 3. Extract payload field names ONLY (privacy safeguard)
    const payloadKeys = bodyPayload ? Object.keys(bodyPayload).sort() : [];

    // 4. Construct canonical request URL with sorted parameter keys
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
      if (qs) {
        fullUrl += `?${qs}`;
      }
    }

    // 5. In-flight deduplication for identical concurrent idempotent GET requests
    if (method === 'GET') {
      const cacheKey = fullUrl;
      const existing = inFlightGetRequests.get(cacheKey);
      if (existing) {
        return existing as Promise<DomainApiResult<T>>;
      }

      const requestPromise = (async () => {
        try {
          return await executeNetworkAndTelemetry<T>(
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

    // 6. Serialize request payload if POST (non-GET requests never deduplicated)
    let bodyStr: string | undefined = undefined;
    let requestSizeBytes = 0;
    if (bodyPayload && method === 'POST') {
      bodyStr = JSON.stringify(bodyPayload);
      requestSizeBytes = new Blob([bodyStr]).size;
    }

    return executeNetworkAndTelemetry<T>(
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
    async getProducts(params = {}) {
      return executeDomainRequest<ProductListResponse>('GET', '/products', params);
    },

    async getProductDetails(id: string) {
      return executeDomainRequest<ProductDetailResponse>('GET', '/products/details', { id });
    },

    async search(q: string, limit = 10) {
      return executeDomainRequest<SearchResponse>('GET', '/search', { q, limit });
    },

    async filterSearch(filter: string, sort = 'relevance') {
      return executeDomainRequest<SearchFilterResponse>('GET', '/search/filter', { filter, sort });
    },

    async getCatalog(category?: string) {
      return executeDomainRequest<CatalogResponse>('GET', '/catalog', category ? { category } : undefined);
    },

    async addCartItem(itemId: string, quantity = 1) {
      return executeDomainRequest<CartItemResponse>('POST', '/cart/items', undefined, {
        item_id: itemId,
        quantity,
      });
    },

    async verifyCheckout(shippingMethod = 'standard', currency = 'USD') {
      return executeDomainRequest<CheckoutVerifyResponse>('POST', '/checkout/verify', undefined, {
        shipping_method: shippingMethod,
        currency,
      });
    },

    async getCourses(params = {}) {
      return executeDomainRequest<CourseListResponse>('GET', '/courses', params);
    },

    async getCourseDetails(id: string) {
      return executeDomainRequest<CourseDetailResponse>('GET', '/courses/details', { id });
    },

    async searchCourses(q: string, limit = 10) {
      return executeDomainRequest<CourseSearchResponse>('GET', '/courses/search', { q, limit });
    },

    async enrollCourse(courseId: string, planType = 'free', learnerName = 'Demo Learner') {
      return executeDomainRequest<EnrollmentResponse>('POST', '/courses/enroll', undefined, {
        course_id: courseId,
        plan_type: planType,
        learner_name: learnerName,
      });
    },
  };
}

/**
 * Direct non-recursive dispatcher to POST /api/api-requests.
 * NEVER passes through executeDomainRequest to avoid infinite loops.
 */
async function sendTelemetryRecord(apiBase: string, record: ApiTelemetryRecord): Promise<void> {
  const telemetryEndpoint = `${apiBase}/api-requests`;
  const res = await fetch(telemetryEndpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(record),
  });
  if (!res.ok) {
    throw new Error(`Telemetry ingestion failed with HTTP ${res.status}`);
  }
}
