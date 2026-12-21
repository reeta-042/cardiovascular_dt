import { API_BASE_URL, appVersion, requestTimeoutMs } from '../config';
import {
  clearTokens,
  emitUnauthorized,
  getAccessToken,
  getRefreshToken,
  persistTokens,
} from './session';
import type { ApiErrorBody } from '../types/api';

export class ApiError extends Error {
  stage: string;
  code: string;
  details: Record<string, unknown>;
  status: number;

  constructor(status: number, body: Partial<ApiErrorBody> & { message?: string }) {
    super(body.message || 'Request failed');
    this.name = 'ApiError';
    this.status = status;
    this.stage = body.stage || 'request';
    this.code = body.code || 'request_failed';
    this.details = body.details || {};
  }
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH' | 'PUT' | 'DELETE';
  body?: unknown;
  rawBody?: Uint8Array | ArrayBuffer;
  formData?: FormData;
  auth?: boolean;
  headers?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
}

let refreshPromise: Promise<boolean> | null = null;

async function refreshSession(): Promise<boolean> {
  if (refreshPromise) return refreshPromise;
  const token = getRefreshToken();
  if (!token) return false;
  refreshPromise = (async () => {
    try {
      const response = await fetchWithTimeout(API_BASE_URL + '/auth/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          refresh_token: token,
          device_metadata: { platform: 'expo', app_version: appVersion },
        }),
      }, requestTimeoutMs);
      if (!response.ok) return false;
      const data = (await response.json()) as { access_token: string; refresh_token: string };
      await persistTokens(data.access_token, data.refresh_token);
      return true;
    } catch {
      return false;
    }
  })();
  try {
    return await refreshPromise;
  } finally {
    refreshPromise = null;
  }
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener('abort', () => controller.abort());
  }
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let payload: any = null;
  try {
    payload = await response.json();
  } catch {
    // non-JSON error
  }
  const body = payload && payload.error ? payload.error : payload || {};
  return new ApiError(response.status, {
    stage: body.stage,
    code: body.code,
    message: body.message || 'Request failed (' + response.status + ')',
    details: body.details,
  });
}

async function execute(path: string, options: RequestOptions): Promise<Response> {
  const url = path.startsWith('http') ? path : API_BASE_URL + path;
  const headers: Record<string, string> = { Accept: 'application/json', ...options.headers };
  if (options.rawBody !== undefined) {
    if (!headers['Content-Type']) headers['Content-Type'] = 'application/octet-stream';
  } else if (options.body !== undefined && !options.formData) {
    headers['Content-Type'] = 'application/json';
  }
  const token = getAccessToken();
  if (options.auth !== false && token) {
    headers.Authorization = 'Bearer ' + token;
  }
  const init: RequestInit = {
    method: options.method || 'GET',
    headers,
  };
  if (options.rawBody !== undefined) init.body = options.rawBody as unknown as BodyInit;
  else if (options.formData) init.body = options.formData;
  else if (options.body !== undefined) init.body = JSON.stringify(options.body);
  return fetchWithTimeout(url, init, options.timeoutMs || requestTimeoutMs, options.signal);
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  let response = await execute(path, options);

  if (response.status === 401 && options.auth !== false && getRefreshToken()) {
    const refreshed = await refreshSession();
    if (refreshed) {
      response = await execute(path, options);
    }
    if (!response.ok && response.status === 401) {
      await clearTokens();
      emitUnauthorized();
      throw await parseError(response);
    }
  }

  if (!response.ok) {
    throw await parseError(response);
  }
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  if (!text) return undefined as T;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) return JSON.parse(text) as T;
  return text as unknown as T;
}

export function queryString(params: Record<string, string | number | boolean | undefined | null>): string {
  const parts: string[] = [];
  Object.entries(params).forEach(([key, value]) => {
    if (value === undefined || value === null || value === '') return;
    parts.push(encodeURIComponent(key) + '=' + encodeURIComponent(String(value)));
  });
  return parts.length ? '?' + parts.join('&') : '';
}
