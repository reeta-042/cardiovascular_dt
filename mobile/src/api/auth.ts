import { request } from './client';
import type { SessionInfo, TokenResponse, User } from '../types/api';
import { appVersion } from '../config';
import { Platform } from 'react-native';

const deviceMetadata = {
  platform: Platform.OS + '-expo',
  app_version: appVersion,
  device_name: 'CardioSynX mobile',
};

export function login(email: string, password: string): Promise<TokenResponse> {
  return request<TokenResponse>('/auth/login', {
    method: 'POST',
    auth: false,
    body: { email, password, device_metadata: deviceMetadata },
  });
}

export function register(input: {
  email: string;
  password: string;
  full_name?: string;
  account_type: 'patient' | 'staff';
  hospital_name?: string;
}): Promise<TokenResponse> {
  return request<TokenResponse>('/auth/register', {
    method: 'POST',
    auth: false,
    body: { ...input, device_metadata: deviceMetadata },
  });
}

export function requestPasswordReset(email: string): Promise<{ message: string; reset_token?: string; warning?: string }> {
  return request('/auth/password/reset/request', {
    method: 'POST',
    auth: false,
    body: { email },
  });
}

export function confirmPasswordReset(token: string, new_password: string): Promise<{ status: string; message?: string }> {
  return request('/auth/password/reset/confirm', {
    method: 'POST',
    auth: false,
    body: { token, new_password },
  });
}

export function listSessions(): Promise<{ sessions: SessionInfo[] }> {
  return request('/auth/sessions');
}

export function revokeSession(sessionId: string): Promise<SessionInfo> {
  return request('/auth/sessions/' + sessionId, { method: 'DELETE' });
}

export function logout(refreshToken: string): Promise<{ status: string }> {
  return request('/auth/logout', {
    method: 'POST',
    body: { refresh_token: refreshToken },
  });
}

export function fetchMe(): Promise<User> {
  return request('/users/me');
}
