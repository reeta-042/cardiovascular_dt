import { queryString, request } from './client';
import type {
  AssistantMessage,
  ChartResponse,
  PromotedScenario,
  WhatIfScenario,
} from '../types/api';

export function sendAssistantMessage(patientId: string, text: string): Promise<AssistantMessage> {
  return request('/assistant/messages', {
    method: 'POST',
    body: { patient_id: patientId, text, include_explanation: true },
  });
}

export interface CheckInResponse {
  decision: 'ask' | 'urgent' | 'defer' | 'discuss';
  text: string;
  question?: { field: string; text: string } | null;
  next_step?: string;
  reason?: string;
  topic?: string;
}

export function sendCheckIn(
  patientId: string,
  body: { topic: 'diet' | 'activity' | 'medication'; answers?: Record<string, unknown>; age?: number; skipped?: string[] },
): Promise<CheckInResponse> {
  return request('/patients/' + patientId + '/assistant/check-in', {
    method: 'POST',
    body: { topic: body.topic, answers: body.answers || {}, age: body.age, skipped: body.skipped || [] },
  });
}

export function sendAgentRequest(patientId: string, text: string): Promise<AssistantMessage> {
  return request('/patients/' + patientId + '/agent/request', {
    method: 'POST',
    body: { text },
  });
}

export function runWhatIf(
  patientId: string,
  changes: { parameter: string; mode: 'set' | 'change'; value: number | boolean }[],
  combineWithPrevious = false,
): Promise<WhatIfScenario> {
  return request('/patients/' + patientId + '/what-if', {
    method: 'POST',
    body: { changes, combine_with_previous: combineWithPrevious },
  });
}

export function getScenario(patientId: string, scenarioId: string): Promise<PromotedScenario> {
  return request('/patients/' + patientId + '/what-if/' + scenarioId);
}

export function deleteScenario(patientId: string, scenarioId: string): Promise<{ status: string }> {
  return request('/patients/' + patientId + '/what-if/' + scenarioId, { method: 'DELETE' });
}

export function promoteScenario(
  patientId: string,
  scenarioId: string,
  body: { share_with_patient: boolean; share_with_cardiologist: boolean; clinician_notes?: string },
): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/what-if/' + scenarioId + '/promote', { method: 'POST', body });
}

export function getPromotedScenarios(
  patientId: string,
  audience: 'patient' | 'cardiologist',
): Promise<PromotedScenario[]> {
  return request('/patients/' + patientId + '/what-if/promoted' + queryString({
    for_patient: audience === 'patient',
    for_cardiologist: audience === 'cardiologist',
  }));
}

export function getScenarioChart(patientId: string, chartId: string): Promise<ChartResponse> {
  return request('/patients/' + patientId + '/charts/' + chartId);
}
