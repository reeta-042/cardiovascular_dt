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

export function runWhatIf(
  patientId: string,
  changes: Array<{ parameter: string; mode: 'set' | 'change'; value: number | boolean }>,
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
