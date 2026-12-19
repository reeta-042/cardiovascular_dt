import { queryString, request } from './client';
import type {
  AccessGrant,
  AnalysisResponse,
  ChartResponse,
  ClinicalRecord,
  ConsentInfo,
  Dossier,
  Observation,
  Patient,
  PromotedScenario,
  SensorUpload,
  TrendsResponse,
} from '../types/api';

export function getPatient(patientId: string): Promise<Patient> {
  return request('/patients/' + patientId);
}

export function updatePatient(patientId: string, body: Record<string, unknown>): Promise<Patient> {
  return request('/patients/' + patientId, { method: 'PATCH', body });
}

export function assignDoctor(patientId: string, doctorId: string | null): Promise<Patient> {
  return request('/patients/' + patientId + '/assign-doctor', {
    method: 'PATCH',
    body: { doctor_id: doctorId },
  });
}

export function getAnalysis(patientId: string): Promise<AnalysisResponse> {
  return request('/patients/' + patientId + '/analysis');
}

export function getReports(patientId: string): Promise<{
  report: AnalysisResponse['report'];
  fusion: Record<string, unknown> | null;
  twin_state: Record<string, unknown> | null;
  promoted_scenarios: PromotedScenario[];
}> {
  return request('/patients/' + patientId + '/reports');
}

export function listRecords(patientId: string, limit = 50): Promise<{ records: ClinicalRecord[]; count: number }> {
  return request('/patients/' + patientId + '/records' + queryString({ limit }));
}

export function listObservations(patientId: string, limit = 50): Promise<{ observations: Observation[]; count: number }> {
  return request('/patients/' + patientId + '/observations' + queryString({ limit }));
}

export function getTrends(
  patientId: string,
  window: '24h' | '7d' | '30d',
  resolution: 'hourly' | 'daily',
): Promise<TrendsResponse> {
  return request('/patients/' + patientId + '/vitals/trends' + queryString({ window, resolution }));
}

export function getDossier(patientId: string): Promise<Dossier> {
  return request('/patients/' + patientId + '/cardiologist-dossier');
}

export function getAudit(patientId: string, limit = 100): Promise<{ entries: Record<string, unknown>[]; count: number }> {
  return request('/patients/' + patientId + '/audit' + queryString({ limit }));
}

export function listSensorUploads(patientId: string, limit = 50): Promise<{ uploads: SensorUpload[]; count: number }> {
  return request('/patients/' + patientId + '/sensor-uploads' + queryString({ limit }));
}

export function getConsent(patient: Patient): ConsentInfo {
  return {
    patient_id: patient.patient_id,
    consent_status: patient.consent_status,
    retention_policy: patient.retention_policy,
    updated_at: patient.updated_at,
  };
}

export function setConsent(
  patientId: string,
  body: { consent_status: string; retention_policy: string; consent_version?: string },
): Promise<ConsentInfo> {
  return request('/patients/' + patientId + '/consent', { method: 'POST', body });
}

export function listAccessGrants(patientId: string): Promise<{ grants: AccessGrant[]; count: number }> {
  return request('/patients/' + patientId + '/access-grants');
}

export function createAccessGrant(
  patientId: string,
  body: { email?: string; user_id?: string; scope: 'read' | 'write' | 'full' },
): Promise<AccessGrant> {
  return request('/patients/' + patientId + '/access-grants', { method: 'POST', body });
}

export function deleteAccessGrant(patientId: string, grantId: string): Promise<{ status: string }> {
  return request('/patients/' + patientId + '/access-grants/' + grantId, { method: 'DELETE' });
}

export function exportPatient(patientId: string): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/export');
}

export function createEhrRecord(body: {
  patient_id: string;
  structured_static: Record<string, unknown>;
  context?: Record<string, unknown>;
  source?: string;
  measurement_timestamp?: number;
}): Promise<ClinicalRecord> {
  return request('/ehr/records', { method: 'POST', body: { ...body, source: body.source || 'ehr_endpoint' } });
}

export function createEhrPrior(patientId: string, recordId?: string): Promise<Record<string, unknown>> {
  return request('/ehr/priors', {
    method: 'POST',
    body: { patient_id: patientId, record_id: recordId },
  });
}

export function uploadEhrDocument(
  patientId: string,
  file: { uri: string; name: string; type: string },
  extras: { context?: Record<string, unknown>; measurement_timestamp?: number; record_id?: string } = {},
): Promise<ClinicalRecord> {
  const form = new FormData();
  form.append('patient_id', patientId);
  form.append('file', file as unknown as Blob);
  if (extras.context) form.append('context', JSON.stringify(extras.context));
  if (extras.measurement_timestamp) form.append('measurement_timestamp', String(extras.measurement_timestamp));
  if (extras.record_id) form.append('record_id', extras.record_id);
  return request('/ehr/records', { method: 'POST', formData: form });
}

export function predict(patientId: string, recordId?: string): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/predict', {
    method: 'POST',
    body: recordId ? { record_id: recordId } : {},
  });
}

export function getChart(patientId: string, chartId: string): Promise<ChartResponse> {
  return request('/patients/' + patientId + '/charts/' + chartId);
}

export function listPromotedScenarios(
  patientId: string,
  audience: { forPatient?: boolean; forCardiologist?: boolean } = {},
): Promise<PromotedScenario[]> {
  return request('/patients/' + patientId + '/what-if/promoted' + queryString({
    for_patient: audience.forPatient,
    for_cardiologist: audience.forCardiologist,
  }));
}

export function getCarePlan(patientId: string): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/care-plan');
}

export function getTimeline(patientId: string, limit = 200): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/timeline' + queryString({ limit }));
}

export function acknowledgeDossierPdf(
  patientId: string,
  digest: string,
): Promise<{ status: string; sha256: string; timestamp: number }> {
  return request('/patients/' + patientId + '/cardiologist-dossier/pdf/' + encodeURIComponent(digest) + '/acknowledge', {
    method: 'POST',
  });
}

export interface AppointmentRecord {
  appointment_id: string;
  patient_id: string;
  scheduled_for?: number;
  follow_up_in_days?: number;
  status: string;
  reason?: string;
  notes?: string;
  created_at?: number;
  [key: string]: unknown;
}

export function listAppointments(
  patientId: string,
  status?: 'scheduled' | 'completed' | 'missed' | 'cancelled',
): Promise<{ appointments: AppointmentRecord[]; count: number } | AppointmentRecord[]> {
  return request('/patients/' + patientId + '/appointments' + queryString({ status }));
}

export function createAppointment(
  patientId: string,
  body: { follow_up_in_days?: number; auto_queue_reminder?: boolean; reason?: string; notes?: string },
): Promise<AppointmentRecord> {
  return request('/patients/' + patientId + '/appointments', { method: 'POST', body });
}
