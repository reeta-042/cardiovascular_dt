import { queryString, request } from './client';
import type {
  Hospital,
  LinkCode,
  Patient,
  PatientListResponse,
  TriageResponse,
} from '../types/api';

export function listHospitals(): Promise<Hospital[]> {
  return request('/hospitals');
}

export function getHospital(hospitalId: string): Promise<Hospital> {
  return request('/hospitals/' + hospitalId);
}

export function getHospitalSummary(hospitalId: string): Promise<Record<string, unknown>> {
  return request('/hospitals/' + hospitalId + '/summary');
}

export function getHospitalSettings(hospitalId: string): Promise<Record<string, unknown>> {
  return request('/hospitals/' + hospitalId + '/settings');
}

export function updateHospitalSettings(hospitalId: string, settings: Record<string, unknown>): Promise<Record<string, unknown>> {
  return request('/hospitals/' + hospitalId + '/settings', { method: 'PATCH', body: settings });
}

export function listMembers(hospitalId: string): Promise<Array<Record<string, unknown>>> {
  return request('/hospitals/' + hospitalId + '/members');
}

export function inviteMember(hospitalId: string, body: { email: string; role: string; full_name?: string }): Promise<Record<string, unknown>> {
  return request('/hospitals/' + hospitalId + '/members/invitations', { method: 'POST', body });
}

export function updateMember(hospitalId: string, userId: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
  return request('/hospitals/' + hospitalId + '/members/' + userId, { method: 'PATCH', body });
}

export function removeMember(hospitalId: string, userId: string): Promise<{ status: string }> {
  return request('/hospitals/' + hospitalId + '/members/' + userId, { method: 'DELETE' });
}

export function listHospitalPatients(hospitalId: string, limit = 100): Promise<PatientListResponse> {
  return request('/hospitals/' + hospitalId + '/patients' + queryString({ limit }));
}

export function createHospitalPatient(hospitalId: string, body: Record<string, unknown>): Promise<Patient> {
  return request('/hospitals/' + hospitalId + '/patients', { method: 'POST', body });
}

export function getTriage(
  hospitalId: string,
  params: {
    assignedToMe?: boolean;
    alertOnly?: boolean;
    riskCategory?: string;
    doctorId?: string;
    limit?: number;
    offset?: number;
  } = {},
): Promise<TriageResponse> {
  return request('/hospitals/' + hospitalId + '/triage' + queryString({
    assigned_to_me: params.assignedToMe,
    alert_only: params.alertOnly,
    risk_category: params.riskCategory,
    doctor_id: params.doctorId,
    limit: params.limit,
    offset: params.offset,
  }));
}

export function listLinkCodes(hospitalId: string): Promise<LinkCode[]> {
  return request('/hospitals/' + hospitalId + '/link-codes');
}

export function createLinkCode(
  hospitalId: string,
  body: { doctor_id?: string; max_uses?: number; ttl_days?: number },
): Promise<LinkCode> {
  return request('/hospitals/' + hospitalId + '/link-codes', { method: 'POST', body });
}

export function revokeLinkCode(hospitalId: string, codeId: string): Promise<{ status: string }> {
  return request('/hospitals/' + hospitalId + '/link-codes/' + codeId, { method: 'DELETE' });
}
