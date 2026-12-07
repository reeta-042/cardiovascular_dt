import { request } from './client';
import type { User } from '../types/api';

export interface LinkHospitalResult {
  status: string;
  patient_id: string;
  hospital_id: string;
  assigned_doctor_id?: string | null;
  message: string;
}

export function linkHospital(code: string): Promise<LinkHospitalResult> {
  return request('/users/me/link-hospital', {
    method: 'POST',
    body: { code: code.trim().toUpperCase() },
  });
}

export function updateMe(full_name: string): Promise<User> {
  return request('/users/me', { method: 'PATCH', body: { full_name } });
}
