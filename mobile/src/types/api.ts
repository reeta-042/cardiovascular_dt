export type AccountType = 'patient' | 'staff';
export type BpCategory =
  | 'Normal'
  | 'Elevated'
  | 'Hypertension Stage 1'
  | 'Hypertension Stage 2'
  | 'Hypertensive Crisis'
  | 'Unclassified';

export interface Membership {
  hospital_id: string;
  hospital_name?: string | null;
  role: string;
  status: string;
}

export interface User {
  id: string;
  email: string;
  full_name?: string | null;
  account_type: AccountType | string;
  status: string;
  email_verified: boolean;
  mfa_enabled: boolean;
  memberships: Membership[];
  roles: string[];
  created_at?: number | null;
  updated_at?: number | null;
  last_login_at?: number | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: 'bearer';
  expires_in: number;
  refresh_token: string;
  user: User;
}

export interface SessionInfo {
  id: string;
  family_id: string;
  issued_at: number;
  expires_at: number;
  revoked_at?: number | null;
  ip_address?: string | null;
  user_agent?: string | null;
  device_metadata: Record<string, unknown>;
  active: boolean;
}

export interface Hospital {
  hospital_id: string;
  name: string;
  status: string;
  role?: string | null;
  created_at?: number | null;
  settings: Record<string, unknown>;
}

export interface Patient {
  patient_id: string;
  hospital_id?: string | null;
  assigned_doctor_id?: string | null;
  external_id?: string | null;
  full_name?: string | null;
  date_of_birth?: string | null;
  sex?: string | null;
  consent_status: string;
  retention_policy: string;
  created_at?: number | null;
  updated_at?: number | null;
  deleted_at?: number | null;
}

export interface PatientListResponse {
  patients: Patient[];
  count: number;
}

export interface TriageItem {
  patient_id: string;
  hospital_id: string;
  full_name?: string | null;
  external_id?: string | null;
  assigned_doctor_id?: string | null;
  assigned_doctor_name?: string | null;
  risk_category: string;
  has_emergency_alert: boolean;
  alert_reasons: string[];
  latest_sbp?: number | null;
  latest_dbp?: number | null;
  latest_hr?: number | null;
  latest_map?: number | null;
  last_observation_time?: number | null;
  days_since_last_reading?: number | null;
  created_at?: number | null;
}

export interface TriageResponse {
  hospital_id: string;
  total_patients: number;
  crisis_count: number;
  stage_2_count: number;
  stage_1_count: number;
  elevated_count: number;
  normal_count: number;
  unknown_count: number;
  emergency_alert_count: number;
  patients: TriageItem[];
  count: number;
}

export interface ReportField {
  value: number | string | null;
  validated?: boolean;
  unit?: string;
  lo?: number;
  hi?: number;
  std?: number;
  interval_level?: number;
  reason?: string;
  [key: string]: unknown;
}

export interface Report {
  patient_id: string;
  generated_from_timestamp: number;
  generated_from_timestamp_iso: string;
  model_version: string;
  theta: Record<string, ReportField>;
  dynamics: Record<string, unknown>;
  pressure: Record<string, ReportField>;
  clinical: Record<string, unknown>;
  summary: string;
  clinician_summary: {
    text: string;
    hemodynamic_assessment?: {
      vascular_resistance_category?: string;
      arterial_compliance_category?: string;
      is_plausible?: boolean;
      model_error_rmse_mmhg?: number;
    };
    [key: string]: unknown;
  };
  patient_summary: {
    reading_level?: string;
    bp_category: BpCategory | string;
    status_text: string;
    guidance: {
      diet?: unknown;
      activity?: unknown;
      monitoring?: unknown;
    };
    red_flags: string[];
    has_emergency_alert: boolean;
  };
  notes?: string[];
}

export interface Prognosis {
  status: 'ready' | 'not_ready' | string;
  progression_probability?: number | null;
  visits_used?: number | null;
  history_caveat?: string | null;
  reason?: string | null;
  note?: string | null;
  [key: string]: unknown;
}

export interface Observation {
  patient_id?: string;
  timestamp?: number;
  capture_start_us?: number;
  theta_mean?: number[];
  quality?: number;
  source?: string;
  [key: string]: unknown;
}

export interface AnalysisResponse {
  api_version: string;
  patient_id: string;
  report: Report | null;
  twin_state: Record<string, unknown> | null;
  event_count: number;
  prognosis: Prognosis;
  validation_status: Record<string, unknown>;
}

export interface TrendPoint {
  timestamp: number;
  label: string;
  sbp_mean?: number | null;
  sbp_min?: number | null;
  sbp_max?: number | null;
  dbp_mean?: number | null;
  dbp_min?: number | null;
  dbp_max?: number | null;
  map_mean?: number | null;
  map_min?: number | null;
  map_max?: number | null;
  hr_mean?: number | null;
  hr_min?: number | null;
  hr_max?: number | null;
}

export interface TrendsResponse {
  patient_id: string;
  window: '24h' | '7d' | '30d' | string;
  resolution: 'hourly' | 'daily' | string;
  summary: {
    total_observations: number;
    sbp_mean?: number | null;
    dbp_mean?: number | null;
    map_mean?: number | null;
    hr_mean?: number | null;
  };
  trends: TrendPoint[];
}

export interface ChartSeries {
  name?: string;
  x?: number[];
  y?: number[];
  [key: string]: unknown;
}

export interface ChartResponse {
  chart_id: string;
  patient_id: string;
  term: string;
  hypothetical: boolean;
  labels: string[];
  series: ChartSeries[];
  units: Record<string, string>;
  metadata: Record<string, unknown>;
}

export interface ClinicalRecord {
  record_id?: string;
  patient_id?: string;
  source?: string;
  measurement_timestamp?: number | null;
  quality?: { record_quality?: number; field_conflicts?: string[]; missing_fields?: string[]; [key: string]: unknown };
  structured_static?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SensorUpload {
  upload_id: string;
  patient_id?: string;
  device_id?: string | null;
  status?: string;
  created_at?: number;
  [key: string]: unknown;
}

export interface Device {
  device_id: string;
  hospital_id: string;
  patient_id?: string | null;
  label?: string | null;
  firmware?: string | null;
  model?: string | null;
  status: string;
  paired_at?: number | null;
  revoked_at?: number | null;
  last_seen_at?: number | null;
  metadata: Record<string, unknown>;
  created_at?: number | null;
  updated_at?: number | null;
}

export interface LinkCode {
  code_id: string;
  code: string;
  hospital_id: string;
  created_by_user_id?: string | null;
  doctor_id?: string | null;
  max_uses?: number | null;
  use_count: number;
  expires_at: number;
  revoked_at?: number | null;
  qr_payload: string;
  created_at: number;
}

export interface WhatIfScenario {
  scenario_id: string;
  patient_id: string;
  status: string;
  hypothetical: boolean;
  applied_changes: Array<Record<string, unknown>>;
  baseline: Record<string, unknown>;
  scenario: Record<string, unknown>;
  explanation: string;
  chart_id: string;
  warnings: string[];
  validation_status: Record<string, unknown>;
}

export interface PromotedScenario {
  scenario_id: string;
  patient_id: string;
  status: string;
  hypothetical: boolean;
  clinician_notes?: string | null;
  promoted_to_patient?: boolean;
  promoted_to_cardiologist?: boolean;
  promoted_at?: number | null;
  result?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface AssistantMessage {
  patient_id: string;
  type: string;
  text: string;
  action?: Record<string, unknown> | null;
  report?: Record<string, unknown> | null;
  scenario_id?: string | null;
  chart_id?: string | null;
  validation_status: Record<string, unknown>;
}

export interface ConsentInfo {
  patient_id: string;
  consent_status: string;
  retention_policy: string;
  consent_version?: string | null;
  expires_at?: number | null;
  updated_at?: number | null;
}

export interface AccessGrant {
  grant_id: string;
  patient_id: string;
  grantee_user_id: string;
  grantee_email?: string | null;
  scope: string;
  status: string;
  expires_at?: number | null;
  created_at?: number | null;
}

export interface Dossier {
  dossier_version?: string;
  generated_at?: number;
  patient?: Record<string, unknown>;
  hemodynamics?: Record<string, any>;
  compliance?: Record<string, any>;
  diurnal_dynamics?: Record<string, any>;
  ptt_dynamics?: Record<string, any>;
  ehr_correlates?: Record<string, any>;
  promoted_scenarios?: PromotedScenario[];
  guidelines?: Record<string, any>;
  specialist_consult_narrative?: Record<string, any>;
  [key: string]: unknown;
}

export interface ApiErrorBody {
  stage: string;
  code: string;
  message: string;
  details?: Record<string, unknown>;
}
