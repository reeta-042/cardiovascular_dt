import type { NavigatorScreenParams } from '@react-navigation/native';

export type AuthStackParamList = {
  Login: undefined;
  Register: undefined;
  PasswordReset: undefined;
};

export type OnboardingStackParamList = {
  LinkHospital: undefined;
  InitialConsent: undefined;
};

export type PatientHomeStackParamList = {
  PatientHome: undefined;
  PromotedScenarios: undefined;
  ScenarioDetail: { scenarioId: string; title?: string };
};

export type WearableStackParamList = {
  WearableDashboard: undefined;
  BleScanner: undefined;
  UploadHistory: undefined;
};

export type TrendsStackParamList = {
  VitalsTrends: undefined;
  AorticWaveform: undefined;
};

export type EhrStackParamList = {
  EhrRecords: undefined;
  EhrUpload: { patientId?: string; patientName?: string } | undefined;
  EhrManualEntry: { patientId?: string; patientName?: string } | undefined;
};

export type AssistantStackParamList = {
  WhatIf: undefined;
};

export type ProfileStackParamList = {
  Profile: undefined;
  Consent: undefined;
  AccessGrants: undefined;
  Sessions: undefined;
};

export type PatientTabsParamList = {
  HomeTab: NavigatorScreenParams<PatientHomeStackParamList>;
  WearableTab: NavigatorScreenParams<WearableStackParamList>;
  TrendsTab: NavigatorScreenParams<TrendsStackParamList>;
  EhrTab: NavigatorScreenParams<EhrStackParamList>;
  AssistantTab: NavigatorScreenParams<AssistantStackParamList>;
};

export type PatientRootParamList = {
  PatientTabs: NavigatorScreenParams<PatientTabsParamList>;
  ProfileStack: NavigatorScreenParams<ProfileStackParamList>;
};

export type TriageStackParamList = {
  TriageBoard: undefined;
  PatientDetail: { patientId: string; patientName?: string };
  LiveTelemetry: { patientId: string; patientName?: string };
  Dossier: { patientId: string; patientName?: string };
  ClinicianWhatIf: { patientId: string; patientName?: string };
  PatientAudit: { patientId: string; patientName?: string };
};

export type PatientsStackParamList = {
  HospitalPatients: undefined;
  CreatePatient: undefined;
  EhrIntakeForPatient: { patientId: string; patientName?: string };
  EhrUpload: { patientId?: string; patientName?: string } | undefined;
  EhrManualEntry: { patientId?: string; patientName?: string } | undefined;
};

export type ToolsStackParamList = {
  LinkCodes: undefined;
  DevicesAdmin: undefined;
  HospitalManagement: undefined;
};

export type DoctorTabsParamList = {
  TriageTab: NavigatorScreenParams<TriageStackParamList>;
  PatientsTab: NavigatorScreenParams<PatientsStackParamList>;
  ToolsTab: NavigatorScreenParams<ToolsStackParamList>;
  DoctorProfileTab: undefined;
};

export type DoctorRootParamList = {
  DoctorTabs: NavigatorScreenParams<DoctorTabsParamList>;
  ProfileStack: NavigatorScreenParams<ProfileStackParamList>;
};

export type RootStackParamList = {
  Auth: NavigatorScreenParams<AuthStackParamList>;
  Onboarding: NavigatorScreenParams<OnboardingStackParamList>;
  PatientRoot: NavigatorScreenParams<PatientRootParamList>;
  DoctorRoot: NavigatorScreenParams<DoctorRootParamList>;
};
