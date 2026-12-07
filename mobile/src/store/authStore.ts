import AsyncStorage from '@react-native-async-storage/async-storage';
import { create } from 'zustand';
import * as authApi from '../api/auth';
import * as usersApi from '../api/users';
import {
  clearTokens,
  hydrateTokens,
  persistTokens,
  getRefreshToken,
  onUnauthorized,
} from '../api/session';
import type { TokenResponse, User } from '../types/api';

const HOSPITAL_KEY = 'cardiotwin.active_hospital';
const PATIENT_KEY = 'cardiotwin.active_patient';

export type AuthStatus = 'loading' | 'signedOut' | 'signedIn';

interface AuthState {
  status: AuthStatus;
  user: User | null;
  activeHospitalId: string | null;
  patientId: string | null;
  error: string | null;
  bootstrap: () => Promise<void>;
  signIn: (tokens: TokenResponse) => Promise<void>;
  signOut: (callApi?: boolean) => Promise<void>;
  refreshUser: () => Promise<void>;
  setActiveHospital: (hospitalId: string) => void;
  setPatientId: (patientId: string) => void;
  linkHospital: (code: string) => Promise<void>;
}

async function loadPreferences(): Promise<{ hospitalId: string | null; patientId: string | null }> {
  try {
    const [hospitalId, patientId] = await Promise.all([
      AsyncStorage.getItem(HOSPITAL_KEY),
      AsyncStorage.getItem(PATIENT_KEY),
    ]);
    return { hospitalId, patientId };
  } catch {
    return { hospitalId: null, patientId: null };
  }
}

async function persistPreference(key: string, value: string | null): Promise<void> {
  try {
    if (value) await AsyncStorage.setItem(key, value);
    else await AsyncStorage.removeItem(key);
  } catch {
    // prefs are best-effort
  }
}

async function resolvePatientId(user: User, storedPatientId: string | null): Promise<string | null> {
  if (user.account_type === 'patient') return user.id;
  return storedPatientId;
}

async function resolveHospitalId(user: User, storedHospitalId: string | null): Promise<string | null> {
  const memberships = (user.memberships || []).filter((m) => m.status === 'active');
  if (storedHospitalId && memberships.some((m) => m.hospital_id === storedHospitalId)) {
    return storedHospitalId;
  }
  if (memberships.length > 0) return memberships[0].hospital_id;
  return storedHospitalId;
}

export const useAuthStore = create<AuthState>((set, get) => ({
  status: 'loading',
  user: null,
  activeHospitalId: null,
  patientId: null,
  error: null,

  bootstrap: async () => {
    set({ status: 'loading', error: null });
    await hydrateTokens();
    try {
      const user = await authApi.fetchMe();
      const stored = await loadPreferences();
      const patientId = await resolvePatientId(user, stored.patientId);
      const activeHospitalId = await resolveHospitalId(user, stored.hospitalId);
      set({ status: 'signedIn', user, patientId, activeHospitalId });
    } catch {
      set({ status: 'signedOut', user: null, patientId: null, activeHospitalId: null });
    }
  },

  signIn: async (tokens) => {
    await persistTokens(tokens.access_token, tokens.refresh_token);
    const stored = await loadPreferences();
    const patientId = await resolvePatientId(tokens.user, stored.patientId);
    const activeHospitalId = await resolveHospitalId(tokens.user, stored.hospitalId);
    set({ status: 'signedIn', user: tokens.user, patientId, activeHospitalId, error: null });
  },

  signOut: async (callApi = true) => {
    if (callApi) {
      try {
        const token = getRefreshToken();
        if (token) await authApi.logout(token);
      } catch {
        // best-effort logout
      }
    }
    await clearTokens();
    set({ status: 'signedOut', user: null, patientId: null, error: null });
  },

  refreshUser: async () => {
    try {
      const user = await authApi.fetchMe();
      const stored = await loadPreferences();
      set({
        user,
        patientId: await resolvePatientId(user, stored.patientId),
        activeHospitalId: await resolveHospitalId(user, stored.hospitalId),
      });
    } catch {
      // keep existing user on network failure
    }
  },

  setActiveHospital: (hospitalId) => {
    set({ activeHospitalId: hospitalId });
    void persistPreference(HOSPITAL_KEY, hospitalId);
  },

  setPatientId: (patientId) => {
    set({ patientId });
    void persistPreference(PATIENT_KEY, patientId);
  },

  linkHospital: async (code) => {
    const result = await usersApi.linkHospital(code);
    set({ patientId: result.patient_id, activeHospitalId: result.hospital_id });
    await Promise.all([
      persistPreference(PATIENT_KEY, result.patient_id),
      persistPreference(HOSPITAL_KEY, result.hospital_id),
    ]);
    // Membership is refreshed after the consent step so the onboarding stack
    // stays mounted until the patient finishes consent.
  },
}));

onUnauthorized(() => {
  void useAuthStore.getState().signOut(false);
});

export function isPatient(user: User | null): boolean {
  return !!user && user.account_type === 'patient';
}

export function primaryRole(user: User | null): string {
  if (!user) return 'guest';
  if (user.roles && user.roles.length > 0) return user.roles[0];
  if (user.memberships && user.memberships.length > 0) return user.memberships[0].role;
  return user.account_type;
}
