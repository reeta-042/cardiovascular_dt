import Constants from 'expo-constants';
import { Platform } from 'react-native';

function trimTrailingSlash(value: string): string {
  return value.replace(/\/+$/, '');
}

function defaultApiBase(): string {
  const configured = process.env.EXPO_PUBLIC_API_BASE_URL;
  if (configured) return trimTrailingSlash(configured);
  // Android emulators reach the host loopback through 10.0.2.2.
  if (Platform.OS === 'android') return 'https://cardiovascular-dt.onrender.com';
  return 'https://cardiovascular-dt.onrender.com';
}

function defaultWsBase(): string {
  const configured = process.env.EXPO_PUBLIC_WS_BASE_URL;
  if (configured) return trimTrailingSlash(configured);
  return defaultApiBase().replace(/^http/, 'ws');
}

export const API_BASE_URL = defaultApiBase();
export const WS_BASE_URL = defaultWsBase();

export const APP_NAME = 'CardioSynX';
export const DEEP_LINK_PREFIX = 'cardiosynx://';

export const appVersion =
  (Constants.expoConfig && Constants.expoConfig.version) || '1.0.0';

export const requestTimeoutMs = 20000;
