import * as SecureStore from 'expo-secure-store';

const ACCESS_KEY = 'cardiosynx.access_token';
const REFRESH_KEY = 'cardiosynx.refresh_token';

let accessToken: string | null = null;
let refreshToken: string | null = null;
let hydrated = false;
const unauthorizedListeners = new Set<() => void>();

export async function hydrateTokens(): Promise<void> {
  if (hydrated) return;
  hydrated = true;
  try {
    const [access, refresh] = await Promise.all([
      SecureStore.getItemAsync(ACCESS_KEY),
      SecureStore.getItemAsync(REFRESH_KEY),
    ]);
    accessToken = access;
    refreshToken = refresh;
  } catch {
    accessToken = null;
    refreshToken = null;
  }
}

export function getAccessToken(): string | null {
  return accessToken;
}

export function getRefreshToken(): string | null {
  return refreshToken;
}

export async function persistTokens(access: string, refresh: string): Promise<void> {
  accessToken = access;
  refreshToken = refresh;
  try {
    await Promise.all([
      SecureStore.setItemAsync(ACCESS_KEY, access),
      SecureStore.setItemAsync(REFRESH_KEY, refresh),
    ]);
  } catch {
    // Persistence failure should not break the active session.
  }
}

export async function clearTokens(): Promise<void> {
  accessToken = null;
  refreshToken = null;
  try {
    await Promise.all([
      SecureStore.deleteItemAsync(ACCESS_KEY),
      SecureStore.deleteItemAsync(REFRESH_KEY),
    ]);
  } catch {
    // ignore
  }
}

export function onUnauthorized(listener: () => void): () => void {
  unauthorizedListeners.add(listener);
  return () => unauthorizedListeners.delete(listener);
}

export function emitUnauthorized(): void {
  unauthorizedListeners.forEach((listener) => {
    try {
      listener();
    } catch {
      // ignore listener errors
    }
  });
}
