import { PermissionsAndroid, Platform } from 'react-native';

export interface BlePermissionResult {
  ok: boolean;
  message?: string;
}

/** Asks for the runtime permissions Android needs before a BLE scan. */
export async function ensureBlePermissions(): Promise<BlePermissionResult> {
  if (Platform.OS === 'web') {
    return { ok: false, message: 'Wearable capture is available in the iOS and Android app.' };
  }
  if (Platform.OS !== 'android') return { ok: true };

  const api = Number(Platform.Version);
  if (api >= 31) {
    const result = await PermissionsAndroid.requestMultiple([
      PermissionsAndroid.PERMISSIONS.BLUETOOTH_SCAN,
      PermissionsAndroid.PERMISSIONS.BLUETOOTH_CONNECT,
    ]);
    const scan = result[PermissionsAndroid.PERMISSIONS.BLUETOOTH_SCAN];
    const connect = result[PermissionsAndroid.PERMISSIONS.BLUETOOTH_CONNECT];
    if (scan === PermissionsAndroid.RESULTS.GRANTED && connect === PermissionsAndroid.RESULTS.GRANTED) {
      return { ok: true };
    }
    return {
      ok: false,
      message: 'Nearby-device permission is needed to find your wearable. Enable it in Settings and try again.',
    };
  }

  const granted = await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.ACCESS_FINE_LOCATION, {
    title: 'Find your wearable',
    message: 'Android uses location permission to scan for nearby Bluetooth devices.',
    buttonPositive: 'Allow',
    buttonNegative: 'Not now',
  });
  if (granted === PermissionsAndroid.RESULTS.GRANTED) return { ok: true };
  return {
    ok: false,
    message: 'Location permission is needed on this Android version to find Bluetooth devices.',
  };
}
