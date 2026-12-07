import React, { useEffect, useState } from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import { CameraView, useCameraPermissions } from 'expo-camera';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { ApiError } from '../../api/client';
import { extractLinkCode, useDeepLinkStore } from '../../store/deepLinkStore';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, Card, Screen, TextField } from '../../components/ui';
import type { OnboardingStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<OnboardingStackParamList, 'LinkHospital'>;

export function LinkHospitalScreen({ navigation }: Props) {
  const linkHospital = useAuthStore((s) => s.linkHospital);
  const pendingCode = useDeepLinkStore((s) => s.pendingCode);
  const setPendingCode = useDeepLinkStore((s) => s.setPendingCode);
  const [permission, requestPermission] = useCameraPermissions();
  const [code, setCode] = useState('');
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (pendingCode) {
      setCode(pendingCode);
      setPendingCode(null);
    }
  }, [pendingCode, setPendingCode]);

  const mutation = useMutation({
    mutationFn: (value: string) => linkHospital(value),
    onSuccess: () => {
      setScanning(false);
      navigation.navigate('InitialConsent');
    },
    onError: (err) => {
      if (err instanceof ApiError) {
        const messages: Record<string, string> = {
          invalid_code: 'That link code does not exist. Ask your clinic for a new code.',
          code_expired: 'That link code has expired. Ask your clinic for a new code.',
          code_revoked: 'That link code was revoked. Ask your clinic for a new code.',
          code_exhausted: 'That link code has already been used. Ask your clinic for a new code.',
        };
        setError(messages[err.code] || err.message);
      } else {
        setError('Could not link the hospital. Check your connection.');
      }
    },
  });

  const submit = () => {
    setError(null);
    const cleaned = code.trim().toUpperCase();
    if (!cleaned) {
      setError('Enter the link code from your clinic.');
      return;
    }
    mutation.mutate(cleaned);
  };

  const onScanned = (result: { data: string }) => {
    const extracted = extractLinkCode(result.data) || result.data.trim().toUpperCase();
    setCode(extracted);
    setScanning(false);
    mutation.mutate(extracted);
  };

  return (
    <Screen>
      <View style={{ marginTop: spacing.lg, marginBottom: spacing.lg }}>
        <AppText variant="title">Link your hospital</AppText>
        <AppText variant="body" color={colors.muted} style={{ marginTop: 6, lineHeight: 22 }}>
          Scan the QR code your care team shows you, or type the CT-XXXXXX link code they gave you. Linking connects
          your wearable readings to your clinical record.
        </AppText>
      </View>

      {scanning ? (
        <Card style={{ padding: 0, overflow: 'hidden', marginBottom: spacing.md }}>
          <View style={{ height: 300, backgroundColor: '#000' }}>
            {permission && permission.granted ? (
              <CameraView
                style={{ flex: 1 }}
                facing="back"
                barcodeScannerSettings={{ barcodeTypes: ['qr'] }}
                onBarcodeScanned={onScanned}
              />
            ) : (
              <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', padding: spacing.lg }}>
                <AppText variant="body" color={colors.white} style={{ textAlign: 'center' }}>
                  Camera access is needed to scan hospital QR codes.
                </AppText>
                <Button label="Allow camera" onPress={requestPermission} style={{ marginTop: spacing.md }} />
              </View>
            )}
          </View>
          <Pressable onPress={() => setScanning(false)} style={{ padding: spacing.md, alignItems: 'center' }}>
            <AppText variant="bodyStrong" color={colors.primary}>
              Cancel scan
            </AppText>
          </Pressable>
        </Card>
      ) : (
        <Button
          label="Scan QR code"
          onPress={() => {
            setError(null);
            setScanning(true);
            if (!permission?.granted) void requestPermission();
          }}
          style={{ marginBottom: spacing.lg }}
        />
      )}

      <Card>
        <TextField
          label="Hospital link code"
          value={code}
          onChangeText={(value) => setCode(value.toUpperCase())}
          autoCapitalize="characters"
          autoCorrect={false}
          placeholder="CT-123456"
          error={error}
          helper="Case-insensitive. The code may be single-use."
          onSubmitEditing={submit}
        />
        <Button label="Link hospital" onPress={submit} loading={mutation.isPending} />
      </Card>

      <Card tone="flat">
        <AppText variant="small" color={colors.inkSoft} style={{ fontWeight: '700' }}>
          Where do I get a code?
        </AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, lineHeight: 19 }}>
          A receptionist or clinician at your hospital can create one in Clinic Tools. In a demo environment, staff
          accounts can generate a code from the Link Codes screen.
        </AppText>
      </Card>
    </Screen>
  );
}
