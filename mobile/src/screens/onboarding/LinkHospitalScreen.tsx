import React, { useState } from 'react';
import { Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import { CameraView, useCameraPermissions } from 'expo-camera';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { ApiError } from '../../api/client';
import { extractLinkCode, useDeepLinkStore } from '../../store/deepLinkStore';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Screen, TextField } from '../../components/ui';
import { OnboardingHeader } from '../../components/OnboardingHeader';
import type { OnboardingStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<OnboardingStackParamList, 'LinkHospital'>;

export function LinkHospitalScreen({ navigation }: Props) {
  const linkHospital = useAuthStore((s) => s.linkHospital);
  const pendingCode = useDeepLinkStore((s) => s.pendingCode);
  const setPendingCode = useDeepLinkStore((s) => s.setPendingCode);
  const [permission, requestPermission] = useCameraPermissions();
  const [codeDraft, setCodeDraft] = useState<string | null>(null);
  const code = codeDraft ?? pendingCode ?? '';
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (value: string) => linkHospital(value),
    onSuccess: () => {
      setScanning(false);
      setPendingCode(null);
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
    setCodeDraft(extracted);
    setScanning(false);
    mutation.mutate(extracted);
  };

  return (
    <Screen>
      <OnboardingHeader step={1} total={2} />

      <View style={{ marginTop: spacing.xxl, marginBottom: spacing.xl }}>
        <AppText variant="display">
          Link your{'\n'}
          <AppText
            style={{
              fontFamily: fonts.serifItalic,
              fontSize: 40,
              lineHeight: 44,
              letterSpacing: -0.6,
              color: colors.primary,
            }}
          >
            hospital.
          </AppText>
        </AppText>
        <AppText variant="body" color={colors.muted} style={{ marginTop: 12, lineHeight: 22, maxWidth: 330 }}>
          Your care team gives you a QR code or a CT-XXXXXX link code. Linking joins your wearable readings to your
          clinical record.
        </AppText>
      </View>

      {scanning ? (
        <View
          style={{
            borderRadius: radius.xxl,
            overflow: 'hidden',
            backgroundColor: '#0B0B0D',
            marginBottom: spacing.md,
            borderWidth: 1,
            borderColor: colors.panelLine,
          }}
        >
          <View style={{ height: 320 }}>
            {permission && permission.granted ? (
              <CameraView
                style={{ flex: 1 }}
                facing="back"
                barcodeScannerSettings={{ barcodeTypes: ['qr'] }}
                onBarcodeScanned={onScanned}
              />
            ) : (
              <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', padding: spacing.lg }}>
                <AppText variant="body" color={colors.cream} style={{ textAlign: 'center' }}>
                  Camera access is needed to scan hospital QR codes.
                </AppText>
                <Button label="Allow camera" variant="light" onPress={requestPermission} style={{ marginTop: spacing.md }} />
              </View>
            )}
            <View pointerEvents="none" style={{ position: 'absolute', top: 40, left: 40, right: 40, bottom: 40 }}>
              {[
                { top: 0, left: 0, borderTopWidth: 2, borderLeftWidth: 2, borderTopLeftRadius: 14 },
                { top: 0, right: 0, borderTopWidth: 2, borderRightWidth: 2, borderTopRightRadius: 14 },
                { bottom: 0, left: 0, borderBottomWidth: 2, borderLeftWidth: 2, borderBottomLeftRadius: 14 },
                { bottom: 0, right: 0, borderBottomWidth: 2, borderRightWidth: 2, borderBottomRightRadius: 14 },
              ].map((corner, index) => (
                <View
                  key={index}
                  style={[{ position: 'absolute', width: 34, height: 34, borderColor: colors.primary }, corner]}
                />
              ))}
              <View style={{ flex: 1, justifyContent: 'flex-end', alignItems: 'center', paddingBottom: 16 }}>
                <View style={{ backgroundColor: 'rgba(11,11,13,0.7)', borderRadius: radius.pill, paddingHorizontal: 12, paddingVertical: 6 }}>
                  <AppText variant="micro" color={colors.creamSoft}>
                    Align the clinic QR code inside the frame
                  </AppText>
                </View>
              </View>
            </View>
          </View>
          <Pressable onPress={() => setScanning(false)} style={{ padding: spacing.md, alignItems: 'center' }}>
            <AppText variant="small" color={colors.creamSoft}>
              Cancel scan
            </AppText>
          </Pressable>
        </View>
      ) : (
        <View
          style={{
            backgroundColor: colors.panel,
            borderRadius: radius.xxl,
            borderWidth: 1,
            borderColor: colors.panelLine,
            padding: spacing.xl,
            marginBottom: spacing.md,
          }}
        >
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <View
              style={{
                width: 54,
                height: 54,
                borderRadius: 18,
                borderWidth: 1,
                borderColor: 'rgba(244,239,230,0.18)',
                alignItems: 'center',
                justifyContent: 'center',
                marginRight: spacing.md,
              }}
            >
              <Ionicons name="qr-code-outline" size={26} color={colors.cream} />
            </View>
            <View style={{ flex: 1 }}>
              <AppText variant="h3" color={colors.cream}>
                Scan the clinic code
              </AppText>
              <AppText variant="micro" color="rgba(244,239,230,0.48)" style={{ marginTop: 4, lineHeight: 15 }}>
                Fastest path. Works with codes printed or shown on screen.
              </AppText>
            </View>
          </View>
          <Button
            label="Open camera"
            variant="light"
            onPress={() => {
              setError(null);
              setScanning(true);
              if (!permission?.granted) void requestPermission();
            }}
            style={{ marginTop: spacing.lg }}
          />
        </View>
      )}

      <View style={{ flexDirection: 'row', alignItems: 'center', marginVertical: spacing.md }}>
        <View style={{ flex: 1, height: 1, backgroundColor: colors.line }} />
        <AppText variant="kicker" color={colors.mutedLight} style={{ marginHorizontal: 12 }}>
          Or enter the code
        </AppText>
        <View style={{ flex: 1, height: 1, backgroundColor: colors.line }} />
      </View>

      <View
        style={{
          backgroundColor: colors.surface,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.line,
          padding: spacing.xl,
          marginBottom: spacing.md,
        }}
      >
        <TextField
          label="Hospital link code"
          value={code}
          onChangeText={(value) => setCodeDraft(value.toUpperCase())}
          autoCapitalize="characters"
          autoCorrect={false}
          placeholder="CT-123456"
          error={error}
          helper="Case-insensitive · the code may be single-use."
          onSubmitEditing={submit}
          style={{
            fontFamily: fonts.semibold,
            fontSize: 20,
            letterSpacing: 4,
            textAlign: 'center',
            paddingVertical: 16,
          }}
        />
        <Button label="Link hospital" onPress={submit} loading={mutation.isPending} />
      </View>

      <View style={{ flexDirection: 'row', alignItems: 'flex-start', paddingHorizontal: spacing.xs, marginTop: spacing.xs }}>
        <Ionicons name="information-circle-outline" size={15} color={colors.mutedLight} style={{ marginTop: 1, marginRight: 7 }} />
        <AppText variant="micro" color={colors.muted} style={{ flex: 1, lineHeight: 15 }}>
          A receptionist or clinician can create a code in Clinic Tools → Link codes. Demo staff accounts can generate
          one from the Link Codes screen.
        </AppText>
      </View>
    </Screen>
  );
}
