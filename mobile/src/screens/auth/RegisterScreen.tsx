import React, { useState } from 'react';
import { Alert, KeyboardAvoidingView, Platform, Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { register } from '../../api/auth';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, Card, Screen, TextField } from '../../components/ui';
import type { AuthStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<AuthStackParamList, 'Register'>;

export function RegisterScreen({ navigation }: Props) {
  const signIn = useAuthStore((s) => s.signIn);
  const [accountType, setAccountType] = useState<'patient' | 'staff'>('staff');
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [hospitalName, setHospitalName] = useState('');
  const [error, setError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: () =>
      register({
        email: email.trim().toLowerCase(),
        password,
        full_name: fullName.trim() || undefined,
        account_type: accountType,
        hospital_name: accountType === 'staff' ? hospitalName.trim() || undefined : undefined,
      }),
    onSuccess: async (tokens) => {
      await signIn(tokens);
    },
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : 'Could not create the account. Check your connection.');
    },
  });

  const submit = () => {
    setError(null);
    if (!email.trim() || !password) {
      setError('Email and password are required.');
      return;
    }
    if (!/[A-Za-z]/.test(password) || !/\d/.test(password)) {
      setError('Password must contain at least one letter and one number.');
      return;
    }
    if (accountType === 'staff' && !hospitalName.trim()) {
      setError('Enter the hospital name you work with. A new hospital workspace is created if it does not exist.');
      return;
    }
    mutation.mutate();
  };

  return (
    <Screen>
      <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <View style={{ marginTop: spacing.lg, marginBottom: spacing.lg }}>
          <AppText variant="title">Create account</AppText>
          <AppText variant="body" color={colors.muted} style={{ marginTop: 6 }}>
            Patients connect a wearable. Clinicians manage a hospital workspace.
          </AppText>
        </View>

        <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.lg }}>
          {(['staff', 'patient'] as const).map((type) => {
            const selected = accountType === type;
            return (
              <Pressable
                key={type}
                onPress={() => setAccountType(type)}
                style={{
                  flex: 1,
                  padding: spacing.md,
                  borderRadius: radius.md,
                  borderWidth: 1.5,
                  borderColor: selected ? colors.primary : colors.line,
                  backgroundColor: selected ? colors.primarySoft : colors.surface,
                }}
              >
                <AppText variant="bodyStrong" color={selected ? colors.primary : colors.inkSoft}>
                  {type === 'staff' ? 'Clinician / Staff' : 'Patient'}
                </AppText>
                <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
                  {type === 'staff' ? 'Hospital workspace' : 'Personal digital twin'}
                </AppText>
              </Pressable>
            );
          })}
        </View>

        <Card>
          <TextField label="Full name" value={fullName} onChangeText={setFullName} placeholder="Dr. Alex Morgan" autoCapitalize="words" />
          <TextField
            label="Email"
            value={email}
            onChangeText={setEmail}
            autoCapitalize="none"
            keyboardType="email-address"
            placeholder="you@hospital.org"
          />
          <TextField
            label="Password"
            value={password}
            onChangeText={setPassword}
            secureTextEntry
            placeholder="At least one letter and one number"
            helper="Minimum 1 letter and 1 number."
            error={error}
          />
          {accountType === 'staff' ? (
            <TextField
              label="Hospital name"
              value={hospitalName}
              onChangeText={setHospitalName}
              placeholder="St. Mary Cardiology"
              helper="Leave blank to join later with an invitation."
            />
          ) : null}
          <Button label="Create account" onPress={submit} loading={mutation.isPending} />
        </Card>

        <View style={{ flexDirection: 'row', justifyContent: 'center', marginTop: spacing.md }}>
          <AppText variant="small" color={colors.muted}>
            Already have an account?{' '}
          </AppText>
          <Pressable onPress={() => navigation.navigate('Login')}>
            <AppText variant="bodyStrong" color={colors.primary}>
              Sign in
            </AppText>
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </Screen>
  );
}
