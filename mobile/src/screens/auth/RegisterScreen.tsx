import React, { useState } from 'react';
import { Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { register } from '../../api/auth';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, TextField } from '../../components/ui';
import { AuthLayout } from '../../components/AuthLayout';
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
    <AuthLayout
      eyebrow="New account"
      title="Start a"
      accent="twin."
      subtitle="Patients get a personal twin. Clinicians get the hospital workspace that reads it."
      footer={
        <View style={{ flexDirection: 'row', justifyContent: 'center', alignItems: 'center' }}>
          <AppText variant="small" color={colors.muted}>
            Already have an account?{' '}
          </AppText>
          <Pressable onPress={() => navigation.navigate('Login')} hitSlop={8}>
            <AppText variant="bodyStrong" color={colors.ink} style={{ textDecorationLine: 'underline' }}>
              Sign in
            </AppText>
          </Pressable>
        </View>
      }
    >
      <View
        style={{
          backgroundColor: colors.surface,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.line,
          padding: spacing.xl,
          marginBottom: spacing.lg,
        }}
      >
        <View style={{ flexDirection: 'row', padding: 4, backgroundColor: colors.surfaceSunken, borderRadius: radius.pill, marginBottom: spacing.lg }}>
          {(['staff', 'patient'] as const).map((type) => {
            const selected = accountType === type;
            return (
              <Pressable
                key={type}
                onPress={() => setAccountType(type)}
                style={{
                  flex: 1,
                  paddingVertical: 10,
                  borderRadius: radius.pill,
                  backgroundColor: selected ? colors.ink : 'transparent',
                  alignItems: 'center',
                }}
              >
                <AppText variant="small" color={selected ? colors.cream : colors.inkSoft}>
                  {type === 'staff' ? 'Clinician' : 'Patient'}
                </AppText>
              </Pressable>
            );
          })}
        </View>

        <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 14 }}>
          {accountType === 'staff' ? 'Hospital workspace' : 'Personal twin'}
        </AppText>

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
        <Button label="Create account" onPress={submit} loading={mutation.isPending} style={{ marginTop: spacing.xs }} />
      </View>
    </AuthLayout>
  );
}
