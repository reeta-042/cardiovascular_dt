import React, { useState } from 'react';
import { Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { login } from '../../api/auth';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, TextField } from '../../components/ui';
import { AuthLayout } from '../../components/AuthLayout';
import type { AuthStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<AuthStackParamList, 'Login'>;

export function LoginScreen({ navigation }: Props) {
  const signIn = useAuthStore((s) => s.signIn);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: () => login(email.trim().toLowerCase(), password),
    onSuccess: async (tokens) => {
      await signIn(tokens);
    },
    onError: (err) => {
      if (err instanceof ApiError) {
        if (err.code === 'invalid_credentials' || err.status === 401) {
          setError('Email or password is incorrect.');
        } else {
          setError(err.message);
        }
      } else {
        setError('Could not reach the CardioSynX server. Check your connection and server address.');
      }
    },
  });

  const submit = () => {
    setError(null);
    if (!email.trim() || !password) {
      setError('Enter your email and password.');
      return;
    }
    mutation.mutate();
  };

  return (
    <AuthLayout
      eyebrow="Sign in"
      title="Welcome"
      accent="back."
      subtitle="Your twin reads pressure, rhythm and trend between visits, so every conversation starts from the same numbers."
      footer={
        <View>
          <View style={{ flexDirection: 'row', justifyContent: 'center', alignItems: 'center' }}>
            <AppText variant="small" color={colors.muted}>
              New to CardioSynX?{' '}
            </AppText>
            <Pressable onPress={() => navigation.navigate('Register')} hitSlop={8}>
              <AppText variant="bodyStrong" color={colors.ink} style={{ textDecorationLine: 'underline' }}>
                Create an account
              </AppText>
            </Pressable>
          </View>

          <View
            style={{
              marginTop: spacing.xl,
              borderTopWidth: 1,
              borderTopColor: colors.line,
              paddingTop: spacing.md,
            }}
          >
            <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 2 }}>
              New patients
            </AppText>
            <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
              Use the account your care team invited you to, or create a patient account and link your hospital with
              the CT-XXXXXX code they give you.
            </AppText>
          </View>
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
        <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 14 }}>
          Clinical workspace
        </AppText>
        <TextField
          label="Email"
          value={email}
          onChangeText={setEmail}
          autoCapitalize="none"
          autoComplete="email"
          keyboardType="email-address"
          placeholder="you@example.com"
          returnKeyType="next"
        />
        <TextField
          label="Password"
          value={password}
          onChangeText={setPassword}
          secureTextEntry
          placeholder="Your password"
          error={error}
          onSubmitEditing={submit}
          returnKeyType="go"
        />
        <Button label="Sign in" onPress={submit} loading={mutation.isPending} style={{ marginTop: spacing.xs }} />
        <Pressable onPress={() => navigation.navigate('PasswordReset')} style={{ marginTop: 16, alignSelf: 'center' }} hitSlop={8}>
          <AppText variant="small" color={colors.muted}>
            Forgot your password?
          </AppText>
        </Pressable>
      </View>
    </AuthLayout>
  );
}
