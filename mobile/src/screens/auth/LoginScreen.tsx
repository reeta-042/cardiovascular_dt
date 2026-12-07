import React, { useState } from 'react';
import { Alert, KeyboardAvoidingView, Platform, Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { login } from '../../api/auth';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing, radius } from '../../theme';
import { AppText, Button, Card, Screen, TextField } from '../../components/ui';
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
        setError('Could not reach the CardioTwin server. Check your connection and API URL.');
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
    <Screen>
      <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <View style={{ marginTop: spacing.xxl, marginBottom: spacing.xl }}>
          <View
            style={{
              width: 62,
              height: 62,
              borderRadius: radius.lg,
              backgroundColor: colors.primary,
              alignItems: 'center',
              justifyContent: 'center',
              marginBottom: spacing.lg,
            }}
          >
            <AppText variant="title" color={colors.white}>
              CT
            </AppText>
          </View>
          <AppText variant="title">Welcome back</AppText>
          <AppText variant="body" color={colors.muted} style={{ marginTop: 6, lineHeight: 22 }}>
            Sign in to your CardioTwin clinical workspace.
          </AppText>
        </View>

        <Card>
          <TextField
            label="Email"
            value={email}
            onChangeText={setEmail}
            autoCapitalize="none"
            autoComplete="email"
            keyboardType="email-address"
            placeholder="you@example.com"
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
          <Button label="Sign in" onPress={submit} loading={mutation.isPending} />
          <Pressable onPress={() => navigation.navigate('PasswordReset')} style={{ marginTop: spacing.md, alignSelf: 'center' }}>
            <AppText variant="small" color={colors.primary}>
              Forgot password?
            </AppText>
          </Pressable>
        </Card>

        <View style={{ flexDirection: 'row', justifyContent: 'center', marginTop: spacing.lg }}>
          <AppText variant="small" color={colors.muted}>
            New to CardioTwin?{' '}
          </AppText>
          <Pressable onPress={() => navigation.navigate('Register')}>
            <AppText variant="bodyStrong" color={colors.primary}>
              Create an account
            </AppText>
          </Pressable>
        </View>

        <Card tone="flat" style={{ marginTop: spacing.xxl }}>
          <AppText variant="small" color={colors.inkSoft} style={{ fontWeight: '700', marginBottom: 4 }}>
            Patients
          </AppText>
          <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
            Use the account your care team invited you to, or create a patient account and link your hospital with
            the CT-XXXXXX code they give you.
          </AppText>
        </Card>
      </KeyboardAvoidingView>
    </Screen>
  );
}
