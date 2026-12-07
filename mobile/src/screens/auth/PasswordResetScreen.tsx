import React, { useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { confirmPasswordReset, requestPasswordReset } from '../../api/auth';
import { ApiError } from '../../api/client';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, TextField } from '../../components/ui';
import { AuthLayout } from '../../components/AuthLayout';
import type { AuthStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<AuthStackParamList, 'PasswordReset'>;

export function PasswordResetScreen({ navigation }: Props) {
  const [email, setEmail] = useState('');
  const [token, setToken] = useState('');
  const [password, setPassword] = useState('');
  const [step, setStep] = useState<'request' | 'confirm'>('request');
  const [message, setMessage] = useState<string | null>(null);

  const requestMutation = useMutation({
    mutationFn: () => requestPasswordReset(email.trim().toLowerCase()),
    onSuccess: (data) => {
      setStep('confirm');
      if (data.reset_token) setToken(data.reset_token);
      setMessage(data.message || 'Reset link sent. Check your email for the token.');
    },
    onError: (err) => setMessage(err instanceof ApiError ? err.message : 'Could not request a reset.'),
  });

  const confirmMutation = useMutation({
    mutationFn: () => confirmPasswordReset(token.trim(), password),
    onSuccess: () => {
      Alert.alert('Password updated', 'You can now sign in with your new password.', [
        { text: 'OK', onPress: () => navigation.navigate('Login') },
      ]);
    },
    onError: (err) => setMessage(err instanceof ApiError ? err.message : 'Could not reset the password.'),
  });

  return (
    <AuthLayout
      eyebrow={step === 'request' ? 'Reset' : 'New password'}
      title={step === 'request' ? 'Find your' : 'Choose a'}
      accent={step === 'request' ? 'account.' : 'password.'}
      subtitle={
        step === 'request'
          ? 'We will send a reset token to the email on your CardioTwin account.'
          : 'Enter the reset token and choose a new password.'
      }
      footer={
        <Button label="Back to sign in" variant="ghost" onPress={() => navigation.navigate('Login')} />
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
        <TextField
          label="Email"
          value={email}
          onChangeText={setEmail}
          autoCapitalize="none"
          keyboardType="email-address"
          editable={step === 'request'}
        />
        {step === 'confirm' ? (
          <>
            <TextField label="Reset token" value={token} onChangeText={setToken} autoCapitalize="none" />
            <TextField
              label="New password"
              value={password}
              onChangeText={setPassword}
              secureTextEntry
              helper="At least one letter and one number."
            />
          </>
        ) : null}
        {message ? (
          <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: spacing.md, lineHeight: 19 }}>
            {message}
          </AppText>
        ) : null}
        {step === 'request' ? (
          <Button label="Send reset token" onPress={() => requestMutation.mutate()} loading={requestMutation.isPending} />
        ) : (
          <>
            <Button label="Set new password" onPress={() => confirmMutation.mutate()} loading={confirmMutation.isPending} />
            <Button
              label="Use a different email"
              variant="ghost"
              onPress={() => {
                setStep('request');
                setMessage(null);
              }}
              style={{ marginTop: spacing.sm }}
            />
          </>
        )}
      </View>
    </AuthLayout>
  );
}
