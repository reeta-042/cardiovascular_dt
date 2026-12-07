import React from 'react';
import { Alert, Pressable, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors, spacing } from '../theme';
import { AppText } from './ui';
import { BrandMark } from './BrandMark';
import { useAuthStore } from '../store/authStore';

export function OnboardingHeader({
  step,
  total,
  onBack,
}: {
  step: number;
  total: number;
  onBack?: () => void;
}) {
  const signOut = useAuthStore((state) => state.signOut);

  const confirmSignOut = () =>
    Alert.alert('Sign out?', 'You can sign in again at any time.', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Sign out', style: 'destructive', onPress: () => void signOut() },
    ]);

  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.xs }}>
      <View style={{ flexDirection: 'row', alignItems: 'center' }}>
        {onBack ? (
          <Pressable
            onPress={onBack}
            hitSlop={10}
            accessibilityRole="button"
            accessibilityLabel="Go back"
            style={{
              width: 34,
              height: 34,
              borderRadius: 17,
              borderWidth: 1,
              borderColor: colors.lineStrong,
              alignItems: 'center',
              justifyContent: 'center',
              marginRight: 10,
            }}
          >
            <Ionicons name="arrow-back" size={16} color={colors.ink} />
          </Pressable>
        ) : null}
        <BrandMark size={30} />
        <AppText variant="h3" style={{ marginLeft: 9, letterSpacing: -0.2 }}>
          CardioTwin
        </AppText>
      </View>
      <View style={{ flexDirection: 'row', alignItems: 'center' }}>
        <AppText variant="micro" color={colors.muted}>
          {String(step).padStart(2, '0')} / {String(total).padStart(2, '0')}
        </AppText>
        <Pressable
          onPress={confirmSignOut}
          hitSlop={8}
          accessibilityRole="button"
          accessibilityLabel="Sign out"
          style={{ flexDirection: 'row', alignItems: 'center', marginLeft: spacing.md, paddingVertical: 8 }}
        >
          <Ionicons name="log-out-outline" size={17} color={colors.ink} />
          <AppText variant="micro" color={colors.ink} style={{ marginLeft: 4 }}>
            Sign out
          </AppText>
        </Pressable>
      </View>
    </View>
  );
}
