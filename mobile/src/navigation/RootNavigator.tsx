import React from 'react';
import { ActivityIndicator, View } from 'react-native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { useAuthStore } from '../store/authStore';
import { colors, fonts, spacing } from '../theme';
import { AppText } from '../components/ui';
import { PulseTrace } from '../components/PulseTrace';
import { BrandMark } from '../components/BrandMark';
import { AuthNavigator, DoctorTabsNavigator, OnboardingNavigator, PatientTabsNavigator, ProfileNavigator } from './Stacks';
import type { DoctorRootParamList, PatientRootParamList, RootStackParamList } from './types';

const RootStack = createNativeStackNavigator<RootStackParamList>();

function Splash() {
  return (
    <View style={{ flex: 1, backgroundColor: colors.panel, alignItems: 'center', justifyContent: 'center', paddingHorizontal: spacing.xl }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: spacing.lg }}>
        <BrandMark size={32} />
        <AppText
          style={{
            fontFamily: fonts.serif,
            fontSize: 38,
            lineHeight: 42,
            letterSpacing: -0.6,
            color: colors.cream,
          }}
        >
          CardioTwin
        </AppText>
      </View>
      <View style={{ width: 240 }}>
        <PulseTrace height={64} color={colors.primary} dim="rgba(244,239,230,0.08)" />
      </View>
      <AppText variant="kicker" color="rgba(244,239,230,0.42)" style={{ marginTop: spacing.lg }}>
        Preparing your twin
      </AppText>
      <ActivityIndicator color={colors.primary} style={{ marginTop: spacing.xl }} />
    </View>
  );
}

const PatientRootStack = createNativeStackNavigator<PatientRootParamList>();
function PatientRootNavigator() {
  return (
    <PatientRootStack.Navigator screenOptions={{ headerShown: false }}>
      <PatientRootStack.Screen name="PatientTabs" component={PatientTabsNavigator} />
      <PatientRootStack.Screen name="ProfileStack" component={ProfileNavigator} options={{ headerShown: false, presentation: 'modal' }} />
    </PatientRootStack.Navigator>
  );
}

const DoctorRootStack = createNativeStackNavigator<DoctorRootParamList>();
function DoctorRootNavigator() {
  return (
    <DoctorRootStack.Navigator screenOptions={{ headerShown: false }}>
      <DoctorRootStack.Screen name="DoctorTabs" component={DoctorTabsNavigator} />
      <DoctorRootStack.Screen name="ProfileStack" component={ProfileNavigator} options={{ headerShown: false, presentation: 'modal' }} />
    </DoctorRootStack.Navigator>
  );
}

export function RootNavigator() {
  const status = useAuthStore((s) => s.status);
  const user = useAuthStore((s) => s.user);

  if (status === 'loading') return <Splash />;

  if (status === 'signedOut' || !user) {
    return (
      <RootStack.Navigator screenOptions={{ headerShown: false }}>
        <RootStack.Screen name="Auth" component={AuthNavigator} />
      </RootStack.Navigator>
    );
  }

  const isPatientAccount = user.account_type === 'patient';
  const hasPatientMembership = (user.memberships || []).some((m) => m.role === 'patient' && m.status === 'active');

  if (isPatientAccount && !hasPatientMembership) {
    return (
      <RootStack.Navigator screenOptions={{ headerShown: false }}>
        <RootStack.Screen name="Onboarding" component={OnboardingNavigator} />
      </RootStack.Navigator>
    );
  }

  return (
    <RootStack.Navigator screenOptions={{ headerShown: false }}>
      {isPatientAccount ? (
        <RootStack.Screen name="PatientRoot" component={PatientRootNavigator} />
      ) : (
        <RootStack.Screen name="DoctorRoot" component={DoctorRootNavigator} />
      )}
    </RootStack.Navigator>
  );
}
