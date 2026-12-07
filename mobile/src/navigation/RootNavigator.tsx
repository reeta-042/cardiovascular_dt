import React from 'react';
import { ActivityIndicator, View } from 'react-native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { useAuthStore } from '../store/authStore';
import { colors, spacing } from '../theme';
import { AppText } from '../components/ui';
import { AuthNavigator, DoctorTabsNavigator, OnboardingNavigator, PatientTabsNavigator, ProfileNavigator } from './Stacks';
import type { DoctorRootParamList, PatientRootParamList, RootStackParamList } from './types';

const RootStack = createNativeStackNavigator<RootStackParamList>();

function Splash() {
  return (
    <View style={{ flex: 1, backgroundColor: colors.bg, alignItems: 'center', justifyContent: 'center' }}>
      <View
        style={{
          width: 68,
          height: 68,
          borderRadius: 20,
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
      <AppText variant="h2">CardioTwin</AppText>
      <AppText variant="small" color={colors.muted} style={{ marginTop: 4 }}>
        Loading your workspace...
      </AppText>
      <ActivityIndicator color={colors.primary} style={{ marginTop: spacing.lg }} />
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
