import React from 'react';
import { Pressable } from 'react-native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { Ionicons } from '@expo/vector-icons';
import { useNavigation } from '@react-navigation/native';
import { colors } from '../theme';
import { AppText } from '../components/ui';
import type {
  AssistantStackParamList,
  AuthStackParamList,
  DoctorTabsParamList,
  EhrStackParamList,
  OnboardingStackParamList,
  PatientHomeStackParamList,
  PatientTabsParamList,
  PatientsStackParamList,
  ProfileStackParamList,
  ToolsStackParamList,
  TriageStackParamList,
  TrendsStackParamList,
  WearableStackParamList,
} from './types';

// Auth
import { LoginScreen } from '../screens/auth/LoginScreen';
import { RegisterScreen } from '../screens/auth/RegisterScreen';
import { PasswordResetScreen } from '../screens/auth/PasswordResetScreen';

// Onboarding
import { LinkHospitalScreen } from '../screens/onboarding/LinkHospitalScreen';
import { InitialConsentScreen } from '../screens/onboarding/InitialConsentScreen';

// Patient
import { PatientHomeScreen } from '../screens/patient/PatientHomeScreen';
import { PromotedScenariosScreen } from '../screens/patient/PromotedScenariosScreen';
import { ScenarioDetailScreen } from '../screens/patient/ScenarioDetailScreen';
import { WearableDashboardScreen } from '../screens/patient/WearableDashboardScreen';
import { BleScannerScreen } from '../screens/patient/BleScannerScreen';
import { UploadHistoryScreen } from '../screens/patient/UploadHistoryScreen';
import { VitalsTrendsScreen } from '../screens/patient/VitalsTrendsScreen';
import { AorticWaveformScreen } from '../screens/patient/AorticWaveformScreen';
import { EhrRecordsScreen } from '../screens/patient/EhrRecordsScreen';
import { EhrUploadScreen } from '../screens/patient/EhrUploadScreen';
import { EhrManualEntryScreen } from '../screens/patient/EhrManualEntryScreen';
import { WhatIfScreen } from '../screens/patient/WhatIfScreen';

// Shared profile
import { ProfileScreen } from '../screens/profile/ProfileScreen';

// Doctor
import { TriageBoardScreen } from '../screens/doctor/TriageBoardScreen';
import { PatientDetailScreen } from '../screens/doctor/PatientDetailScreen';
import { LiveTelemetryScreen } from '../screens/doctor/LiveTelemetryScreen';
import { DossierScreen } from '../screens/doctor/DossierScreen';
import { ClinicianWhatIfScreen } from '../screens/doctor/ClinicianWhatIfScreen';
import { PatientAuditScreen } from '../screens/doctor/PatientAuditScreen';
import { HospitalPatientsScreen } from '../screens/doctor/HospitalPatientsScreen';
import { CreatePatientScreen } from '../screens/doctor/CreatePatientScreen';
import { EhrIntakeForPatientScreen } from '../screens/doctor/EhrIntakeForPatientScreen';
import { LinkCodesScreen } from '../screens/doctor/LinkCodesScreen';
import { DevicesAdminScreen } from '../screens/doctor/DevicesAdminScreen';
import { HospitalManagementScreen } from '../screens/doctor/HospitalManagementScreen';

const headerOptions = {
  headerStyle: { backgroundColor: colors.bg },
  headerShadowVisible: false,
  headerTitleStyle: { fontSize: 17, fontWeight: '700' as const, color: colors.ink },
  headerTintColor: colors.primary,
  contentStyle: { backgroundColor: colors.bg },
};

function ProfileHeaderButton() {
  const navigation = useNavigation<any>();
  return (
    <Pressable
      onPress={() => navigation.navigate('ProfileStack')}
      hitSlop={10}
      style={{ paddingHorizontal: 8 }}
      accessibilityLabel="Open profile"
    >
      <Ionicons name="person-circle-outline" size={26} color={colors.primary} />
    </Pressable>
  );
}

// ---------------------------------------------------------------- auth
const AuthStack = createNativeStackNavigator<AuthStackParamList>();
export function AuthNavigator() {
  return (
    <AuthStack.Navigator screenOptions={{ headerShown: false }}>
      <AuthStack.Screen name="Login" component={LoginScreen} />
      <AuthStack.Screen name="Register" component={RegisterScreen} options={{ headerShown: true, title: 'Create account', ...headerOptions }} />
      <AuthStack.Screen name="PasswordReset" component={PasswordResetScreen} options={{ headerShown: true, title: 'Reset password', ...headerOptions }} />
    </AuthStack.Navigator>
  );
}

// ---------------------------------------------------------------- onboarding
const OnboardingStack = createNativeStackNavigator<OnboardingStackParamList>();
export function OnboardingNavigator() {
  return (
    <OnboardingStack.Navigator screenOptions={headerOptions}>
      <OnboardingStack.Screen name="LinkHospital" component={LinkHospitalScreen} options={{ title: 'Link hospital' }} />
      <OnboardingStack.Screen name="InitialConsent" component={InitialConsentScreen} options={{ title: 'Consent' }} />
    </OnboardingStack.Navigator>
  );
}

// ---------------------------------------------------------------- patient
const HomeStack = createNativeStackNavigator<PatientHomeStackParamList>();
function HomeNavigator() {
  return (
    <HomeStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <HomeStack.Screen name="PatientHome" component={PatientHomeScreen} options={{ title: 'CardioTwin' }} />
      <HomeStack.Screen name="PromotedScenarios" component={PromotedScenariosScreen} options={{ title: 'Shared scenarios' }} />
      <HomeStack.Screen
        name="ScenarioDetail"
        component={ScenarioDetailScreen}
        options={({ route }) => ({ title: route.params.title || 'Scenario' })}
      />
    </HomeStack.Navigator>
  );
}

const WearableStack = createNativeStackNavigator<WearableStackParamList>();
function WearableNavigator() {
  return (
    <WearableStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <WearableStack.Screen name="WearableDashboard" component={WearableDashboardScreen} options={{ title: 'Wearable' }} />
      <WearableStack.Screen name="BleScanner" component={BleScannerScreen} options={{ title: 'BLE devices' }} />
      <WearableStack.Screen name="UploadHistory" component={UploadHistoryScreen} options={{ title: 'Upload history' }} />
    </WearableStack.Navigator>
  );
}

const TrendsStack = createNativeStackNavigator<TrendsStackParamList>();
function TrendsNavigator() {
  return (
    <TrendsStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <TrendsStack.Screen name="VitalsTrends" component={VitalsTrendsScreen} options={{ title: 'Trends' }} />
      <TrendsStack.Screen name="AorticWaveform" component={AorticWaveformScreen} options={{ title: 'Aortic waveform' }} />
    </TrendsStack.Navigator>
  );
}

const EhrStack = createNativeStackNavigator<EhrStackParamList>();
function EhrNavigator() {
  return (
    <EhrStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <EhrStack.Screen name="EhrRecords" component={EhrRecordsScreen} options={{ title: 'EHR records' }} />
      <EhrStack.Screen name="EhrUpload" component={EhrUploadScreen} options={{ title: 'Upload document' }} />
      <EhrStack.Screen name="EhrManualEntry" component={EhrManualEntryScreen} options={{ title: 'Manual entry' }} />
    </EhrStack.Navigator>
  );
}

const AssistantStack = createNativeStackNavigator<AssistantStackParamList>();
function AssistantNavigator() {
  return (
    <AssistantStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <AssistantStack.Screen name="WhatIf" component={WhatIfScreen} options={{ title: 'What-if assistant' }} />
    </AssistantStack.Navigator>
  );
}

const PatientTabs = createBottomTabNavigator<PatientTabsParamList>();

function tabIcon(name: keyof typeof Ionicons.glyphMap, focusedName: keyof typeof Ionicons.glyphMap) {
  return ({ focused, color, size }: { focused: boolean; color: string; size: number }) => (
    <Ionicons name={focused ? focusedName : name} size={size} color={color} />
  );
}

export function PatientTabsNavigator() {
  return (
    <PatientTabs.Navigator
      screenOptions={{
        headerShown: false,
        tabBarActiveTintColor: colors.primary,
        tabBarInactiveTintColor: colors.muted,
        tabBarStyle: { backgroundColor: colors.surface, borderTopColor: colors.line, height: 62, paddingBottom: 8, paddingTop: 6 },
        tabBarLabelStyle: { fontSize: 11, fontWeight: '600' },
      }}
    >
      <PatientTabs.Screen name="HomeTab" component={HomeNavigator} options={{ title: 'Home', tabBarIcon: tabIcon('home-outline', 'home') }} />
      <PatientTabs.Screen name="WearableTab" component={WearableNavigator} options={{ title: 'Wearable', tabBarIcon: tabIcon('bluetooth-outline', 'bluetooth') }} />
      <PatientTabs.Screen name="TrendsTab" component={TrendsNavigator} options={{ title: 'Trends', tabBarIcon: tabIcon('trending-up-outline', 'trending-up') }} />
      <PatientTabs.Screen name="EhrTab" component={EhrNavigator} options={{ title: 'EHR', tabBarIcon: tabIcon('document-text-outline', 'document-text') }} />
      <PatientTabs.Screen name="AssistantTab" component={AssistantNavigator} options={{ title: 'What-if', tabBarIcon: tabIcon('chatbubbles-outline', 'chatbubbles') }} />
    </PatientTabs.Navigator>
  );
}

const ProfileStack = createNativeStackNavigator<ProfileStackParamList>();
export function ProfileNavigator() {
  return (
    <ProfileStack.Navigator screenOptions={headerOptions}>
      <ProfileStack.Screen name="Profile" component={ProfileScreen} options={{ title: 'Profile & privacy' }} />
    </ProfileStack.Navigator>
  );
}

// ---------------------------------------------------------------- doctor
const TriageStack = createNativeStackNavigator<TriageStackParamList>();
function TriageNavigator() {
  return (
    <TriageStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <TriageStack.Screen name="TriageBoard" component={TriageBoardScreen} options={{ title: 'Triage board' }} />
      <TriageStack.Screen name="PatientDetail" component={PatientDetailScreen} options={({ route }) => ({ title: route.params.patientName || 'Patient' })} />
      <TriageStack.Screen name="LiveTelemetry" component={LiveTelemetryScreen} options={{ title: 'Live monitor' }} />
      <TriageStack.Screen name="Dossier" component={DossierScreen} options={{ title: 'Cardiologist dossier' }} />
      <TriageStack.Screen name="ClinicianWhatIf" component={ClinicianWhatIfScreen} options={{ title: 'What-if & promote' }} />
      <TriageStack.Screen name="PatientAudit" component={PatientAuditScreen} options={{ title: 'Audit trail' }} />
    </TriageStack.Navigator>
  );
}

const PatientsStack = createNativeStackNavigator<PatientsStackParamList>();
function PatientsNavigator() {
  return (
    <PatientsStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <PatientsStack.Screen name="HospitalPatients" component={HospitalPatientsScreen} options={{ title: 'Patients' }} />
      <PatientsStack.Screen name="CreatePatient" component={CreatePatientScreen} options={{ title: 'New patient' }} />
      <PatientsStack.Screen name="EhrIntakeForPatient" component={EhrIntakeForPatientScreen} options={{ title: 'EHR intake' }} />
      <PatientsStack.Screen name="EhrUpload" component={EhrUploadScreen} options={{ title: 'Upload document' }} />
      <PatientsStack.Screen name="EhrManualEntry" component={EhrManualEntryScreen} options={{ title: 'Manual entry' }} />
    </PatientsStack.Navigator>
  );
}

const ToolsStack = createNativeStackNavigator<ToolsStackParamList>();
function ToolsNavigator() {
  return (
    <ToolsStack.Navigator screenOptions={{ ...headerOptions, headerRight: () => <ProfileHeaderButton /> }}>
      <ToolsStack.Screen name="LinkCodes" component={LinkCodesScreen} options={{ title: 'Link codes' }} />
      <ToolsStack.Screen name="DevicesAdmin" component={DevicesAdminScreen} options={{ title: 'Devices' }} />
      <ToolsStack.Screen name="HospitalManagement" component={HospitalManagementScreen} options={{ title: 'Hospital' }} />
    </ToolsStack.Navigator>
  );
}

const DoctorTabs = createBottomTabNavigator<DoctorTabsParamList>();

export function DoctorTabsNavigator() {
  return (
    <DoctorTabs.Navigator
      screenOptions={{
        headerShown: false,
        tabBarActiveTintColor: colors.primary,
        tabBarInactiveTintColor: colors.muted,
        tabBarStyle: { backgroundColor: colors.surface, borderTopColor: colors.line, height: 62, paddingBottom: 8, paddingTop: 6 },
        tabBarLabelStyle: { fontSize: 11, fontWeight: '600' },
      }}
    >
      <DoctorTabs.Screen name="TriageTab" component={TriageNavigator} options={{ title: 'Triage', tabBarIcon: tabIcon('pulse-outline', 'pulse') }} />
      <DoctorTabs.Screen name="PatientsTab" component={PatientsNavigator} options={{ title: 'Patients', tabBarIcon: tabIcon('people-outline', 'people') }} />
      <DoctorTabs.Screen name="ToolsTab" component={ToolsNavigator} options={{ title: 'Clinic', tabBarIcon: tabIcon('medkit-outline', 'medkit') }} />
      <DoctorTabs.Screen name="DoctorProfileTab" component={ProfileNavigator} options={{ title: 'Profile', tabBarIcon: tabIcon('person-circle-outline', 'person-circle') }} />
    </DoctorTabs.Navigator>
  );
}
