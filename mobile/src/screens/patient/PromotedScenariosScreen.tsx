import React from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { listPromotedScenarios } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { MarkdownText } from '../../components/MarkdownText';
import { formatDateTime } from '../../lib/format';
import type { PatientHomeStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientHomeStackParamList, 'PromotedScenarios'>;

export function PromotedScenariosScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const query = useQuery({
    queryKey: ['promoted', patientId, 'patient'],
    queryFn: () => listPromotedScenarios(patientId as string, { forPatient: true }),
    enabled: !!patientId,
  });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <ScreenIntro
        kicker="From your clinician"
        title="Shared scenarios"
        subtitle="Simulations your care team chose to walk through with you."
      />
      <HypotheticalBanner text="These are simulations your clinician chose to share. They are not measurements or treatment recommendations." />
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? (
        <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} />
      ) : null}
      {query.data && query.data.length === 0 ? (
        <EmptyState title="No shared scenarios" message="When your clinician promotes a what-if simulation to you, it will appear here." />
      ) : null}
      {query.data?.map((scenario, index) => (
        <Pressable
          key={scenario.scenario_id}
          onPress={() => navigation.navigate('ScenarioDetail', { scenarioId: scenario.scenario_id, title: 'Shared scenario' })}
          style={({ pressed }) => ({ opacity: pressed ? 0.7 : 1 })}
        >
          <Card>
            <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
              <View style={{ flexDirection: 'row', alignItems: 'baseline' }}>
                <AppText
                  style={{
                    fontFamily: fonts.serif,
                    fontSize: 30,
                    lineHeight: 32,
                    color: colors.primary,
                    marginRight: 10,
                  }}
                >
                  {String(index + 1).padStart(2, '0')}
                </AppText>
                <AppText variant="bodyStrong">Scenario</AppText>
              </View>
              <View
                style={{
                  borderWidth: 1,
                  borderColor: colors.lineStrong,
                  borderRadius: radius.pill,
                  paddingHorizontal: 9,
                  paddingVertical: 3,
                }}
              >
                <AppText variant="micro" color={colors.muted}>
                  HYPOTHETICAL
                </AppText>
              </View>
            </View>
            <MarkdownText
              text={scenario.clinician_notes || 'No clinician note attached.'}
              variant="small"
              color={colors.inkSoft}
              style={{ marginTop: 10, lineHeight: 20 }}
            />
            <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.md }}>
              <AppText variant="micro" color={colors.mutedLight}>
                Shared {formatDateTime(scenario.promoted_at)}
              </AppText>
              <Ionicons name="arrow-forward" size={15} color={colors.mutedLight} />
            </View>
          </Card>
        </Pressable>
      ))}
    </Screen>
  );
}
