import React from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listPromotedScenarios } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Card, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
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
        >
          <Card tone="flat">
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="h3">Scenario {index + 1}</AppText>
              <AppText variant="tiny" color={colors.violet}>
                HYPOTHETICAL
              </AppText>
            </View>
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 19 }} numberOfLines={3}>
              {scenario.clinician_notes || 'No clinician note attached.'}
            </AppText>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 8 }}>
              Shared {formatDateTime(scenario.promoted_at)}
            </AppText>
          </Card>
        </Pressable>
      ))}
    </Screen>
  );
}
