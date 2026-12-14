import React, { useEffect } from 'react';
import { Linking, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { NavigationContainer } from '@react-navigation/native';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useFonts } from 'expo-font';
import { InstrumentSerif_400Regular } from '@expo-google-fonts/instrument-serif/400Regular';
import { InstrumentSerif_400Regular_Italic } from '@expo-google-fonts/instrument-serif/400Regular_Italic';
import { Manrope_400Regular } from '@expo-google-fonts/manrope/400Regular';
import { Manrope_500Medium } from '@expo-google-fonts/manrope/500Medium';
import { Manrope_600SemiBold } from '@expo-google-fonts/manrope/600SemiBold';
import { Manrope_700Bold } from '@expo-google-fonts/manrope/700Bold';
import { Manrope_800ExtraBold } from '@expo-google-fonts/manrope/800ExtraBold';
import { RootNavigator } from './src/navigation/RootNavigator';
import { useAuthStore } from './src/store/authStore';
import { extractLinkCode, useDeepLinkStore } from './src/store/deepLinkStore';
import { navTheme, colors } from './src/theme';
import { Ambient } from './src/components/Ambient';
import { AppText } from './src/components/ui';
import { BrandMark } from './src/components/BrandMark';
import { bleController } from './src/ble/bleController';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
    mutations: {
      retry: 0,
    },
  },
});

export default function App() {
  const bootstrap = useAuthStore((s) => s.bootstrap);
  const authStatus = useAuthStore((s) => s.status);
  const setPendingCode = useDeepLinkStore((s) => s.setPendingCode);
  const [fontsLoaded, fontError] = useFonts({
    InstrumentSerif_400Regular,
    InstrumentSerif_400Regular_Italic,
    Manrope_400Regular,
    Manrope_500Medium,
    Manrope_600SemiBold,
    Manrope_700Bold,
    Manrope_800ExtraBold,
  });

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    bleController.init();
  }, []);

  useEffect(() => {
    if (authStatus === 'signedOut') void bleController.disconnect();
  }, [authStatus]);

  useEffect(() => {
    let mounted = true;
    const handleUrl = (url: string | null | undefined) => {
      const code = extractLinkCode(url);
      if (code && mounted) setPendingCode(code);
    };
    void Linking.getInitialURL().then((url) => handleUrl(url));
    const subscription = Linking.addEventListener('url', (event) => handleUrl(event.url));
    return () => {
      mounted = false;
      subscription.remove();
    };
  }, [setPendingCode]);

  if (!fontsLoaded && !fontError) {
    return (
      <View style={{ flex: 1, backgroundColor: colors.bg }}>
        <Ambient />
        <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}>
          <BrandMark size={76} />
          <AppText variant="kicker" color={colors.muted} style={{ marginTop: 10 }}>
            CALIBRATING
          </AppText>
        </View>
      </View>
    );
  }

  return (
    <SafeAreaProvider>
      <QueryClientProvider client={queryClient}>
        <NavigationContainer theme={navTheme}>
          <StatusBar style="dark" />
          <RootNavigator />
        </NavigationContainer>
      </QueryClientProvider>
    </SafeAreaProvider>
  );
}
