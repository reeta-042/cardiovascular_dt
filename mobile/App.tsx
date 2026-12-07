import React, { useEffect } from 'react';
import { Linking } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { NavigationContainer } from '@react-navigation/native';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { RootNavigator } from './src/navigation/RootNavigator';
import { useAuthStore } from './src/store/authStore';
import { extractLinkCode, useDeepLinkStore } from './src/store/deepLinkStore';
import { navTheme } from './src/theme';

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
  const setPendingCode = useDeepLinkStore((s) => s.setPendingCode);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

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
