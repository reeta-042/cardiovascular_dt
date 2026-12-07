import { create } from 'zustand';

interface DeepLinkState {
  pendingCode: string | null;
  setPendingCode: (code: string | null) => void;
}

export const useDeepLinkStore = create<DeepLinkState>((set) => ({
  pendingCode: null,
  setPendingCode: (code) => set({ pendingCode: code }),
}));

export function extractLinkCode(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    const code = parsed.searchParams.get('code');
    if (code) return code.trim().toUpperCase();
  } catch {
    // fall through to regex
  }
  const match = url.match(/[?&]code=([A-Za-z0-9-]+)/);
  return match ? match[1].trim().toUpperCase() : null;
}
