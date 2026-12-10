import { useCallback, useState } from 'react';
import { AppState } from 'react-native';
import { useFocusEffect } from 'expo-router';
import { AuthResponse, getStreakStatus } from './auth-api';

export function usePracticeStreak(auth: AuthResponse | null) {
  const [snapshot, setSnapshot] = useState<{ session: AuthResponse; streak: number } | null>(null);

  useFocusEffect(useCallback(() => {
    if (!auth) return;
    let version = 0;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      if (!auth) return;
      clearTimeout(timer);
      const request = ++version;
      let delay = 60_000;
      try {
        const status = await getStreakStatus(auth.token);
        if (request !== version) return;
        setSnapshot({ session: auth, streak: status.streak });
        delay = (status.refresh_after_seconds ?? 60) * 1000;
      } catch {
        // Keep the last known value while offline.
      }
      if (request === version) timer = setTimeout(refresh, Math.max(delay, 1000));
    }
    void refresh();
    const subscription = AppState.addEventListener('change', state => {
      if (state === 'active') void refresh();
    });
    return () => {
      version++;
      clearTimeout(timer);
      subscription.remove();
    };
  }, [auth]));

  return snapshot && snapshot.session === auth ? snapshot.streak : auth?.user.streak ?? 0;
}
