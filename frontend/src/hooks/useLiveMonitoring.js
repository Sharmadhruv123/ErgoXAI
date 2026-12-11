import { useEffect, useState } from 'react';
import { io } from 'socket.io-client';
import { api } from '../services/api';

export function useLiveMonitoring() {
  const [liveState, setLiveState] = useState(null);
  const [latestAlert, setLatestAlert] = useState(null);
  const [socketConnected, setSocketConnected] = useState(false);

  useEffect(() => {
    let mounted = true;
    api
      .getMonitoringLatest()
      .then((data) => {
        if (mounted) setLiveState(data);
      })
      .catch(() => {});

    const socket = io('/', {
      path: '/socket.io',
      transports: ['websocket', 'polling'],
    });

    socket.on('connect', () => {
      if (mounted) setSocketConnected(true);
    });
    socket.on('disconnect', () => {
      if (mounted) setSocketConnected(false);
    });
    socket.on('live_update', (payload) => {
      if (mounted) setLiveState(payload);
    });
    socket.on('alert_triggered', (alert) => {
      if (mounted) setLatestAlert(alert);
    });

    return () => {
      mounted = false;
      socket.disconnect();
    };
  }, []);

  return { liveState, setLiveState, latestAlert, socketConnected };
}
