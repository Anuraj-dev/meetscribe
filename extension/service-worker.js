// Relays Meet state from content scripts to the meetscribe native host.
//
// The service worker holds no state that matters: content scripts send the full state with
// every event and heartbeat. `port` is only a cached connection. Chrome may suspend this
// worker at any time; the next message wakes it, `port` starts out null, and we reconnect.
// An open native port also keeps the worker alive while a call is reporting.

const HOST = 'com.meetscribe.host';

let port = null;

function connect() {
  const p = chrome.runtime.connectNative(HOST);
  p.onMessage.addListener((ack) => {
    // {ok, accepted} from the host; accepted=false means meetscribe is not recording.
    if (ack && ack.ok === false) console.warn('[meetscribe] host:', ack.error);
    else console.debug('[meetscribe] host:', ack);
  });
  p.onDisconnect.addListener(() => {
    // e.g. "Specified native messaging host not found." when `meetscribe native-host install`
    // has not run. The next event reconnects.
    console.warn('[meetscribe] native host disconnected:', chrome.runtime.lastError?.message);
    if (port === p) port = null;
  });
  return p;
}

function post(event) {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      port ??= connect();
      port.postMessage(event);
      return;
    } catch (err) {
      // A port that disconnected since we cached it throws; drop it and try a fresh one once.
      console.warn('[meetscribe] post failed:', err.message);
      port = null;
    }
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id || msg?.type !== 'meet_state') return false;
  if (msg.reason === 'change') console.info('[meetscribe] meet', msg.code, 'in_call', msg.in_call, 'muted', msg.muted);
  post(msg);
  sendResponse({ ok: true });
  return false;
});
