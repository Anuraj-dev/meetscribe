// Watches one Meet tab and reports {in_call, muted, code} to the service worker.
//
// An event goes out on every change, plus a heartbeat every 2 s while in a call carrying the
// full state, so a lost event heals on the next heartbeat. The daemon treats a report as
// stale after 6 s and then keeps all mic speech, so silence from here is always safe.
// A tab that never joins a call sends nothing.

const HEARTBEAT_MS = 2000;
const CHECK_DELAY_MS = 100; // coalesces bursts of DOM mutations into one check
const session = crypto.randomUUID(); // tells tabs apart; a reload is a new session

let last = { in_call: false, muted: null, code: null };
let checkTimer = null;
let stopped = false;

function snapshot() {
  const code = MeetDom.meetingCode(location.pathname);
  const inCall = code !== null && MeetDom.isInCall(document);
  return { in_call: inCall, muted: inCall ? MeetDom.readMuted(document) : null, code: inCall ? code : null };
}

function same(a, b) {
  return a.in_call === b.in_call && a.muted === b.muted && a.code === b.code;
}

async function send(reason, state) {
  if (stopped) return;
  // Shape documented in docs/ARCHITECTURE.md ("Meet extension"). Later versions add fields.
  const event = { v: 1, type: 'meet_state', reason, ts: Date.now(), session, ...state };
  try {
    await chrome.runtime.sendMessage(event);
  } catch (err) {
    if (!chrome.runtime?.id) {
      stop(); // the extension was reloaded or removed; this copy of the script is orphaned
      return;
    }
    console.debug('[meetscribe] send failed; the next heartbeat retries:', err.message);
  }
}

function check() {
  checkTimer = null;
  const now = snapshot();
  if (same(now, last)) return;
  last = now;
  console.debug('[meetscribe] state', now);
  send('change', now);
}

function scheduleCheck() {
  if (checkTimer === null && !stopped) checkTimer = setTimeout(check, CHECK_DELAY_MS);
}

const observer = new MutationObserver(scheduleCheck);
observer.observe(document.documentElement, {
  subtree: true,
  childList: true,
  attributes: true,
  attributeFilter: MeetDom.WATCHED_ATTRIBUTES,
});

const heartbeat = setInterval(() => {
  check();
  if (last.in_call) send('heartbeat', last);
}, HEARTBEAT_MS);

// Closing or navigating away from a call: say so, best effort.
addEventListener('pagehide', () => {
  if (last.in_call) send('change', { in_call: false, muted: null, code: null });
});

function stop() {
  stopped = true;
  observer.disconnect();
  clearInterval(heartbeat);
  if (checkTimer !== null) clearTimeout(checkTimer);
}

check();
