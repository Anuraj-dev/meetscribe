// Every Google Meet DOM assumption lives here, so a Meet redesign is a one-file fix.
//
// UNVERIFIED until checked on a real Meet call. Meet's class names are obfuscated and change,
// so these use attributes that describe the control instead: `data-is-muted` and `aria-label`
// on the mic toggle, and the aria-label of the leave-call button. aria-labels are localized;
// the English strings below are the fallback after `data-is-muted`, not the primary signal.
// If Meet's UI language is not English, in-call detection relies on the jsname fallback.

const MeetDom = (() => {
  // Meeting codes look like abc-defg-hij.
  const CODE_PATH = /^\/([a-z]{3}-[a-z]{4}-[a-z]{3})(?:$|[/?#])/;

  // The mic toggle. The camera toggle also has data-is-muted, so the label must say microphone.
  const MIC_BUTTON = '[data-is-muted][aria-label*="microphone" i]';
  // Present only once you are in the call (the pre-join screen has a "Join now" button instead).
  const LEAVE_BUTTON = [
    'button[aria-label*="leave call" i]',
    '[role="button"][aria-label*="leave call" i]',
    'button[jsname="CQylAd"]', // Meet's leave-call button id at time of writing; obfuscated
  ].join(',');

  /** The meeting code from a pathname, or null when this page is not a meeting. */
  function meetingCode(pathname) {
    const m = CODE_PATH.exec(pathname);
    return m ? m[1] : null;
  }

  function isInCall(doc) {
    return doc.querySelector(LEAVE_BUTTON) !== null;
  }

  /** true = muted, false = mic on, null = could not tell. */
  function readMuted(doc) {
    const button = doc.querySelector(MIC_BUTTON);
    if (!button) return null;
    const flag = button.getAttribute('data-is-muted');
    if (flag === 'true') return true;
    if (flag === 'false') return false;
    // The label names the action: "Turn on microphone" means it is off now.
    const label = (button.getAttribute('aria-label') || '').toLowerCase();
    if (label.includes('turn on')) return true;
    if (label.includes('turn off')) return false;
    return null;
  }

  return { meetingCode, isInCall, readMuted, WATCHED_ATTRIBUTES: ['data-is-muted', 'aria-label'] };
})();
