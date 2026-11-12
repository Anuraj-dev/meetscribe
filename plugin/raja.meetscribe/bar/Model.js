// Pure logic for raja.meetscribe: state parsing, labels, actions, formatting.
// No Qt imports, so `node --test` runs it. QML imports it with `import "Model.js" as Model`.
//
// Every string in state.json and in the widget settings is untrusted. The
// parse functions clamp and strip control and bidi characters but keep markup
// literal: the QML shows the text with Text.PlainText, and the bar tooltip sink
// is PlainText too (plugins/bar/Bar.qml). Nothing here is ever shell-interpolated.

var SCHEMA_VERSION = 1
var MAX_TEXT = 200
var MAX_STATE_CHARS = 262144
var MAX_PATH = 4096
var MAX_LINES = 4          // state contract: last_lines holds at most 4
var SHOWN_LINES = 3        // the panel shows the newest 3
var MAX_SPEAKERS = 8
var MAX_NAME = 64
var MAX_ID = 120
// A recording state.json is rewritten every second. Older than this means the
// daemon died mid-meeting and left the file behind.
var STALE_RECORDING_S = 15
var DEFAULT_COMMAND = "meetscribe"
var APP_ID = "meetscribe"

// Nerd Font codepoints. Recording is drawn as a dot, idle and offline as a mic,
// finalizing as a spinner glyph (rotated by the QML), error as a warning sign.
var GLYPHS = {
  offline: "\uf130",
  idle: "\uf130",
  recording: "\uf111",
  finalizing: "\uf110",
  error: "\uf071"
}

var ACTION_LABEL_KEYS = {
  start: "button.start",
  stop: "button.stop",
  mark: "button.mark",
  summarize: "button.summarize",
  openApp: "button.openApp",
  openNotes: "button.openNotes"
}

var KEY_ACTIONS = { m: "mark", s: "summarize", o: "openApp" }

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value)
}

function finite(value, fallback) {
  return typeof value === "number" && isFinite(value) ? value : fallback
}

function clamp01(value) {
  return Math.min(1, Math.max(0, finite(value, 0)))
}

function nonNegativeInt(value) {
  return Math.max(0, Math.floor(finite(value, 0)))
}

// Collapse to one line of plain text, strip control and bidi-override characters,
// and cut to `max` characters with an ellipsis. Markup-shaped input stays literal.
function clampText(value, max) {
  if (typeof value !== "string") return ""
  var limit = finite(max, MAX_TEXT)
  var s = value
    .replace(/[\u0000-\u001f\u007f-\u009f\u200e\u200f\u202a-\u202e\u2066-\u2069]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
  if (s.length <= limit) return s
  var cut = s.slice(0, Math.max(0, limit - 1))
  if (/[\uD800-\uDBFF]$/.test(cut)) cut = cut.slice(0, -1)
  return cut + "\u2026"
}

// Replace %1..%9 with args in one pass. Inserted values are never rescanned, so a
// speaker name that contains "%2" cannot corrupt the text placed at %2. Use this
// instead of chained .arg() whenever an argument is user-controlled.
function fill(template, args) {
  return String(template).replace(/%([1-9])/g, function (match, digit) {
    var index = Number(digit) - 1
    return index < args.length && args[index] !== undefined ? String(args[index]) : match
  })
}

function isOpenableNotesPath(path) {
  return typeof path === "string"
    && path.length > 3
    && path.length <= MAX_PATH
    && path.charAt(0) === "/"
    && /\.md$/.test(path)
    && !/[\u0000-\u001f\u007f]/.test(path)
}

// The command setting becomes argv[0], so it must be a plain executable name or
// absolute path. Anything else falls back to the default.
function safeCommand(value) {
  var v = typeof value === "string" ? value.trim() : ""
  return v.length <= 200 && /^\/?[A-Za-z0-9_][A-Za-z0-9_.\/-]*$/.test(v) ? v : DEFAULT_COMMAND
}

function offlineView() {
  return {
    kind: "offline",
    error: "",
    busy: "",
    updatedAt: 0,
    meeting: null,
    levels: { me: 0, others: 0 },
    lines: [],
    notes: null,
    lastMeeting: null
  }
}

function busyKey(value) {
  switch (value) {
    case "loading models": return "loadingModels"
    case "transcribing": return "transcribing"
    case "writing notes": return "writingNotes"
    default: return ""
  }
}

function parseSpeakers(list) {
  var names = []
  if (!Array.isArray(list)) return names
  for (var i = 0; i < list.length && names.length < MAX_SPEAKERS; i++) {
    var name = isObject(list[i]) ? clampText(list[i].name, MAX_NAME) : ""
    if (name !== "" && names.indexOf(name) < 0) names.push(name)
  }
  return names
}

function parseMeeting(meeting) {
  if (!isObject(meeting)) return null
  return {
    id: clampText(meeting.id, MAX_ID),
    title: clampText(meeting.title),
    startedAt: finite(meeting.started_at, 0),
    elapsedS: Math.max(0, finite(meeting.elapsed_s, 0)),
    segments: nonNegativeInt(meeting.segments),
    marks: nonNegativeInt(meeting.marks),
    speakers: parseSpeakers(meeting.speakers)
  }
}

function parseLines(list) {
  var lines = []
  if (!Array.isArray(list)) return lines
  // Keep the newest entries if a writer ever sends more than the contract allows.
  var recent = list.slice(-MAX_LINES)
  for (var i = 0; i < recent.length; i++) {
    var item = recent[i]
    if (!isObject(item)) continue
    lines.push({
      t: finite(item.t, 0),
      speaker: clampText(item.speaker, MAX_NAME),
      text: clampText(item.text)
    })
  }
  return lines
}

function parseNotes(notes) {
  if (!isObject(notes)) return null
  return {
    meetingId: clampText(notes.meeting_id, MAX_ID),
    kind: notes.kind === "live" || notes.kind === "final" ? notes.kind : "",
    tldr: clampText(notes.tldr),
    updatedAt: finite(notes.updated_at, 0)
  }
}

function parseLastMeeting(meeting) {
  if (!isObject(meeting)) return null
  var path = typeof meeting.notes_path === "string" ? meeting.notes_path : ""
  return {
    id: clampText(meeting.id, MAX_ID),
    title: clampText(meeting.title),
    notesPath: isOpenableNotesPath(path) ? path : ""
  }
}

// Turn the raw state.json text into a view the QML can bind to. A missing file,
// bad JSON, or an unknown schema version gives the offline view. Status and busy
// values outside the contract are dropped rather than shown.
function parseState(raw, nowS) {
  var text = typeof raw === "string" ? raw : ""
  if (text.trim() === "" || text.length > MAX_STATE_CHARS) return offlineView()

  var data = null
  try {
    data = JSON.parse(text)
  } catch (error) {
    return offlineView()
  }
  if (!isObject(data) || data.version !== SCHEMA_VERSION) return offlineView()

  var updatedAt = finite(data.updated_at, 0)
  var kind = ["idle", "recording", "finalizing", "error"].indexOf(data.status) >= 0 ? data.status : "offline"
  if (kind === "recording" && isFinite(nowS) && updatedAt > 0 && nowS - updatedAt > STALE_RECORDING_S) {
    kind = "offline"
  }

  var view = {
    kind: kind,
    error: clampText(data.error),
    busy: busyKey(data.busy),
    updatedAt: updatedAt,
    meeting: parseMeeting(data.meeting),
    levels: isObject(data.levels)
      ? { me: clamp01(data.levels.me), others: clamp01(data.levels.others) }
      : { me: 0, others: 0 },
    lines: parseLines(data.last_lines),
    notes: parseNotes(data.notes),
    lastMeeting: parseLastMeeting(data.last_meeting)
  }

  if (kind === "offline") {
    // Live fields are meaningless without a daemon. Keep notes and the last meeting
    // so "Open notes" still works.
    view.meeting = null
    view.lines = []
    view.levels = { me: 0, others: 0 }
    view.busy = ""
  }
  return view
}

function formatElapsed(seconds) {
  var total = isFinite(seconds) && seconds > 0 ? Math.floor(seconds) : 0
  var hours = Math.floor(total / 3600)
  var minutes = Math.floor((total % 3600) / 60)
  var secs = total % 60
  var mm = minutes < 10 ? "0" + minutes : String(minutes)
  var ss = secs < 10 ? "0" + secs : String(secs)
  return hours > 0 ? hours + ":" + mm + ":" + ss : mm + ":" + ss
}

// Seconds into the meeting. Computed from started_at against the local clock
// so the display ticks every second; elapsed_s is only the fallback.
function elapsedSeconds(view, nowS) {
  var meeting = view ? view.meeting : null
  if (!meeting) return 0
  if (meeting.startedAt > 0 && isFinite(nowS)) return Math.max(0, nowS - meeting.startedAt)
  return meeting.elapsedS
}

function showsTimer(display) {
  return String(display === undefined || display === null ? "" : display).trim().toLowerCase() !== "icon only"
}

function asBool(value, fallback) {
  if (typeof value === "boolean") return value
  if (value === "true") return true
  if (value === "false") return false
  return fallback
}

function isEnabled(action, view) {
  var v = view || offlineView()
  var recording = v.kind === "recording"
  var finalizing = v.kind === "finalizing"
  switch (action) {
    case "toggle": return !finalizing
    case "start": return !recording && !finalizing
    case "stop": return recording
    case "mark": return recording
    case "summarize": return !finalizing && v.busy !== "writingNotes"
    case "openApp": return true
    case "openNotes": return !!v.lastMeeting && v.lastMeeting.notesPath !== ""
    default: return false
  }
}

// The Start/Stop button and the Space/Enter key both use this.
function primaryAction(view) {
  return view && view.kind === "recording" ? "stop" : "start"
}

// argv for an action, or null when it is not enabled. `detached` actions are
// launches that can outlive the call, so they must not hold the CLI process slot.
function plan(action, view, command) {
  var v = view || offlineView()
  if (!isEnabled(action, v)) return null
  var cmd = safeCommand(command)
  var recording = v.kind === "recording"
  switch (action) {
    case "toggle":
    case "start":
    case "stop":
    case "mark":
      return { argv: [cmd, action], detached: false }
    case "summarize":
      return { argv: [cmd, "summarize"].concat(recording ? ["--live"] : []), detached: false }
    case "openApp":
      return { argv: ["omarchy", "launch", "tui", "--app-id=" + APP_ID, cmd], detached: true }
    case "openNotes":
      return { argv: ["xdg-open", v.lastMeeting.notesPath], detached: true }
    default:
      return null
  }
}

function keyAction(text) {
  var key = typeof text === "string" ? text.toLowerCase() : ""
  return Object.prototype.hasOwnProperty.call(KEY_ACTIONS, key) ? KEY_ACTIONS[key] : ""
}

function labelKey(action) {
  return Object.prototype.hasOwnProperty.call(ACTION_LABEL_KEYS, action) ? ACTION_LABEL_KEYS[action] : ""
}

// Everything the bar button needs. The QML translates statusKey and labelKey,
// and passes timer, clock and title through as plain text.
function barModel(view, nowS, showTimerLabel, hideWhenIdle) {
  var v = view || offlineView()
  var kind = v.kind
  var clock = kind === "recording" ? formatElapsed(elapsedSeconds(v, nowS)) : ""
  return {
    visible: !(hideWhenIdle && (kind === "idle" || kind === "offline")),
    kind: kind,
    glyph: GLYPHS[kind],
    statusKey: "status." + kind,
    clock: clock,
    timer: showTimerLabel ? clock : "",
    labelKey: kind === "finalizing" && showTimerLabel ? "bar.finalizing" : "",
    title: v.meeting ? v.meeting.title : "",
    pulse: kind === "recording",
    spin: kind === "finalizing",
    dimmed: kind === "idle" || kind === "offline",
    urgent: kind === "recording" || kind === "error"
  }
}

// Age of the notes shown in the panel, as a translation key plus count.
// Returns null when there are no notes or their time is unknown.
function notesAge(view, nowS) {
  var notes = view ? view.notes : null
  if (!notes || !(notes.updatedAt > 0) || !isFinite(nowS)) return null
  var minutes = Math.floor(Math.max(0, nowS - notes.updatedAt) / 60)
  if (minutes < 1) return { key: "notes.updatedNow", count: 0 }
  return { key: "notes.updatedMinutes", count: minutes }
}

// Last transcript lines for the panel, oldest first.
function transcriptRows(view) {
  var lines = view ? view.lines : []
  return lines.slice(-SHOWN_LINES).map(function (line) {
    return { speaker: line.speaker, text: line.text }
  })
}

function pollIntervalMs(kind) {
  if (kind === "recording") return 1000
  if (kind === "finalizing") return 2000
  return 5000
}

// Every translation key this module can return. The tests check each one exists
// in i18n/en.json.
function referencedKeys() {
  var keys = ["bar.finalizing", "notes.updatedNow", "notes.updatedMinutes"]
  var busy = ["loadingModels", "transcribing", "writingNotes"]
  for (var b = 0; b < busy.length; b++) keys.push("busy." + busy[b])
  var kinds = ["offline", "idle", "recording", "finalizing", "error"]
  for (var i = 0; i < kinds.length; i++) keys.push("status." + kinds[i])
  for (var action in ACTION_LABEL_KEYS) keys.push(ACTION_LABEL_KEYS[action])
  return keys
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    SCHEMA_VERSION: SCHEMA_VERSION,
    MAX_TEXT: MAX_TEXT,
    MAX_LINES: MAX_LINES,
    SHOWN_LINES: SHOWN_LINES,
    MAX_SPEAKERS: MAX_SPEAKERS,
    STALE_RECORDING_S: STALE_RECORDING_S,
    DEFAULT_COMMAND: DEFAULT_COMMAND,
    GLYPHS: GLYPHS,
    clampText: clampText,
    fill: fill,
    isOpenableNotesPath: isOpenableNotesPath,
    safeCommand: safeCommand,
    offlineView: offlineView,
    parseState: parseState,
    formatElapsed: formatElapsed,
    elapsedSeconds: elapsedSeconds,
    showsTimer: showsTimer,
    asBool: asBool,
    isEnabled: isEnabled,
    primaryAction: primaryAction,
    plan: plan,
    keyAction: keyAction,
    labelKey: labelKey,
    barModel: barModel,
    notesAge: notesAge,
    transcriptRows: transcriptRows,
    pollIntervalMs: pollIntervalMs,
    referencedKeys: referencedKeys
  }
}
