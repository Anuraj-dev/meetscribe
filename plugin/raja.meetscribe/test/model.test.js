"use strict"

const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const path = require("node:path")

const Model = require("../widget/Model.js")

const ROOT = path.resolve(__dirname, "..")
const NOW = 1_800_000_000

function state(fields) {
  return JSON.stringify(Object.assign({ version: 1, updated_at: NOW, status: "idle" }, fields))
}

function recording(fields) {
  return state(Object.assign({
    status: "recording",
    meeting: { id: "m1", title: "Standup", started_at: NOW - 125, elapsed_s: 125, segments: 3, marks: 1, speakers: [] }
  }, fields))
}

test("parseState falls back to offline for missing, empty, invalid, wrong-version and oversized input", () => {
  for (const raw of [undefined, null, "", "   ", "{not json", "[]", "null", state({ version: 2 }), "x".repeat(262145)]) {
    const view = Model.parseState(raw, NOW)
    assert.equal(view.kind, "offline", `input ${String(raw).slice(0, 20)}`)
    assert.equal(view.meeting, null)
    assert.deepEqual(view.lines, [])
  }
})

test("parseState accepts idle, recording, finalizing and error", () => {
  assert.equal(Model.parseState(state({}), NOW).kind, "idle")
  assert.equal(Model.parseState(recording({}), NOW).kind, "recording")
  assert.equal(Model.parseState(state({ status: "finalizing" }), NOW).kind, "finalizing")
  const err = Model.parseState(state({ status: "error", error: "mic lost" }), NOW)
  assert.equal(err.kind, "error")
  assert.equal(err.error, "mic lost")
})

test("unknown status and unknown busy values are dropped", () => {
  assert.equal(Model.parseState(state({ status: "weird" }), NOW).kind, "offline")
  assert.equal(Model.parseState(state({ busy: "loading models" }), NOW).busy, "loadingModels")
  assert.equal(Model.parseState(state({ busy: "transcribing" }), NOW).busy, "transcribing")
  assert.equal(Model.parseState(state({ busy: "writing notes" }), NOW).busy, "writingNotes")
  assert.equal(Model.parseState(state({ busy: "rm -rf" }), NOW).busy, "")
})

test("a recording whose updated_at is older than the stale window reads as offline", () => {
  const stale = recording({ updated_at: NOW - (Model.STALE_RECORDING_S + 1) })
  assert.equal(Model.parseState(stale, NOW).kind, "offline")
  const fresh = recording({ updated_at: NOW - 5 })
  assert.equal(Model.parseState(fresh, NOW).kind, "recording")
  assert.equal(Model.parseState(recording({ updated_at: NOW - 60 }), undefined).kind, "recording")
})

test("offline keeps notes and last meeting for the panel but drops live fields", () => {
  const raw = state({
    status: "recording",
    updated_at: NOW - 60,
    meeting: { id: "m1", title: "Live", started_at: NOW - 600, speakers: [{ name: "Ann" }] },
    last_lines: [{ t: 1, speaker: "Ann", text: "hi" }],
    levels: { me: 0.5, others: 0.5 },
    notes: { meeting_id: "m0", kind: "final", tldr: "Shipped it", updated_at: NOW - 100 },
    last_meeting: { id: "m0", title: "Done", notes_path: "/home/u/notes/m0.md" }
  })
  const view = Model.parseState(raw, NOW)
  assert.equal(view.kind, "offline")
  assert.equal(view.meeting, null)
  assert.deepEqual(view.lines, [])
  assert.deepEqual(view.levels, { me: 0, others: 0 })
  assert.equal(view.notes.tldr, "Shipped it")
  assert.equal(view.lastMeeting.notesPath, "/home/u/notes/m0.md")
})

test("meeting fields are parsed and clamped", () => {
  const view = Model.parseState(recording({
    meeting: { id: "m1", title: "T", started_at: NOW - 10, elapsed_s: -4, segments: -2.7, marks: 2 }
  }), NOW)
  assert.equal(view.meeting.id, "m1")
  assert.equal(view.meeting.elapsedS, 0)
  assert.equal(view.meeting.segments, 0)
  assert.equal(view.meeting.marks, 2)
})

test("text is one line, control and bidi characters are stripped, and length is capped", () => {
  assert.equal(Model.clampText("a\u0007b\nc"), "a b c")
  assert.equal(Model.clampText("‮abc⁩"), "abc")
  assert.equal(Model.clampText(undefined), "")
  assert.equal(Model.clampText(42), "")
  assert.equal(Model.clampText("x".repeat(Model.MAX_TEXT)), "x".repeat(Model.MAX_TEXT))

  const long = Model.clampText("y".repeat(300))
  assert.equal(long.length, Model.MAX_TEXT)
  assert.ok(long.endsWith("…"))
})

test("a cut never leaves a lone high surrogate", () => {
  const input = "a".repeat(198) + "😀" + "bbb"
  assert.equal(Model.clampText(input, 200), "a".repeat(198) + "…")
})

test("markup-shaped text stays literal", () => {
  const view = Model.parseState(recording({
    meeting: { id: "m1", title: "<img src=x onerror=alert(1)>", started_at: NOW - 10, speakers: [{ name: "<b>Ann</b>" }] },
    last_lines: [{ t: 1, speaker: "<b>Ann</b>", text: "<i>hi</i>&amp;" }]
  }), NOW)
  assert.equal(view.meeting.title, "<img src=x onerror=alert(1)>")
  assert.equal(view.meeting.speakers[0], "<b>Ann</b>")
  assert.equal(view.lines[0].speaker, "<b>Ann</b>")
  assert.equal(view.lines[0].text, "<i>hi</i>&amp;")
})

test("last_lines keeps the newest 4 and the panel shows the newest 3", () => {
  const lines = ["l0", "l1", "l2", "l3", "l4", "l5"].map((text, i) => ({ t: i, speaker: "A", text }))
  const view = Model.parseState(recording({ last_lines: lines }), NOW)
  assert.deepEqual(view.lines.map((l) => l.text), ["l2", "l3", "l4", "l5"])
  assert.deepEqual(Model.transcriptRows(view).map((l) => l.text), ["l3", "l4", "l5"])
  assert.deepEqual(Model.transcriptRows(null), [])
})

test("speakers are deduplicated and capped at 8", () => {
  const names = ["Ann", "Ann", "Bob", "", "  ", 3, "C0", "C1", "C2", "C3", "C4", "C5"]
  const view = Model.parseState(recording({
    meeting: { id: "m1", title: "T", started_at: NOW - 10, speakers: names.map((name) => ({ name })) }
  }), NOW)
  assert.deepEqual(view.meeting.speakers, ["Ann", "Bob", "C0", "C1", "C2", "C3", "C4", "C5"])
  assert.equal(view.meeting.speakers.length, Model.MAX_SPEAKERS)
})

test("levels are clamped to 0..1 and non-numbers become 0", () => {
  const view = Model.parseState(state({ levels: { me: 2, others: -0.5 } }), NOW)
  assert.deepEqual(view.levels, { me: 1, others: 0 })
  assert.deepEqual(Model.parseState(state({ levels: { me: "x" } }), NOW).levels, { me: 0, others: 0 })
  assert.deepEqual(Model.parseState(state({ levels: "loud" }), NOW).levels, { me: 0, others: 0 })
})

test("notes kind and last meeting path are validated", () => {
  const view = Model.parseState(state({
    notes: { meeting_id: "m1", kind: "bogus", tldr: "t", updated_at: NOW },
    last_meeting: { id: "m1", title: "T", notes_path: "relative.md" }
  }), NOW)
  assert.equal(view.notes.kind, "")
  assert.equal(view.lastMeeting.notesPath, "")
  const live = Model.parseState(state({ notes: { kind: "live", updated_at: NOW } }), NOW)
  assert.equal(live.notes.kind, "live")
})

test("isOpenableNotesPath accepts absolute markdown paths only", () => {
  assert.equal(Model.isOpenableNotesPath("/home/u/notes/a.md"), true)
  assert.equal(Model.isOpenableNotesPath("relative.md"), false)
  assert.equal(Model.isOpenableNotesPath("/home/u/notes/a.txt"), false)
  assert.equal(Model.isOpenableNotesPath("/x\n.md"), false)
  assert.equal(Model.isOpenableNotesPath("/" + "a".repeat(4100) + ".md"), false)
  assert.equal(Model.isOpenableNotesPath(""), false)
  assert.equal(Model.isOpenableNotesPath(null), false)
})

test("safeCommand accepts plain names and absolute paths and falls back otherwise", () => {
  assert.equal(Model.safeCommand("meetscribe"), "meetscribe")
  assert.equal(Model.safeCommand("  /usr/bin/meetscribe  "), "/usr/bin/meetscribe")
  assert.equal(Model.safeCommand("a".repeat(200)), "a".repeat(200))
  for (const bad of ["--evil", "meetscribe; rm -rf", "$(id)", "", "   ", "a".repeat(201), 5, "a b", "`id`"]) {
    assert.equal(Model.safeCommand(bad), Model.DEFAULT_COMMAND, `input ${JSON.stringify(bad)}`)
  }
})

test("formatElapsed uses mm:ss and h:mm:ss", () => {
  assert.equal(Model.formatElapsed(0), "00:00")
  assert.equal(Model.formatElapsed(65), "01:05")
  assert.equal(Model.formatElapsed(3599), "59:59")
  assert.equal(Model.formatElapsed(3600), "1:00:00")
  assert.equal(Model.formatElapsed(3725.9), "1:02:05")
  assert.equal(Model.formatElapsed(-5), "00:00")
  assert.equal(Model.formatElapsed(NaN), "00:00")
})

test("elapsedSeconds prefers started_at against the clock and falls back to elapsed_s", () => {
  const withStart = Model.parseState(recording({}), NOW)
  assert.equal(Model.elapsedSeconds(withStart, NOW), 125)
  const noStart = Model.parseState(recording({
    meeting: { id: "m1", title: "T", started_at: 0, elapsed_s: 42 }
  }), NOW)
  assert.equal(Model.elapsedSeconds(noStart, NOW), 42)
  assert.equal(Model.elapsedSeconds(Model.parseState(state({}), NOW), NOW), 0)
  assert.equal(Model.elapsedSeconds(null, NOW), 0)
})

test("showsTimer and asBool read settings leniently", () => {
  assert.equal(Model.showsTimer("Icon + timer"), true)
  assert.equal(Model.showsTimer("Icon only"), false)
  assert.equal(Model.showsTimer("  Icon Only "), false)
  assert.equal(Model.showsTimer(undefined), true)
  assert.equal(Model.showsTimer(null), true)
  assert.equal(Model.asBool(true, false), true)
  assert.equal(Model.asBool("true", false), true)
  assert.equal(Model.asBool("false", true), false)
  assert.equal(Model.asBool(undefined, true), true)
  assert.equal(Model.asBool("yes", false), false)
})

test("isEnabled matrix per state", () => {
  const idle = Model.offlineView()
  idle.kind = "idle"
  const rec = Model.parseState(recording({}), NOW)
  const fin = Model.parseState(state({ status: "finalizing" }), NOW)
  const writing = Model.parseState(state({ busy: "writing notes" }), NOW)
  const noNotes = Model.offlineView()

  assert.equal(Model.isEnabled("start", idle), true)
  assert.equal(Model.isEnabled("start", rec), false)
  assert.equal(Model.isEnabled("stop", rec), true)
  assert.equal(Model.isEnabled("stop", idle), false)
  assert.equal(Model.isEnabled("mark", rec), true)
  assert.equal(Model.isEnabled("mark", idle), false)
  assert.equal(Model.isEnabled("summarize", idle), true)
  assert.equal(Model.isEnabled("summarize", rec), true)
  assert.equal(Model.isEnabled("summarize", writing), false)
  assert.equal(Model.isEnabled("openApp", noNotes), true)
  assert.equal(Model.isEnabled("openNotes", noNotes), false)
  assert.equal(Model.isEnabled("toggle", idle), true)
  assert.equal(Model.isEnabled("toggle", fin), false)
  assert.equal(Model.isEnabled("start", fin), false)
  assert.equal(Model.isEnabled("stop", fin), false)
  assert.equal(Model.isEnabled("mark", fin), false)
  assert.equal(Model.isEnabled("summarize", fin), false)
  assert.equal(Model.isEnabled("bogus", idle), false)
  assert.equal(Model.isEnabled("start", null), true)
})

test("openNotes is enabled only with a valid notes path", () => {
  const withNotes = Model.parseState(state({
    last_meeting: { id: "m0", title: "T", notes_path: "/home/u/notes/m0.md" }
  }), NOW)
  assert.equal(Model.isEnabled("openNotes", withNotes), true)
})

test("primaryAction is stop while recording and start otherwise", () => {
  assert.equal(Model.primaryAction(Model.parseState(recording({}), NOW)), "stop")
  assert.equal(Model.primaryAction(Model.parseState(state({}), NOW)), "start")
  assert.equal(Model.primaryAction(null), "start")
})

test("plan returns argv for each enabled action and null when disabled", () => {
  const idle = Model.parseState(state({}), NOW)
  const rec = Model.parseState(recording({}), NOW)
  const withNotes = Model.parseState(state({
    last_meeting: { id: "m0", title: "T", notes_path: "/home/u/notes/m0.md" }
  }), NOW)

  assert.deepEqual(Model.plan("start", idle, "meetscribe"), { argv: ["meetscribe", "start"], detached: false })
  assert.deepEqual(Model.plan("stop", rec, "meetscribe"), { argv: ["meetscribe", "stop"], detached: false })
  assert.deepEqual(Model.plan("mark", rec, "meetscribe"), { argv: ["meetscribe", "mark"], detached: false })
  assert.deepEqual(Model.plan("toggle", idle, "meetscribe"), { argv: ["meetscribe", "toggle"], detached: false })
  assert.deepEqual(Model.plan("summarize", idle, "meetscribe"), { argv: ["meetscribe", "summarize"], detached: false })
  assert.deepEqual(Model.plan("summarize", rec, "meetscribe"), { argv: ["meetscribe", "summarize", "--live"], detached: false })
  assert.deepEqual(Model.plan("openApp", idle, "meetscribe"), {
    argv: ["omarchy", "launch", "tui", "--app-id=meetscribe", "meetscribe"],
    detached: true
  })
  assert.deepEqual(Model.plan("openNotes", withNotes, "meetscribe"), {
    argv: ["xdg-open", "/home/u/notes/m0.md"],
    detached: true
  })

  assert.equal(Model.plan("openNotes", idle, "meetscribe"), null)
  assert.equal(Model.plan("start", rec, "meetscribe"), null)
  assert.equal(Model.plan("stop", idle, "meetscribe"), null)
  assert.equal(Model.plan("bogus", idle, "meetscribe"), null)
})

test("plan uses the configured command as argv[0] and never splits it", () => {
  const idle = Model.parseState(state({}), NOW)
  assert.deepEqual(Model.plan("start", idle, "/opt/bin/meetscribe").argv, ["/opt/bin/meetscribe", "start"])
  assert.deepEqual(Model.plan("start", idle, "--evil").argv, ["meetscribe", "start"])
  assert.deepEqual(Model.plan("start", idle, "meetscribe; rm -rf ~").argv, ["meetscribe", "start"])
  assert.deepEqual(Model.plan("start", null, "meetscribe").argv, ["meetscribe", "start"])
})

test("keyAction maps m, s and o case-insensitively and ignores everything else", () => {
  assert.equal(Model.keyAction("m"), "mark")
  assert.equal(Model.keyAction("M"), "mark")
  assert.equal(Model.keyAction("s"), "summarize")
  assert.equal(Model.keyAction("o"), "openApp")
  assert.equal(Model.keyAction("x"), "")
  assert.equal(Model.keyAction(""), "")
  assert.equal(Model.keyAction("constructor"), "")
  assert.equal(Model.keyAction("__proto__"), "")
  assert.equal(Model.keyAction(undefined), "")
})

test("labelKey returns translation keys for known actions only", () => {
  assert.equal(Model.labelKey("start"), "button.start")
  assert.equal(Model.labelKey("stop"), "button.stop")
  assert.equal(Model.labelKey("openNotes"), "button.openNotes")
  assert.equal(Model.labelKey("bogus"), "")
  assert.equal(Model.labelKey("constructor"), "")
})

test("barModel for recording shows the timer, pulses and is urgent", () => {
  const view = Model.parseState(recording({}), NOW)
  const bar = Model.barModel(view, NOW, true, false)
  assert.equal(bar.visible, true)
  assert.equal(bar.kind, "recording")
  assert.equal(bar.glyph, "")
  assert.equal(bar.statusKey, "status.recording")
  assert.equal(bar.clock, "02:05")
  assert.equal(bar.timer, "02:05")
  assert.equal(bar.title, "Standup")
  assert.equal(bar.pulse, true)
  assert.equal(bar.spin, false)
  assert.equal(bar.dimmed, false)
  assert.equal(bar.urgent, true)
  assert.equal(bar.labelKey, "")
})

test("barModel hides the timer text for icon-only display", () => {
  const bar = Model.barModel(Model.parseState(recording({}), NOW), NOW, false, false)
  assert.equal(bar.timer, "")
  assert.equal(bar.clock, "02:05")
})

test("barModel hides idle and offline when hideWhenIdle is set, never recording or error", () => {
  const idle = Model.parseState(state({}), NOW)
  const offline = Model.parseState("", NOW)
  const err = Model.parseState(state({ status: "error" }), NOW)
  assert.equal(Model.barModel(idle, NOW, true, true).visible, false)
  assert.equal(Model.barModel(offline, NOW, true, true).visible, false)
  assert.equal(Model.barModel(idle, NOW, true, false).visible, true)
  assert.equal(Model.barModel(err, NOW, true, true).visible, true)
  assert.equal(Model.barModel(Model.parseState(recording({}), NOW), NOW, true, true).visible, true)
})

test("barModel dims idle and offline and only spins finalizing", () => {
  const idle = Model.barModel(Model.parseState(state({}), NOW), NOW, true, false)
  assert.equal(idle.dimmed, true)
  assert.equal(idle.glyph, "")
  assert.equal(idle.pulse, false)
  assert.equal(idle.urgent, false)

  const offline = Model.barModel(Model.offlineView(), NOW, true, false)
  assert.equal(offline.dimmed, true)
  assert.equal(offline.statusKey, "status.offline")

  const fin = Model.barModel(Model.parseState(state({ status: "finalizing" }), NOW), NOW, true, false)
  assert.equal(fin.spin, true)
  assert.equal(fin.labelKey, "bar.finalizing")
  assert.equal(fin.glyph, "")
  assert.equal(fin.timer, "")
  assert.equal(Model.barModel(Model.parseState(state({ status: "finalizing" }), NOW), NOW, false, false).labelKey, "")

  const err = Model.barModel(Model.parseState(state({ status: "error" }), NOW), NOW, true, false)
  assert.equal(err.glyph, "")
  assert.equal(err.urgent, true)
  assert.equal(err.pulse, false)
})

test("barModel tolerates a missing view", () => {
  assert.equal(Model.barModel(null, NOW, true, false).kind, "offline")
})

test("notesAge returns null without notes or time, and buckets by minutes", () => {
  assert.equal(Model.notesAge(null, NOW), null)
  assert.equal(Model.notesAge(Model.offlineView(), NOW), null)
  const withNotes = (updatedAt) => Model.parseState(state({ notes: { kind: "live", updated_at: updatedAt } }), NOW)
  assert.equal(Model.notesAge(withNotes(0), NOW), null)
  assert.deepEqual(Model.notesAge(withNotes(NOW), NOW), { key: "notes.updatedNow", count: 0 })
  assert.deepEqual(Model.notesAge(withNotes(NOW - 30), NOW), { key: "notes.updatedNow", count: 0 })
  assert.deepEqual(Model.notesAge(withNotes(NOW - 150), NOW), { key: "notes.updatedMinutes", count: 2 })
  assert.equal(Model.notesAge(withNotes(NOW - 10), NaN), null)
})

test("pollIntervalMs is 1 s while recording, 2 s while finalizing, 5 s otherwise", () => {
  assert.equal(Model.pollIntervalMs("recording"), 1000)
  assert.equal(Model.pollIntervalMs("finalizing"), 2000)
  assert.equal(Model.pollIntervalMs("idle"), 5000)
  assert.equal(Model.pollIntervalMs("offline"), 5000)
  assert.equal(Model.pollIntervalMs("error"), 5000)
})

test("fill substitutes once and never rescans inserted values", () => {
  assert.equal(Model.fill("Hi %1, %2", ["%2", "ok"]), "Hi %2, ok")
  assert.equal(Model.fill("%1 and %2", ["%2", "%1"]), "%2 and %1")
  assert.equal(Model.fill("%3 %1", ["a"]), "%3 a")
  assert.equal(Model.fill("%0 %1", ["a"]), "%0 a")
  assert.equal(Model.fill("no args", []), "no args")
})

test("keyword and config constants stay in the contract", () => {
  assert.equal(Model.SCHEMA_VERSION, 1)
  assert.equal(Model.MAX_LINES, 4)
  assert.equal(Model.SHOWN_LINES, 3)
  assert.equal(Model.DEFAULT_COMMAND, "meetscribe")
})

test("every translation key the model can return exists in en.json", () => {
  const en = JSON.parse(fs.readFileSync(path.join(ROOT, "i18n", "en.json"), "utf8"))
  for (const key of Model.referencedKeys()) {
    assert.ok(Object.prototype.hasOwnProperty.call(en, key), `missing key ${key}`)
  }
  assert.equal(typeof en["notes.updatedMinutes"], "object")
  assert.equal(typeof en["notes.updatedMinutes"].one, "string")
  assert.equal(typeof en["notes.updatedMinutes"].other, "string")
  for (const key of Object.keys(en)) {
    if (typeof en[key] === "object") {
      assert.equal(typeof en[key].one, "string", `${key} needs one`)
      assert.equal(typeof en[key].other, "string", `${key} needs other`)
    } else {
      assert.equal(typeof en[key], "string", `${key} must be a string or a CLDR plural object`)
    }
  }
})

test("every literal t() and tn() key in the QML files exists in en.json", () => {
  const en = JSON.parse(fs.readFileSync(path.join(ROOT, "i18n", "en.json"), "utf8"))
  const files = []
  for (const dir of [ROOT, path.join(ROOT, "widget")]) {
    for (const name of fs.readdirSync(dir)) {
      if (name.endsWith(".qml")) files.push(path.join(dir, name))
    }
  }
  assert.ok(files.length >= 2, "expected QML files to scan")
  // A literal followed by " +" is a dynamic prefix; referencedKeys() covers those.
  const pattern = /\b(?:t|tn)\(\s*"([A-Za-z0-9_.]+)"(?!\s*\+)/g
  let found = 0
  for (const file of files) {
    const text = fs.readFileSync(file, "utf8")
    let match
    while ((match = pattern.exec(text)) !== null) {
      found += 1
      assert.ok(Object.prototype.hasOwnProperty.call(en, match[1]), `${path.basename(file)} uses missing key ${match[1]}`)
    }
  }
  assert.ok(found > 0, "expected literal translation keys in the QML")
})
