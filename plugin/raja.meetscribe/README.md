# raja.meetscribe

Omarchy shell plugin for the `meetscribe` daemon. The bar shows whether a meeting
is recording, how long it has run, and whether the daemon is finalizing. Click the
icon for a panel with the live transcript, speaker levels, the latest notes TL;DR,
and the controls.

## Behavior

| State | Bar | Notes |
| --- | --- | --- |
| recording | pulsing dot, elapsed `mm:ss` (or `h:mm:ss`) | tooltip shows status, time and title |
| finalizing | spinning glyph, "Finalizing" label | Start, Stop and Summarize are disabled |
| idle | dimmed mic | |
| error | warning glyph | panel shows the daemon's error text |
| offline | dimmed mic | no daemon, or state file older than 15 s while recording |

Left click toggles the panel. Right click runs `meetscribe toggle`.

Panel keys: Space or Return runs the primary action (Start or Stop), `m` marks,
`s` summarizes, `o` opens the app, Tab moves to the neighbouring panel, Escape closes.

## Data

The plugin only reads `$XDG_RUNTIME_DIR/meetscribe/state.json` (version 1). It
polls every second while recording, every 2 s while finalizing, and every 5 s
otherwise, and reloads on file change. Writes go through the CLI:

- `meetscribe toggle|start|stop|mark` (attached, one at a time)
- `meetscribe summarize` (`--live` while recording)
- `omarchy launch tui --app-id=meetscribe <command>` opens the app in a terminal
- `xdg-open <notes_path>` opens the latest notes; only absolute `.md` paths are used

Every value from `state.json` is untrusted. Text is shown as plain text and
clamped to 200 characters. The command setting must be a plain name or absolute
path, otherwise the default `meetscribe` is used.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `barDisplay` | `Icon + timer` | `Icon only` hides the elapsed time |
| `hideWhenIdle` | `false` | hides the widget unless recording or in error (also hides when offline) |
| `command` | `meetscribe` | executable name or absolute path |

## Layout

```
manifest.json          plugin manifest (service + bar-widget)
Service.qml            state file reader and CLI runner
widget/Model.js        pure logic: parsing, labels, enabled actions, argv plans
widget/BarWidget.qml   bar button, tooltip, pulse and spinner
widget/Panel.qml       KeyboardPanel with transcript, meters, notes and controls
i18n/en.json           strings (plural entries are CLDR objects)
test/model.test.js     node:test suite for Model.js and the i18n catalog
```

## Install

Not installed by this repo. To try it locally:

```bash
ln -s "$PWD" ~/.config/omarchy/plugins/raja.meetscribe
omarchy plugin validate ~/.config/omarchy/plugins/raja.meetscribe
omarchy plugin enable raja.meetscribe --section right
```

## Tests

```bash
node --test plugin/raja.meetscribe/test/
```

The tests cover state parsing (missing, invalid, oversized, stale), text clamping
and markup literal handling, action enablement, argv plans, bar labels and the
i18n catalog. They do not drive the QML; the bar and panel need a real Omarchy
session to check.
