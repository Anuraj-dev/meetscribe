import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import "widget/Model.js" as Model

// Reads the meetscribe daemon's state file and runs its CLI for the bar and panel.
// Reads only: the daemon owns state.json. Writes go through the CLI.
Item {
  id: root

  property var shell: null
  property var manifest: null

  // Set by the bar widget from the command setting. Model.plan validates it.
  property string command: Model.DEFAULT_COMMAND

  readonly property string statePath: {
    var dir = Quickshell.env("XDG_RUNTIME_DIR")
    return dir ? dir + "/meetscribe/state.json" : ""
  }

  // Parsed state. Rebuilt on every read and by the poll timer.
  property var view: Model.offlineView()
  // Local clock in seconds. Drives the elapsed time and the stale-state check.
  property double nowS: Date.now() / 1000
  // Set when the last CLI action exited non-zero, cleared when the next one starts.
  property bool actionFailed: false
  readonly property bool cliRunning: cli.running

  function refresh() {
    nowS = Date.now() / 1000
    view = Model.parseState(stateFile.text(), nowS)
  }

  // Runs the action when the view allows it. Detached launches (open app, open notes)
  // do not hold the CLI slot. A CLI action already in flight drops the new one.
  function perform(action) {
    var p = Model.plan(action, view, command)
    if (!p) return
    if (p.detached) {
      Util.execArgv(p.argv)
      return
    }
    if (cli.running) return
    actionFailed = false
    cli.command = ["bash", "-lc", 'exec "$@"', "bash"].concat(p.argv)
    cli.running = true
  }

  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    blockLoading: false
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.refresh()
    onLoadFailed: root.refresh()
  }

  // Polls at a rate that depends on the state. The file is rewritten about once a
  // second while recording, so a slow poll would lag the elapsed time.
  Timer {
    id: poll
    interval: Model.pollIntervalMs(root.view.kind)
    repeat: true
    running: true
    onTriggered: {
      if (root.statePath !== "") stateFile.reload()
      root.refresh()
    }
  }

  Process {
    id: cli
    onExited: function(exitCode, exitStatus) {
      root.actionFailed = exitCode !== 0
      root.refresh()
    }
  }

  Component.onCompleted: refresh()
}
