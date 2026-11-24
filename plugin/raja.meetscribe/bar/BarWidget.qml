pragma ComponentBehavior: Bound

import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

BarWidget {
  id: root
  moduleName: "raja.meetscribe"

  readonly property var svc: bar && bar.shell ? bar.shell.serviceFor("raja.meetscribe") : null
  readonly property var view: svc ? svc.view : Model.offlineView()
  readonly property real nowS: svc ? svc.nowS : 0

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("../i18n") }

  readonly property var display: Model.barModel(
    view,
    nowS,
    Model.showsTimer(setting("barDisplay", "Icon + timer")),
    Model.asBool(setting("hideWhenIdle", false), false))

  readonly property string command: Model.safeCommand(setting("command", Model.DEFAULT_COMMAND))

  // Hover tooltip: "Status · 02:05 · Standup". Every value is plain text, see Model.js.
  function joined(first, second) {
    return Model.fill(strings.t("tooltip.join"), [first, second])
  }
  readonly property string tooltipText: {
    var head = strings.t(display.statusKey)
    if (display.clock !== "") head = joined(head, display.clock)
    return display.title !== "" ? joined(head, display.title) : head
  }

  // The bar copies tooltip text when hover starts, so push the live clock while hovered.
  function refreshHoverTooltip() {
    var target = button
    if (!root.bar || !target || !target.tooltipHovered) return
    if (root.bar.tooltipTarget === target) root.bar.tooltipText = root.tooltipText
    else if (root.bar.pendingTooltipTarget === target) root.bar.pendingTooltipText = root.tooltipText
  }

  function injectPanel() {
    var target = panelLoader.item
    if (!target) return
    if ("bar" in target) target.bar = root.bar
    if ("settings" in target) target.settings = root.settings
    if ("anchorItem" in target) target.anchorItem = button || root
    if ("hostWidget" in target) target.hostWidget = root
  }

  readonly property bool opened: panelLoader.item ? panelLoader.item.opened === true : false

  function togglePanel() {
    if (panelLoader.item) panelLoader.item.toggle()
  }

  readonly property bool popoutSwitchClosing: panelLoader.item ? panelLoader.item.popoutSwitchClosing === true : false

  function closeForPopoutSwitch() {
    if (panelLoader.item) panelLoader.item.closeForPopoutSwitch()
  }

  visible: display.visible
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  onBarChanged: injectPanel()
  onSettingsChanged: injectPanel()

  Binding {
    when: !!root.svc
    target: root.svc
    property: "command"
    value: root.command
  }

  Loader {
    id: panelLoader
    active: true
    source: Qt.resolvedUrl("Panel.qml")
    visible: false
    onLoaded: {
      root.injectPanel()
      Qt.callLater(root.injectPanel)
    }
  }

  BarIconButton {
    id: button
    bar: root.bar
    text: root.display.glyph
    // Recording draws its own dot so only the dot pulses; the timer stays still.
    iconComponent: root.display.pulse ? recordingDot : null
    // The timer is bar text, so it takes the body size other bar labels use,
    // not the larger icon-font size.
    fontSize: Style.font.body
    labelText: vertical ? "" : (root.display.labelKey !== "" ? strings.t(root.display.labelKey) : root.display.timer)
    // BarIconButton keeps a one-icon slot; widen it to hold the label too, with the
    // same padding the icon gets, so the label never spills over a neighbour.
    slotSize: labelText === ""
      ? Style.bar.iconSlot
      : Math.ceil(Style.bar.iconSlot + labelMetrics.advanceWidth + Style.space(4))

    TextMetrics {
      id: labelMetrics
      font.family: button.fontFamily
      font.pixelSize: button.fontSize
      text: button.labelText
    }
    tooltipText: root.tooltipText
    active: root.display.urgent
    useActiveColor: root.display.urgent
    dimmed: root.display.dimmed

    onPressed: function(b) {
      if (b === Qt.LeftButton) root.togglePanel()
      else if (root.svc) root.svc.perform("toggle")
    }
  }

  Timer {
    id: hoverTooltipTimer
    interval: 250
    repeat: true
    running: button.tooltipHovered
    onTriggered: root.refreshHoverTooltip()
  }

  // Recording dot. The transparent box fixes the icon bounds at the canvas, so the
  // dot draws smaller than a full glyph and keeps its size while it fades. The
  // pulse is looping, so it is off when the user disables animations
  // (Style.duration returns 0) to avoid a zero-length infinite animation.
  Component {
    id: recordingDot
    Rectangle {
      width: button.opticalSize
      height: button.opticalSize
      color: "transparent"

      Rectangle {
        id: dot
        anchors.centerIn: parent
        width: Math.round(parent.width * 0.6)
        height: width
        radius: width / 2
        color: button.active && button.useActiveColor ? button.activeColor : button.foreground

        SequentialAnimation {
          running: Style.duration(700) > 0
          loops: Animation.Infinite
          onRunningChanged: if (!running) dot.opacity = 1
          NumberAnimation { target: dot; property: "opacity"; to: 0.3; duration: Style.duration(700); easing.type: Easing.InOutSine }
          NumberAnimation { target: dot; property: "opacity"; to: 1; duration: Style.duration(700); easing.type: Easing.InOutSine }
        }
      }
    }
  }

  // Finalizing spinner. The glyph turns; the label does not.
  NumberAnimation {
    id: spin
    target: button
    property: "textRotation"
    from: 0
    to: 360
    duration: Style.duration(1000)
    loops: Animation.Infinite
    running: root.display.spin && Style.duration(1000) > 0
    onStopped: button.textRotation = 0
  }
}
