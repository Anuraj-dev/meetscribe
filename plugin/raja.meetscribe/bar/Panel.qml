pragma ComponentBehavior: Bound

import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

// Panel opened from the bar button. Shows status, levels, speakers, the last
// transcript lines and the TL;DR of the latest notes, with the meeting controls.
Panel {
  id: root
  moduleName: "raja.meetscribe"
  ipcTarget: "raja.meetscribe"

  property var anchorItem: null
  property var hostWidget: null

  readonly property var svc: bar && bar.shell ? bar.shell.serviceFor("raja.meetscribe") : null
  readonly property var view: svc ? svc.view : Model.offlineView()
  readonly property real nowS: svc ? svc.nowS : 0
  readonly property bool busy: svc ? svc.cliRunning : false
  readonly property bool recording: view.kind === "recording"
  readonly property string primary: Model.primaryAction(view)
  readonly property color contentForeground: bar ? bar.foreground : Commons.Color.foreground
  readonly property color urgent: bar ? bar.urgent : Commons.Color.urgent
  readonly property color dim: Qt.alpha(contentForeground, 0.6)
  readonly property string contentFontFamily: bar ? bar.fontFamily : Style.font.family

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("../i18n") }

  // Attached actions wait for the CLI slot. Launches do not, so they are always allowed.
  function can(action) {
    if (!svc) return false
    if (action === "openApp" || action === "openNotes") return Model.isEnabled(action, view)
    return !busy && Model.isEnabled(action, view)
  }

  function act(action) {
    if (svc && can(action)) svc.perform(action)
  }

  readonly property string heroTitle: view.meeting && view.meeting.title !== ""
    ? view.meeting.title
    : strings.t("status." + view.kind)

  readonly property string heroMeta: {
    var status = strings.t("status." + view.kind)
    var clock = recording ? Model.formatElapsed(Model.elapsedSeconds(view, nowS)) : ""
    return clock !== "" ? Model.fill(strings.t("tooltip.join"), [clock, status]) : status
  }

  readonly property string detailText: {
    if (view.kind === "offline") return strings.t("panel.offline")
    if (view.kind === "idle") return strings.t("panel.idle")
    if (view.busy !== "") return strings.t("busy." + view.busy)
    return ""
  }

  readonly property string statsText: {
    var m = view.meeting
    if (!m) return ""
    var marks = strings.tn("panel.marks", m.marks).arg(Commons.I18n.formatNumber(m.marks, 0))
    var segments = strings.tn("panel.segments", m.segments).arg(Commons.I18n.formatNumber(m.segments, 0))
    return Model.fill(strings.t("tooltip.join"), [marks, segments])
  }

  readonly property string errorText: {
    if (view.kind === "error") return view.error !== "" ? view.error : strings.t("status.error")
    return svc && svc.actionFailed ? strings.t("error.actionFailed") : ""
  }

  readonly property string ageText: {
    var age = Model.notesAge(view, nowS)
    if (!age) return ""
    if (age.key === "notes.updatedNow") return strings.t(age.key)
    return strings.tn(age.key, age.count).arg(Commons.I18n.formatNumber(age.count, 0))
  }

  KeyboardPanel {
    id: panel
    anchorItem: root.anchorItem
    owner: root.hostWidget || root
    bar: root.bar
    open: root.opened
    centerOnBar: false
    focusTarget: keyCatcher
    contentWidth: panel.fittedContentWidth(Style.space(340))
    contentHeight: panel.fittedContentHeight(column.implicitHeight)

    PanelKeyCatcher {
      id: keyCatcher
      anchors.fill: parent
      onCloseRequested: root.close()
      onTabRequested: function(direction) { root.switchPanel(direction) }
      onActivateRequested: root.act(root.primary)
      onTextKey: function(t) { root.act(Model.keyAction(t)) }

      Column {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        spacing: Style.space(10)

        PanelHero {
          width: parent.width
          title: root.heroTitle
          meta: root.heroMeta
          detail: root.detailText
          foreground: root.contentForeground
          fontFamily: root.contentFontFamily
          iconComponent: Component {
            Text {
              text: Model.GLYPHS[root.view.kind]
              textFormat: Text.PlainText
              color: root.recording || root.view.kind === "error" ? root.urgent : root.contentForeground
              font.family: root.contentFontFamily
              font.pixelSize: Style.font.display
            }
          }
        }

        Text {
          width: parent.width
          visible: root.errorText !== ""
          text: root.errorText
          textFormat: Text.PlainText
          wrapMode: Text.WordWrap
          color: root.urgent
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.body
        }

        Repeater {
          model: ["me", "others"]

          Row {
            id: meter
            required property string modelData
            width: column.width
            spacing: Style.space(8)

            Text {
              id: meterLabel
              width: Style.space(56)
              text: meter.modelData === "me" ? strings.t("panel.me") : strings.t("panel.others")
              textFormat: Text.PlainText
              color: root.dim
              font.family: root.contentFontFamily
              font.pixelSize: Style.font.caption
              anchors.verticalCenter: parent.verticalCenter
            }

            Rectangle {
              width: meter.width - meterLabel.width - meter.spacing
              height: Style.space(6)
              anchors.verticalCenter: parent.verticalCenter
              radius: height / 2
              color: Qt.alpha(root.contentForeground, 0.15)

              Rectangle {
                width: parent.width * (root.view.levels[meter.modelData] || 0)
                height: parent.height
                radius: parent.radius
                color: root.recording ? Commons.Color.accent : root.dim

                Behavior on width {
                  NumberAnimation { duration: Style.duration(120); easing.type: Easing.OutCubic }
                }
              }
            }
          }
        }

        Text {
          width: parent.width
          visible: root.view.meeting !== null
          text: root.statsText
          textFormat: Text.PlainText
          wrapMode: Text.WordWrap
          color: root.dim
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.caption
        }

        PanelSectionHeader {
          visible: root.view.meeting !== null && root.view.meeting.speakers.length > 0
          text: strings.t("panel.speakers")
          foreground: root.contentForeground
          fontFamily: root.contentFontFamily
        }

        Text {
          width: parent.width
          visible: root.view.meeting !== null && root.view.meeting.speakers.length > 0
          text: root.view.meeting ? root.view.meeting.speakers.join("  ·  ") : ""
          textFormat: Text.PlainText
          wrapMode: Text.WordWrap
          color: root.contentForeground
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.caption
        }

        PanelSectionHeader {
          visible: root.recording
          text: strings.t("panel.transcript")
          foreground: root.contentForeground
          fontFamily: root.contentFontFamily
        }

        Repeater {
          model: root.recording ? Model.transcriptRows(root.view) : []

          Text {
            id: transcriptRow
            required property var modelData
            width: column.width
            text: transcriptRow.modelData.speaker !== ""
              ? transcriptRow.modelData.speaker + ": " + transcriptRow.modelData.text
              : transcriptRow.modelData.text
            textFormat: Text.PlainText
            wrapMode: Text.WordWrap
            color: root.contentForeground
            font.family: root.contentFontFamily
            font.pixelSize: Style.font.caption
          }
        }

        Text {
          width: parent.width
          visible: root.recording && root.view.lines.length === 0
          text: strings.t("panel.noTranscript")
          textFormat: Text.PlainText
          color: root.dim
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.caption
        }

        PanelSectionHeader {
          text: strings.t("panel.notes")
          foreground: root.contentForeground
          fontFamily: root.contentFontFamily
        }

        Text {
          width: parent.width
          text: root.view.notes && root.view.notes.tldr !== "" ? root.view.notes.tldr : strings.t("panel.noNotes")
          textFormat: Text.PlainText
          wrapMode: Text.WordWrap
          color: root.view.notes && root.view.notes.tldr !== "" ? root.contentForeground : root.dim
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.body
        }

        Text {
          width: parent.width
          visible: root.ageText !== ""
          text: root.ageText
          textFormat: Text.PlainText
          color: root.dim
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.caption
        }

        PanelSeparator {
          width: parent.width
          foreground: root.contentForeground
        }

        Row {
          width: parent.width
          spacing: Style.space(6)

          Button {
            width: (parent.width - parent.spacing * 2) / 3
            text: strings.t(Model.labelKey(root.primary))
            active: root.recording
            foreground: root.contentForeground
            fontFamily: root.contentFontFamily
            bordered: true
            enabled: root.can(root.primary)
            opacity: enabled ? 1 : 0.4
            onClicked: root.act(root.primary)
          }

          Button {
            width: (parent.width - parent.spacing * 2) / 3
            text: strings.t("button.mark")
            foreground: root.contentForeground
            fontFamily: root.contentFontFamily
            bordered: true
            enabled: root.can("mark")
            opacity: enabled ? 1 : 0.4
            onClicked: root.act("mark")
          }

          Button {
            width: (parent.width - parent.spacing * 2) / 3
            text: strings.t("button.summarize")
            foreground: root.contentForeground
            fontFamily: root.contentFontFamily
            bordered: true
            enabled: root.can("summarize")
            opacity: enabled ? 1 : 0.4
            onClicked: root.act("summarize")
          }
        }

        Row {
          width: parent.width
          spacing: Style.space(6)

          Button {
            width: (parent.width - parent.spacing) / 2
            text: strings.t("button.openApp")
            foreground: root.contentForeground
            fontFamily: root.contentFontFamily
            bordered: true
            enabled: root.can("openApp")
            opacity: enabled ? 1 : 0.4
            onClicked: root.act("openApp")
          }

          Button {
            width: (parent.width - parent.spacing) / 2
            text: strings.t("button.openNotes")
            foreground: root.contentForeground
            fontFamily: root.contentFontFamily
            bordered: true
            enabled: root.can("openNotes")
            opacity: enabled ? 1 : 0.4
            onClicked: root.act("openNotes")
          }
        }

        Text {
          width: parent.width
          text: strings.t("panel.hint")
          textFormat: Text.PlainText
          wrapMode: Text.WordWrap
          color: root.dim
          font.family: root.contentFontFamily
          font.pixelSize: Style.font.caption
        }
      }
    }
  }
}
