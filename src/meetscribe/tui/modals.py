"""Small dialogs: start (title), mark (note), rename speaker (name + remember)."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Static


class TitleModal(ModalScreen[str | None]):
    """Returns the title ("" to skip it) or None when cancelled."""

    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Start recording", classes="dialog-title")
            yield Input(placeholder="Meeting title (optional)", id="field")
            yield Static("enter starts · esc cancels", classes="hint")

    @on(Input.Submitted)
    def _submit(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


class MarkModal(ModalScreen[str | None]):
    """Returns the optional note ("" for a bare mark) or None when cancelled."""

    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Mark this moment", classes="dialog-title")
            yield Input(placeholder="Note (optional)", id="field")
            yield Static("enter marks · esc cancels", classes="hint")

    @on(Input.Submitted)
    def _submit(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


class RenameModal(ModalScreen[tuple[str, bool] | None]):
    """Returns (name, remember) or None when cancelled.

    The "remember this voice" checkbox is only offered for the meeting being recorded:
    that is the only time the daemon has a fresh voice embedding to store.
    """

    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def __init__(self, current: str, allow_remember: bool) -> None:
        super().__init__()
        self._current = current
        self._allow_remember = allow_remember

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Rename speaker", classes="dialog-title")
            yield Input(value=self._current, id="field")
            if self._allow_remember:
                yield Checkbox("Remember this voice for future meetings", id="remember")
            with Horizontal(classes="buttons"):
                yield Button("Rename", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")
            yield Static("enter renames · esc cancels", classes="hint")

    @on(Input.Submitted)
    def _on_enter(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#ok")
    def _on_ok(self) -> None:
        self._submit()

    @on(Button.Pressed, "#cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def _submit(self) -> None:
        name = self.query_one("#field", Input).value.strip()
        if not name:
            self.query_one("#field", Input).focus()
            return
        remember = self._allow_remember and self.query_one("#remember", Checkbox).value
        self.dismiss((name, remember))

    def action_cancel(self) -> None:
        self.dismiss(None)
