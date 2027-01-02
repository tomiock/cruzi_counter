"""Every keyboard shortcut of the review UI, and the user's changes to them.

Widgets, tooltips, labels and the radial menu read keys from here. Each action
has a primary and an alternative key (Qt portable text, "" = none). The user's
choices are stored in ``QSettings``; the bindings are process-wide.
"""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Iterable, Mapping, Optional, Sequence

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QKeySequence

# The user can rebind these.
DEFAULTS: MappingProxyType[str, tuple[str, str]] = MappingProxyType(
    {
        # window
        "save": ("Ctrl+S", ""),
        "save_as": ("Ctrl+Shift+S", ""),
        "export": ("Ctrl+E", ""),
        "previous_photo": ("Left", ""),
        "next_photo": ("Right", ""),
        "mark_reviewed": ("Ctrl+Enter", "Ctrl+Return"),
        # review editor
        "fit": ("F", ""),
        "one_to_one": ("Shift+F", ""),
        "review": ("Shift+R", ""),
        "nuclei": ("N", ""),
        "recalculate": ("R", ""),
        "undo": ("Ctrl+Z", ""),
        "links": ("L", ""),
        "view_1": ("1", ""),
        "view_2": ("2", ""),
        "view_3": ("3", ""),
        # "add_target_<n>" is the n-th target class the profile declares.
        "add_target_1": ("A", ""),
        "add_target_2": ("T", ""),
        "assign": ("G", ""),
        "unassign": ("Shift+G", ""),
        "exclude": ("E", ""),
        "discard": ("D", ""),
        "lock": ("K", ""),
        "delete": ("Del", ""),
        "split_cluster": ("S", ""),
        "merge_clusters": ("Shift+S", ""),
        # canvas, only with the focus on the image
        "close_contour": ("Return", "Enter"),
        "pan": ("Space", ""),
        "marks": ("V", ""),
        "insert_vertex": ("C", ""),
        "remove_vertex": ("X", ""),
    }
)

# Not rebindable. The radial arrows only apply while the radial menu is open,
# so they share their keys with the photo navigation.
_FIXED = {
    "cancel": ("Esc", ""),
    "radial_previous": ("Left", ""),
    "radial_next": ("Right", ""),
}
_SETTINGS_KEY = "controls"

# Tool and radial command names that share another action's key.
_ALIASES = {"edit": "nuclei", "draw_nucleus": "nuclei"}

_bindings: dict[str, tuple[str, str]] = {}
_shown: dict[str, str] = {}
# Live view of the key to show for each action ("" when it has none).
KEYS: MappingProxyType[str, str] = MappingProxyType(_shown)


def bindings() -> dict[str, tuple[str, str]]:
    """The current keys of every rebindable action."""
    return {action: _bindings[action] for action in DEFAULTS}


def is_valid_key(text: str) -> bool:
    """Whether ``text`` is a single key combination, as Qt writes it."""
    sequence_ = QKeySequence(text)
    return (
        sequence_.count() == 1
        and sequence_[0].key() != Qt.Key_unknown
        and sequence_.toString() == text
    )


def set_bindings(overrides: Mapping[str, Sequence[str]]) -> None:
    """Apply the user's keys over the defaults; one key does one thing.

    Unknown actions and entries with an invalid key are ignored. A default
    that collides with a user's key is dropped.
    """
    taken = set(_FIXED["cancel"]) - {""}

    def claim(keys: Sequence[str]) -> tuple[str, str]:
        pair = []
        for key in keys:
            pair.append("" if key in taken else key)
            if key:
                taken.add(key)
        return pair[0], pair[1]

    chosen = {
        action: claim(keys)
        for action, keys in overrides.items()
        if action in DEFAULTS
        and isinstance(keys, (list, tuple))
        and len(keys) == 2
        and all(isinstance(k, str) and (not k or is_valid_key(k)) for k in keys)
    }
    for action, keys in DEFAULTS.items():
        _bindings[action] = chosen[action] if action in chosen else claim(keys)
    _bindings.update(_FIXED)
    _shown.update({a: first or second for a, (first, second) in _bindings.items()})


def load_bindings(settings: QSettings) -> None:
    try:
        stored = json.loads(str(settings.value(_SETTINGS_KEY, "{}")))
    except ValueError:
        stored = {}
    set_bindings(stored if isinstance(stored, dict) else {})


def save_bindings(settings: QSettings) -> None:
    """Store only what differs from the defaults, so new defaults still apply."""
    changed = {a: k for a, k in bindings().items() if k != DEFAULTS[a]}
    settings.setValue(_SETTINGS_KEY, json.dumps(changed))


def shortcut_for(name: str, class_ids: Iterable[str]) -> Optional[str]:
    """Key text of a tool, armed command or radial action name, if it has one."""
    verb, _, class_id = name.partition("_")
    if verb in ("add", "reclassify"):
        ids = list(class_ids)
        if class_id in ids:
            name = f"add_target_{ids.index(class_id) + 1}"
    return KEYS.get(_ALIASES.get(name, name)) or None


def with_key(label: str, action: str) -> str:
    key = KEYS[action]
    return f"{label} ({key})" if key else label


def mnemonic(label: str, action: str) -> str:
    """Underline the letter of ``label`` that triggers ``action``, if any."""
    key = KEYS[action]
    index = label.lower().find(key.lower()) if len(key) == 1 else -1
    if index < 0:
        return label
    return f"{label[: index + 1]}\u0332{label[index + 1 :]}"


def sequences(action: str) -> list[QKeySequence]:
    return [QKeySequence(key) for key in _bindings[action] if key]


def action_for(event, actions: Sequence[str]) -> Optional[str]:
    """Which of ``actions`` a key press triggers; Shift is ignored if unbound."""
    mods = event.modifiers() & ~Qt.KeypadModifier
    for wanted in (mods, mods & ~Qt.ShiftModifier):
        for action in actions:
            for sequence_ in sequences(action):
                combo = sequence_[0]
                if combo.key() == event.key() and combo.keyboardModifiers() == wanted:
                    return action
    return None


def is_key(action: str, key: int) -> bool:
    """Whether ``key`` is one of the action's keys, whatever the modifiers."""
    return any(s[0].key() == key for s in sequences(action))


set_bindings({})
