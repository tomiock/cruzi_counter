"""Generic channel-scope helpers derived from profile UiMetadata (no Qt)."""

from __future__ import annotations

from ..review.api import UiMetadata

_HOST_ACTIONS = frozenset(
    {"edit", "draw_nucleus", "draw_territory", "exclude", "lock_geometry"}
)


def channel_scopes(ui: UiMetadata) -> tuple[str, ...]:
    """Ordered visual channel scopes from channel_keys or channel_roles."""
    seen: list[str] = []
    for _, scope in ui.channel_keys:
        if scope and scope not in seen:
            seen.append(scope)
    if not seen:
        for scope in ui.channel_roles:
            if scope and scope not in seen:
                seen.append(scope)
    return tuple(seen)


def scope_role(scope: str, ui: UiMetadata) -> str:
    """Return 'host', 'target', or 'combined' for a visual channel scope."""
    role = ui.channel_roles.get(scope)
    if role:
        return role
    scopes = channel_scopes(ui)
    if scope in scopes:
        if scope == scopes[-1]:
            return "combined"
        if scope == scopes[0]:
            return "host"
        return "target"
    return "target"


def scope_is_combined(scope: str, ui: UiMetadata) -> bool:
    """Return True when the scope represents the combined overlay view."""
    return scope_role(scope, ui) == "combined"


def scope_is_host(scope: str, ui: UiMetadata) -> bool:
    """Return True when the scope represents the host (nucleus) channel."""
    return scope_role(scope, ui) == "host"


def scope_with_role(role: str, ui: UiMetadata) -> str:
    """Return the first scope with the given role, or empty string if absent."""
    for scope in channel_scopes(ui):
        if scope_role(scope, ui) == role:
            return scope
    return ""


def default_channel_scope(ui: UiMetadata) -> str:
    """Return the first combined scope, else the last declared scope."""
    combined = scope_with_role("combined", ui)
    if combined:
        return combined
    scopes = channel_scopes(ui)
    return scopes[-1] if scopes else ""


def display_channel_scopes(ui: UiMetadata) -> tuple[str, ...]:
    """Order scopes for UI display: combined first, then host, target, rest."""
    order = {"combined": 0, "host": 1, "target": 2}
    scopes = channel_scopes(ui)
    return tuple(sorted(scopes, key=lambda s: order.get(scope_role(s, ui), 3)))


def scope_allows_kind(scope: str, kind: str, ui: UiMetadata) -> bool:
    """Return True if an object kind ('nucleus'/'parasite'/other) is visible/editable."""
    role = scope_role(scope, ui)
    if kind == "nucleus":
        return role in ("host", "combined")
    if kind == "parasite":
        return role in ("target", "combined")
    return True


def scope_allows_action(scope: str, action: str, ui: UiMetadata) -> bool:
    """Return True if a review action/tool is permitted in the given scope."""
    role = scope_role(scope, ui)
    if action == "delete_territory":
        return role in ("host", "combined")
    if role == "combined":
        return True
    if action in ("assign", "unassign"):
        return False
    if action in ("split_cluster", "merge_clusters"):
        return role == "target"
    if action in _HOST_ACTIONS:
        return role == "host"
    if action.startswith(("add_", "reclassify_")) or action == "move_target":
        return role == "target"
    return True
