"""Composed desktop controllers collapsing the 12 legacy window mixins into 5 domain owners.

``AtomicStudioQtWindow`` inherits strictly from ``QMainWindow`` and composes five
domain controllers:

1. ``inspector_ctrl`` (:class:`InspectorController`): UI builders, layout & Data Drawer.
2. ``viewport_ctrl`` (:class:`ViewportController`): 3D scene, camera, picking, Spatial UX & Split Compare.
3. ``render_ctrl`` (:class:`RenderController`): Cycles warm preview, export, Top+Side & animation.
4. ``document_ctrl`` (:class:`DocumentController`): Undo/redo state history, `.atmos.json` project,
   multi-document tabs, and L1 direct structure editing.
5. ``bridge_ctrl`` (:class:`BridgeController`): MCP Live sync/control bar and Split Compare approval gate.

Every controller holds ``self.win`` (the ``QMainWindow``) and binds its owned domain methods so
callers can invoke either ``win.<ctrl>.<method>(...)`` or the backward-compatible
``win.<method>(...)`` entrypoints while keeping PySide6 widget parenting and ``mock.patch``
compatibility intact.
"""

from __future__ import annotations

from typing import Any

from atmos_studio.qt_gui.agent_edit_gate import AgentEditGateMixin
from atmos_studio.qt_gui.compare_controller import CompareControllerMixin
from atmos_studio.qt_gui.document_tabs import DocumentTabsMixin
from atmos_studio.qt_gui.drawer_controller import DataDrawerControllerMixin
from atmos_studio.qt_gui.edit_controller import EditingControllerMixin
from atmos_studio.qt_gui.mcp_live import McpLiveControllerMixin
from atmos_studio.qt_gui.project_controller import ProjectControllerMixin
from atmos_studio.qt_gui.render_controller import RenderControllerMixin
from atmos_studio.qt_gui.scene_controller import SceneControllerMixin
from atmos_studio.qt_gui.spatial_ux import SpatialUxMixin
from atmos_studio.qt_gui.state_history import StateHistoryMixin
from atmos_studio.qt_gui.ui_builders import UiBuildersMixin


class _WindowBoundMethod:
    """Descriptor on a composed controller forwarding calls through ``controller.win``."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        if obj is None:
            return self
        return getattr(obj.win, self._name)


class _WindowBoundProperty:
    """Descriptor on a composed controller forwarding property reads/writes to ``controller.win``."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        if obj is None:
            return self
        return getattr(obj.win, self._name)

    def __set__(self, obj: Any, value: Any) -> None:
        setattr(obj.win, self._name, value)


class WindowController:
    """Base class for the 5 composed ``AtomicStudioQtWindow`` domain controllers."""

    NAME: str = "controller"
    ATTR_NAME: str = "controller"
    OWNED_SOURCES: tuple[type, ...] = ()
    OWNED_MEMBERS: tuple[str, ...] = ()

    def __init__(self, win: Any) -> None:
        self.win = win

    def __repr__(self) -> str:
        return f"<{type(self).__name__} members={len(self.OWNED_MEMBERS)}>"


class InspectorController(WindowController):
    """Owns desktop UI construction, inspector layout, and the bottom Data Drawer."""

    NAME = "inspector"
    ATTR_NAME = "inspector_ctrl"
    OWNED_SOURCES = (UiBuildersMixin, DataDrawerControllerMixin)


class ViewportController(WindowController):
    """Owns 3D viewport scene building, camera, picking, Spatial UX, and Split Compare."""

    NAME = "viewport"
    ATTR_NAME = "viewport_ctrl"
    OWNED_SOURCES = (SceneControllerMixin, SpatialUxMixin, CompareControllerMixin)


class RenderController(WindowController):
    """Owns Blender Cycles warm preview, high-res export, Top+Side, and animation export."""

    NAME = "render"
    ATTR_NAME = "render_ctrl"
    OWNED_SOURCES = (RenderControllerMixin,)


class DocumentController(WindowController):
    """Owns undo/redo history, `.atmos.json` project I/O, document tabs, and L1 editing."""

    NAME = "document"
    ATTR_NAME = "document_ctrl"
    OWNED_SOURCES = (
        StateHistoryMixin,
        ProjectControllerMixin,
        EditingControllerMixin,
        DocumentTabsMixin,
    )


class BridgeController(WindowController):
    """Owns MCP Live real-time sync/control bar and Split Compare approval gate."""

    NAME = "bridge"
    ATTR_NAME = "bridge_ctrl"
    OWNED_SOURCES = (McpLiveControllerMixin, AgentEditGateMixin)


CONTROLLER_CLASSES: tuple[type[WindowController], ...] = (
    InspectorController,
    ViewportController,
    RenderController,
    DocumentController,
    BridgeController,
)


def bind_composed_controllers(
    win_cls: type,
    controller_classes: tuple[type[WindowController], ...] = CONTROLLER_CLASSES,
) -> dict[str, tuple[str, ...]]:
    """Attach owned domain members onto *win_cls* and each composed controller class.

    Preserves exact member descriptors (methods, properties, staticmethods, class defaults)
    on *win_cls* without multiple-inheritance MRO bloat, and wires each controller class to
    dispatch through ``self.win`` so ``mock.patch.object(win, ...)`` intercepts calls from
    both ``win.<method>()`` and ``win.<ctrl>.<method>()``.
    """
    ownership: dict[str, tuple[str, ...]] = {}
    seen: dict[str, str] = {}
    for ctrl_cls in controller_classes:
        members: list[str] = []
        for src in ctrl_cls.OWNED_SOURCES:
            for name, raw in src.__dict__.items():
                if name.startswith("__"):
                    continue
                if name in seen:
                    raise RuntimeError(
                        f"Duplicate controller member {name!r} in {src.__name__} (already owned by {seen[name]})"
                    )
                seen[name] = ctrl_cls.__name__
                if name not in win_cls.__dict__:
                    setattr(win_cls, name, raw)
                if isinstance(raw, property):
                    setattr(ctrl_cls, name, _WindowBoundProperty(name))
                elif isinstance(raw, (staticmethod, classmethod)):
                    setattr(ctrl_cls, name, raw)
                elif callable(raw):
                    setattr(ctrl_cls, name, _WindowBoundMethod(name))
                else:
                    setattr(ctrl_cls, name, _WindowBoundProperty(name))
                members.append(name)
        ctrl_cls.OWNED_MEMBERS = tuple(members)
        ownership[ctrl_cls.ATTR_NAME] = ctrl_cls.OWNED_MEMBERS
    return ownership


__all__ = [
    "BridgeController",
    "CONTROLLER_CLASSES",
    "DocumentController",
    "InspectorController",
    "RenderController",
    "ViewportController",
    "WindowController",
    "bind_composed_controllers",
]
