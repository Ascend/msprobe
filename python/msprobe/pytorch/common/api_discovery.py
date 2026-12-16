# -------------------------------------------------------------------------
#  This file is a part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Locate Python custom APIs for the PyTorch dumpers."""

import importlib
import inspect
import pkgutil
import sys
from collections import deque
from itertools import chain
from types import FunctionType, ModuleType
from typing import NamedTuple, Optional

from msprobe.pytorch.common.log import logger


class ApiBinding(NamedTuple):
    owner: object
    name: str
    qualified_name: str
    descriptor: object
    package: Optional[str]


def discover_custom_apis(targets, *, original_attr=None):
    """Return unique (owner, attribute name, qualified name) bindings for custom_api entries.

    Explicit functions also discover their aliases in loaded modules. Callers can
    supply the attribute used by their wrappers to identify the original function.
    """
    explicit_targets = []
    package_targets = []
    seen_class_ids = set()
    for target in dict.fromkeys(targets):
        bare_name = target.isidentifier()
        binding = None
        path_error = None
        if not bare_name:
            # Prefer an exported callable before an import can replace it with a same-named submodule.
            try:
                binding = _resolve_api_path(target)
            except Exception as error:
                path_error = error
        if binding is not None and callable(binding[2]):
            owner, name, function = binding
            if inspect.isclass(function):
                explicit_targets.extend(_iter_public_methods(function, target))
            else:
                explicit_targets.append((owner, name, target))
            continue

        try:
            module = importlib.import_module(target)
        except ModuleNotFoundError as error:
            if not error.name or not (target == error.name or target.startswith(f"{error.name}.")):
                raise
            if bare_name:
                explicit_targets.extend(_resolve_bare_api(target, original_attr))
                continue
            if path_error is not None:
                raise path_error from None
            raise ValueError(f"custom_api target must be callable: {target}") from None
        else:
            package_targets.extend(_iter_package_apis(module, seen_class_ids))

    bindings = {}
    for owner, name, api_name in chain(_iter_explicit_aliases(explicit_targets, original_attr), package_targets):
        bindings.setdefault((id(owner), name), (owner, name, api_name))
    return list(bindings.values())


def discover_loaded_custom_apis(targets, *, original_attr=None):
    """Find existing bindings without importing modules or resolving lazy exports."""
    explicit = []
    bindings = []
    packages = []
    for target in dict.fromkeys(targets):
        binding = _resolve_api_path(target, loaded_only=True)
        value = binding[2] if binding else sys.modules.get(target)
        if isinstance(value, ModuleType):
            packages.append(value)
        elif inspect.isclass(value):
            explicit.extend(_iter_public_methods(value, target))
        elif binding and (callable(value) or isinstance(value, (staticmethod, classmethod))):
            owner, name, descriptor = binding
            if inspect.isclass(owner):
                # Keep the requested class even when the descriptor is inherited.
                bindings.append(ApiBinding(owner, name, target, descriptor, None))
            else:
                explicit.append((owner, name, target))
        elif target.isidentifier():
            explicit.extend(_resolve_bare_api(target, original_attr))
        else:
            raise ValueError(f"custom_api target cannot be resolved in loaded modules: {target}")

    # Keep explicit names ahead of automatically discovered names for the same binding.
    bindings.extend(_loaded_binding(*entry) for entry in _iter_explicit_aliases(explicit, original_attr))
    for module in packages:
        for entry in _iter_package_apis(module, set(), loaded_only=True):
            bindings.append(_loaded_binding(*entry, package=module.__name__))
    return bindings


def _loaded_binding(owner, name, api_name, package=None):
    if isinstance(owner, type):
        package = package or (owner.__module__ or "").partition(".")[0]
        if name not in vars(owner):
            owner = next((base for base in owner.__mro__ if name in vars(base)), None)
            if owner is None:
                raise ValueError(f"custom_api target has no class binding: {api_name}")
            api_name = f"{owner.__module__}.{owner.__qualname__}.{name}"
    return ApiBinding(owner, name, api_name, vars(owner)[name], package)


def _original_function(function, original_attr):
    return getattr(function, original_attr, function) if original_attr is not None else function


def _resolve_bare_api(name, original_attr):
    bindings = {}
    for module in sys.modules.copy().values():
        if not isinstance(module, ModuleType):
            continue
        function = vars(module).get(name)
        if callable(function) and not inspect.isclass(function):
            bindings[module.__name__] = (module, _original_function(function, original_attr))

    if not bindings:
        raise ValueError(f"custom_api function {name!r} not found in loaded modules")
    origin = next(iter(bindings.values()))[1]
    if any(candidate is not origin for _, candidate in bindings.values()):
        candidates = ", ".join(f"{module_name}.{name}" for module_name in sorted(bindings))
        raise ValueError(f"ambiguous custom_api function {name!r}; use a full path: {candidates}")

    source = getattr(origin, "__module__", None)
    source_module = sys.modules.get(source)
    source_name = getattr(origin, "__name__", name)
    exported = vars(source_module).get(source_name) if isinstance(source_module, ModuleType) else None
    if _original_function(exported, original_attr) is origin:
        api_name = f"{source}.{source_name}"
    else:
        api_name = f"{min(bindings)}.{name}"
    return [(module, name, api_name) for module, _ in bindings.values()]


def _iter_explicit_aliases(targets, original_attr):
    selected = {}
    for owner, name, api_name in targets:
        function = getattr(owner, name) if isinstance(owner, ModuleType) else None
        if callable(function):
            origin = _original_function(function, original_attr)
            _, api_name = selected.setdefault(id(origin), (origin, api_name))
        yield owner, name, api_name
    if not selected:
        return

    for module in sys.modules.copy().values():
        if not isinstance(module, ModuleType):
            continue
        for name, function in vars(module).copy().items():
            # Only inspect wrapper markers on Python functions, which the dumpers install.
            if original_attr is not None and issubclass(type(function), FunctionType):
                function = getattr(function, original_attr, function)
            match = selected.get(id(function))
            if match is not None:
                yield module, name, match[1]


def _resolve_api_path(target, *, loaded_only=False):
    """Resolve a dotted API to its owner, attribute name, and value."""
    parts = target.split(".")
    name = parts.pop()
    lookup = inspect.getattr_static if loaded_only else getattr
    for module_end in range(len(parts), 0, -1):
        module_name = ".".join(parts[:module_end])
        try:
            owner = sys.modules.get(module_name) if loaded_only else importlib.import_module(module_name)
            if owner is None:
                continue
            for attr in parts[module_end:]:
                owner = lookup(owner, attr)
            if loaded_only and not isinstance(owner, (ModuleType, type)):
                continue
            return owner, name, lookup(owner, name)
        except (ImportError, AttributeError):
            continue
    if not loaded_only:
        raise ValueError(f"custom_api target cannot be resolved: {target}")
    return None


def _iter_public_methods(cls, api_name):
    names = dict.fromkeys(name for base in cls.__mro__ for name in vars(base) if not name.startswith("_"))
    for name in names:
        descriptor = inspect.getattr_static(cls, name)
        function = descriptor.__func__ if isinstance(descriptor, (staticmethod, classmethod)) else descriptor
        if inspect.isroutine(function):
            yield cls, name, f"{api_name}.{name}"


def _iter_package_modules(root, *, loaded_only=False):
    prefix = f"{root.__name__}."
    pending = deque([root])
    pending.extend(
        module
        for name, module in sys.modules.copy().items()
        if name.startswith(prefix) and isinstance(module, ModuleType)
    )
    seen = set()
    while pending:
        module = pending.popleft()
        if id(module) in seen:
            continue
        seen.add(id(module))
        yield module

        # Extension submodules can be attached as attributes without a package path.
        pending.extend(
            child
            for child in vars(module).values()
            if isinstance(child, ModuleType) and child.__name__.startswith(prefix)
        )
        if loaded_only:
            continue
        for child in pkgutil.iter_modules(getattr(module, "__path__", ()), f"{module.__name__}."):
            try:
                child_module = importlib.import_module(child.name)
            except Exception as error:
                logger.warning(f"custom_api could not import {child.name}: {error}")
            else:
                pending.append(child_module)


def _iter_package_apis(root, seen_class_ids, *, loaded_only=False):
    """Yield owner, attribute name, and capture name for public package APIs."""
    package = root.__name__.partition(".")[0]
    prefix = f"{root.__name__}."
    for module in _iter_package_modules(root, loaded_only=loaded_only):
        exports = vars(module).get("__all__") if loaded_only else getattr(module, "__all__", None)
        if loaded_only and type(exports) not in (list, tuple):
            exports = None
        names = exports if module is root and exports is not None else dict.fromkeys([*vars(module), *(exports or ())])
        for name in names:
            if not isinstance(name, str) or name.startswith("__") or (module is root and name.startswith("_")):
                continue
            origin = vars(module).get(name) if loaded_only else getattr(module, name, None)
            is_class = inspect.isclass(origin)
            if not is_class and not inspect.isroutine(origin):
                continue
            origin_module = getattr(origin, "__module__", None) or ""
            api_name = f"{module.__name__}.{name}"
            if is_class:
                if name.startswith("_") or id(origin) in seen_class_ids:
                    continue
                if origin_module == root.__name__ or origin_module.startswith(prefix):
                    seen_class_ids.add(id(origin))
                    yield from _iter_public_methods(origin, api_name)
            elif name in (exports or ()) or origin_module.partition(".")[0] == package:
                yield module, name, api_name
