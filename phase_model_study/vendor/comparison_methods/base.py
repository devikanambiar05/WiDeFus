"""
Copied from Devika's comparison/methods/base.py (commit e739b90, 18 Dec 2026). Do not edit here:
when her file changes, copy it again. Only change: the import of base.py is relative, so the
copy works inside phase_model_study/.
"""
from abc import ABC, abstractmethod


class Method(ABC):
    """Common interface for CSI human-component extraction methods."""

    name: str

    def __init__(self, **params):
        self.params = params

    def fit(self, thetas, fs):
        """Optional training step for methods that learn from data."""
        return self

    @abstractmethod
    def extract_human(self, theta, fs, aux=None):
        """Extract the human component from theta, preserving its shape.

        aux: Optional additional information required by a method.
        """
        raise NotImplementedError


class IdentityMethod(Method):
    """Baseline method that returns the input signal unchanged."""

    name = "identity"

    def extract_human(self, theta, fs, aux=None):
        return theta


_METHODS = {}


def register_method(method_class):
    """Register a Method subclass using its name."""
    if not issubclass(method_class, Method):
        raise TypeError("Registered methods must inherit from Method.")

    if not method_class.name:
        raise ValueError("A registered method must have a non-empty name.")

    if method_class.name in _METHODS:
        raise ValueError(f"Method already registered: {method_class.name}")

    _METHODS[method_class.name] = method_class


def create_method(name, **params):
    """Create an instance of a registered method."""
    if name not in _METHODS:
        raise KeyError(f"Unknown method: {name}")

    return _METHODS[name](**params)


register_method(IdentityMethod)
