from importlib import import_module
from typing import Any

__all__ = ['ConsultationService']


def __getattr__(name: str) -> Any:
    if name == 'ConsultationService':
        return import_module('.consultation_service', __name__).ConsultationService
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
