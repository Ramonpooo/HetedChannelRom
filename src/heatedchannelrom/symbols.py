import sympy as sp
from pydantic import BaseModel


def get_parameter_field_names(
    model_cls: type[BaseModel],
) -> tuple[str, ...]:
    """
    Return the symbolic parameter names exposed by a Pydantic model.

    Computed fields are included because Params exposes nondimensional
    ROM parameters as computed fields.

    Fields that contain nested Pydantic models, such as
    Params.dimensional, are excluded because they are containers rather
    than scalar ROM parameters.
    """

    parameter_names: list[str] = []

    for name, field_info in model_cls.model_fields.items():
        annotation = field_info.annotation

        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            continue

        parameter_names.append(name)

    parameter_names.extend(model_cls.model_computed_fields.keys())

    return tuple(dict.fromkeys(parameter_names))


class ParameterSymbols:
    """Create SymPy symbols from a Pydantic parameter class."""

    def __init__(self, model_cls: type[BaseModel]) -> None:
        """Build symbolic parameters from a Pydantic model class."""

        if not isinstance(model_cls, type):
            raise TypeError("Pass the model class, for example ParameterSymbols(Params), not Params().")

        if not issubclass(model_cls, BaseModel):
            raise TypeError("model_cls must inherit from BaseModel.")

        self._symbols: dict[str, sp.Symbol] = {}

        for name in get_parameter_field_names(model_cls):
            symbol = sp.Symbol(name)

            self._symbols[name] = symbol
            setattr(self, name, symbol)

    def as_dict(self) -> dict[str, sp.Symbol]:
        """Return all symbols as a dictionary."""
        return dict(self._symbols)
