import sympy as sp
from pydantic import BaseModel


def get_pydantic_field_names(model_cls: type[BaseModel]) -> tuple[str, ...]:
    """Get the field names from a Pydantic model class."""

    fields = getattr(model_cls, "__pydantic_fields__", None)

    if fields is None:
        fields = model_cls.model_fields

    return tuple(fields.keys())


class ParameterSymbols:
    """Create SymPy symbols from a Pydantic parameter class."""

    def __init__(self, model_cls: type[BaseModel]) -> None:
        """Build symbolic parameters from a Pydantic model class."""

        # The user must pass Params, not Params().
        if not isinstance(model_cls, type):
            raise TypeError("Pass the model class, e.g. ParameterSymbols(Params), not Params().")

        # The class must inherit from Pydantic BaseModel.
        if not issubclass(model_cls, BaseModel):
            raise TypeError("model_cls must inherit from BaseModel.")

        # Internal dictionary: {"C0": Symbol("C0"), "Fr": Symbol("Fr"), ...}
        self._symbols: dict[str, sp.Symbol] = {}

        # Create one SymPy symbol for each Pydantic field.
        for name in get_pydantic_field_names(model_cls):
            symbol = sp.Symbol(name)

            # Store symbol in dictionary.
            self._symbols[name] = symbol

            # Also create direct access, e.g. self.C0, self.Fr.
            setattr(self, name, symbol)

    def as_dict(self) -> dict[str, sp.Symbol]:
        """Return all symbols as a dictionary."""

        return dict(self._symbols)
