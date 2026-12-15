from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated


class StrictModel(BaseModel):
    '''
    Strict, immutable pydantic model.
    Forbids adding new fields and strips the strings.
    '''

    model_config = ConfigDict(
        extra='forbid',
        frozen=True,
        str_strip_whitespace=True
    )


PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonEmptyStr = Annotated[
    str,
    StringConstraints(min_length=1, strip_whitespace=True)
]
