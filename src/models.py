
from pydantic import BaseModel, ConfigDict
from typing import Any


class UserSettings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str
    conversation_manager: Any


class Annotation(BaseModel):
    anchor_id: str
    directive: str


class Meta(BaseModel):
    step: int
    block_id: str
    side: str


class Utterance(BaseModel):
    role: str
    text: str
    annotation: Annotation
    meta: Meta


class ContainerMeta(BaseModel):
    mode: str
    author: str


class ContainerData(BaseModel):
    id: str
    meta: ContainerMeta
    utterances: list[Utterance]
