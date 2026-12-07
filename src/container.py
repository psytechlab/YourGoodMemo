
from src.models import (
    Annotation,
    Meta,
    Utterance,
    ContainerMeta,
    ContainerData,
)


class Container:
    def __init__(self, dialogue_id, mode, author):
        self._data = ContainerData(
            id=dialogue_id,
            meta=ContainerMeta(
                mode=mode,
                author=author,
            ),
            utterances=[],
        )

    def add_utterance(
        self,
        role,
        text,
        anchor_id,
        directive,
        step,
        block_id,
        side,
    ):
        utterance = Utterance(
            role=role,
            text=text,
            annotation=Annotation(
                anchor_id=anchor_id,
                directive=directive,
            ),
            meta=Meta(
                step=step,
                block_id=block_id,
                side=side,
            ),
        )

        self._data.utterances.append(utterance)

    def to_dict(self):
        return self._data.model_dump()
