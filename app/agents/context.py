from dataclasses import dataclass


@dataclass
class CareerContext:
    """Per-request facts the tools can read but Claude can't change.

    Passed as `context=` when the agent runs; tools receive it through
    `runtime: ToolRuntime[CareerContext]`. Claude never sees or sets these, so
    it can't read another user's data by inventing an ID.
    """

    user_id: int
    resume_id: int | None = None
