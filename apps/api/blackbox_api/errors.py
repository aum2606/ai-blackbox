"""The API's own error type; handlers in ``app`` turn it into the structured error body."""


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code
