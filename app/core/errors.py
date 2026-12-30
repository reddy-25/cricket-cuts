class CricketCutsError(Exception):
    """Base for all domain errors."""


class NotFoundError(CricketCutsError):
    pass


class InvalidTransitionError(CricketCutsError):
    pass


class MediaError(CricketCutsError):
    """ffmpeg/ffprobe failed or the input is not a usable video."""


class ScoreboardNotFoundError(CricketCutsError):
    pass


class UploadTooLargeError(CricketCutsError):
    pass
