"""Configuration shared by the API and command line."""

from dataclasses import dataclass

from .validation import FREQUENCIES, _date


@dataclass(frozen=True)
class RunConfig:
    """Describe the calendar, input mapping and evaluation windows."""

    frequency: str = "MS"
    horizon: int = 3
    seasonal_period: int | None = None
    min_train: int = 12
    step: int | None = None
    min_folds: int = 3
    max_folds: int | None = None
    trailing_window: int = 3
    cutoff: str | None = None
    gap_policy: str = "strict"
    series_column: str = "series_id"
    period_column: str = "period"
    actual_column: str = "actual"

    def __post_init__(self) -> None:
        if self.frequency not in FREQUENCIES:
            raise ValueError("frequency must be D, W-MON or MS")
        if self.gap_policy not in ("strict", "fill_zero"):
            raise ValueError("gap_policy must be strict or fill_zero")
        if self.cutoff is not None:
            _date(self.cutoff)
        if self.step is None:
            object.__setattr__(self, "step", self.horizon)
        if self.seasonal_period is None:
            periods = {"D": 7, "W-MON": 52, "MS": 12}
            object.__setattr__(self, "seasonal_period", periods[self.frequency])
        names: tuple[str, ...] = (
            "horizon",
            "seasonal_period",
            "min_train",
            "step",
            "min_folds",
            "trailing_window",
        )
        if self.max_folds is not None:
            names += ("max_folds",)
        for name in names:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        fields = (self.series_column, self.period_column, self.actual_column)
        if (
            any(not isinstance(field, str) or not field for field in fields)
            or len(set(fields)) != 3
        ):
            raise ValueError("input columns must be distinct nonempty strings")

    @property
    def season(self) -> int:
        """Return the resolved season length."""
        assert self.seasonal_period is not None
        return self.seasonal_period

    def origins(self, length: int) -> list[int]:
        """Return complete fold boundaries as exclusive training ends."""
        assert self.step is not None
        ends = list(range(self.min_train, length - self.horizon + 1, self.step))
        return ends if self.max_folds is None else ends[-self.max_folds :]
