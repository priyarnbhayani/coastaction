"""Validated mission settings shared by the interface, CLI and exports."""
from datetime import datetime, timedelta
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator
import re

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=True)

class Region(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    west: FiniteFloat = Field(ge=-180, le=180)
    east: FiniteFloat = Field(ge=-180, le=180)
    south: FiniteFloat = Field(ge=-90, le=90)
    north: FiniteFloat = Field(ge=-90, le=90)
    crs: Literal["EPSG:4326"] = "EPSG:4326"

    @model_validator(mode="after")
    def bounds_order(self):
        if self.west >= self.east or self.south >= self.north:
            raise ValueError("West must be below east and south below north.")
        return self

class Window(StrictModel):
    start: datetime
    end_exclusive: datetime
    mode: Literal["retrospective_scenario", "forecast_snapshot"] = "retrospective_scenario"
    model_support: Literal["daily_mean"] = "daily_mean"

    @field_validator("start", "end_exclusive")
    @classmethod
    def utc_only(cls, value):
        if value.utcoffset() != timedelta(0):
            raise ValueError("Use an explicit UTC timestamp ending in Z or +00:00.")
        if any((value.hour, value.minute, value.second, value.microsecond)):
            raise ValueError("This daily mission editor requires UTC midnight boundaries.")
        return value

    @model_validator(mode="after")
    def forward_time(self):
        if self.end_exclusive <= self.start:
            raise ValueError("The end of the time window must follow its start.")
        if self.end_exclusive - self.start != timedelta(days=1):
            raise ValueError("This daily mission covers exactly one UTC day; use separate missions for separate days.")
        return self

class Depth(StrictModel):
    target_m: FiniteFloat = Field(ge=0, le=10000)
    minimum_m: FiniteFloat = Field(ge=0, le=10000)
    maximum_m: FiniteFloat = Field(ge=0, le=10000)
    source_depth_m: FiniteFloat | None = Field(default=None, ge=0, le=10000)

    @model_validator(mode="after")
    def contains_target(self):
        if not self.minimum_m <= self.target_m <= self.maximum_m:
            raise ValueError("The target depth must lie inside the allowed depth range.")
        if self.source_depth_m is not None and not self.minimum_m <= self.source_depth_m <= self.maximum_m:
            raise ValueError("The resolved source depth falls outside the allowed depth range.")
        return self

class Comparison(StrictModel):
    variable: Literal["chlorophyll_a"] = "chlorophyll_a"
    canonical_unit: Literal["ug/L"] = "ug/L"
    method: Literal["within_area_percentile"] = "within_area_percentile"
    percentile: FiniteFloat = Field(default=75, gt=0, lt=100)
    operator: Literal["strictly_greater"] = "strictly_greater"
    reference: Literal["valid_native_model_water_cells_before_site_exclusions"] = "valid_native_model_water_cells_before_site_exclusions"
    interpretation: Literal["relative_screening_not_ecological_status"] = "relative_screening_not_ecological_status"

class Constraints(StrictModel):
    sample_capacity: int = Field(strict=True, ge=1, le=100)
    required_site_ids: list[str] = Field(default_factory=list)
    excluded_site_ids: list[str] = Field(default_factory=list)
    completed_site_ids: list[str] = Field(default_factory=list)
    minimum_spacing_m: FiniteFloat = Field(default=2000, ge=0)
    travel_limit_km: FiniteFloat | None = Field(default=None, gt=0)
    travel_basis: str | None = Field(default=None, max_length=500)
    travel_feasibility: Literal["not_evaluated"] = "not_evaluated"

    @field_validator("required_site_ids", "excluded_site_ids", "completed_site_ids")
    @classmethod
    def ids_are_unique(cls, ids):
        if len(ids) != len(set(ids)):
            raise ValueError("Site IDs must not be duplicated.")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", s) for s in ids):
            raise ValueError("Site IDs may contain letters, digits, hyphens and underscores only.")
        return ids

    @model_validator(mode="after")
    def consistent_resources(self):
        required, excluded, completed = map(set, (self.required_site_ids, self.excluded_site_ids, self.completed_site_ids))
        if (required | completed) & excluded:
            raise ValueError("A required or completed site cannot also be excluded.")
        if len(required | completed) > self.sample_capacity:
            raise ValueError("Required and completed visits exceed the total sample capacity.")
        if self.travel_limit_km is not None and not (self.travel_basis or "").strip():
            raise ValueError("Record the source or reason for a travel limit.")
        if self.travel_limit_km is None and self.travel_basis:
            raise ValueError("A travel basis requires a numeric travel limit.")
        return self

    @property
    def remaining_capacity(self):
        return self.sample_capacity - len(self.completed_site_ids)

    @property
    def outstanding_required_site_ids(self):
        return sorted(set(self.required_site_ids) - set(self.completed_site_ids))

    @property
    def discretionary_capacity(self):
        return self.remaining_capacity - len(self.outstanding_required_site_ids)

class SettingStatus(StrictModel):
    state: Literal["proposed", "confirmed"] = "proposed"
    basis: str = Field(min_length=1, max_length=500)

class Mission(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1, max_length=120)
    primary_user: Literal["coastal_monitoring_sampling_coordinator"] = "coastal_monitoring_sampling_coordinator"
    question: str = Field(min_length=20, max_length=1000)
    region: Region
    window: Window
    depth: Depth
    comparison: Comparison = Field(default_factory=Comparison)
    constraints: Constraints
    settings_status: dict[str, SettingStatus]
    human_review_required: Literal[True] = True
    user_need_status: Literal["unvalidated"] = "unvalidated"
    data_status: Literal["not_yet_resolved"] = "not_yet_resolved"
    expected_output: str = Field(min_length=20, max_length=1000)

    @property
    def decision_example(self):
        c = self.constraints
        return (f"For {self.region.name} on {self.window.start:%Y-%m-%d} UTC at "
                f"{self.depth.target_m:g} m, the coordinator has {c.sample_capacity} total visits. "
                f"{len(c.completed_site_ids)} completed visits leave {c.remaining_capacity} visits, "
                f"including {len(c.outstanding_required_site_ids)} outstanding required sites and "
                f"up to {c.discretionary_capacity} discretionary choices. The eventual output is "
                "site IDs, coordinates, evidence, reasons and gaps for review. If eligible sites "
                "are insufficient, report the shortfall; never fill the plan with ineligible sites.")

    @field_validator("settings_status")
    @classmethod
    def status_coverage(cls, value):
        required = {"region", "window", "depth", "comparison", "capacity", "spacing", "site_access"}
        if set(value) != required:
            raise ValueError("Setting status must cover region, window, depth, comparison, capacity, spacing and site_access.")
        return value

def load_mission(path):
    return Mission.model_validate_json(path.read_text(encoding="utf-8"))

def parse_site_ids(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[,\n]", text) if part.strip()]


def reconcile_edits(base: dict, candidate: dict) -> Mission:
    """Invalidate only confirmations affected by an edit, including site access."""
    import copy
    data = copy.deepcopy(candidate)
    changed = {field for field in ("region", "window", "depth", "comparison")
               if data[field] != base[field]}
    # A depth resolved for a previous area/day/range is not reusable evidence.
    if changed & {"region", "window", "depth"}:
        data["depth"]["source_depth_m"] = None
        changed.add("depth")
    if "region" in changed:
        changed.add("site_access")
    for status, fields in {
        "capacity": ("sample_capacity",), "spacing": ("minimum_spacing_m",),
        "site_access": ("required_site_ids", "excluded_site_ids", "completed_site_ids",
                        "travel_limit_km", "travel_basis"),
    }.items():
        if any(data["constraints"][field] != base["constraints"][field] for field in fields):
            changed.add(status)
    for status in changed:
        data["settings_status"][status] = {
            "state": "proposed", "basis": "Changed in the mission editor; confirmation is pending."}
    data["expected_output"] = (
        "A reviewed plan within the remaining visit capacity, including outstanding required sites, "
        "site IDs, coordinates, evidence, selection reasons, data gaps and any shortfall."
    )
    return Mission.model_validate(data)
