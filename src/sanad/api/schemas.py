from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Program = Literal["Express", "Preferred", "General", "Small loan", "Community", "Patriot", "Other"]
BusinessAge = Literal["Startup", "New", "Existing", "Acquisition", "Unknown"]


class Loan(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "amount": 50000, "guarantee_pct": 0.5, "jobs": 3, "program": "Express", "sector": "48-49", "naics4": "4841",
        "state": "FL", "business_age": "New", "franchise": False, "approval_date": "2024-02-15", "term_months": 120}})

    amount: float = Field(gt=0, le=5_000_000, description="Approved amount in USD")
    guarantee_pct: float = Field(ge=0, le=1, description="Share guaranteed by the SBA")
    jobs: int = Field(ge=0, le=10_000)
    program: Program
    sector: str = Field(description="2-digit NAICS sector, e.g. '72' or '44-45'")
    naics4: str | None = Field(default=None, pattern=r"^\d{4}$")
    state: str = Field(pattern=r"^[A-Z]{2}$")
    business_age: BusinessAge = "Existing"
    franchise: bool = False
    approval_date: date
    term_months: int = Field(gt=0, le=432, description="Used for the ECL only, never for the PD")


class Reason(BaseModel):
    feature: str
    label: str
    risk_multiplier: float


class Score(BaseModel):
    model_version: str
    as_of: date
    pd_12m: float
    risk_decile: int = Field(description="1 = safest tenth of the live book, 10 = riskiest")
    scorecard_points: int
    reasons: list[Reason]


class ECL(BaseModel):
    model_version: str
    stage: int
    pd_12m: float
    pd_12m_expected_at_origination: float
    pd_lifetime: float
    exposure: float
    ecl_gross: float
    ecl_net_of_guarantee: float
    by_scenario: dict[str, float]
