# src/churn_gym/presentation/api/schemas.py
from datetime import date
from typing import Optional

from pydantic import BaseModel


class RawMemberRecordSchema(BaseModel):
    member_id: str
    name: Optional[str] = None
    age: Optional[float] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    phone_number: Optional[str] = None
    membership_type: Optional[str] = None
    join_date: Optional[date] = None
    last_visit_date: Optional[date] = None
    favorite_exercise: Optional[str] = None
    avg_workout_duration_min: Optional[float] = None
    avg_calories_burned: Optional[float] = None
    total_weight_lifted_kg: Optional[float] = None
    visits_per_month: Optional[float] = None
