"""Profile routes. Three stable fields, no model requests."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import Profile
from app.api.schemas.memories import ProfileResponse, ProfileUpdate

router = APIRouter(prefix="/profile", tags=["Profile"])


@router.get("", response_model=ProfileResponse, summary="Get the structured profile")
async def get_profile(profile: Profile) -> ProfileResponse:
    return ProfileResponse(**await profile.get())


@router.patch(
    "",
    response_model=ProfileResponse,
    summary="Update profile fields",
    description=(
        "Partial update: omitted fields keep their value. Sending an explicit "
        "`null` clears that field."
    ),
)
async def update_profile(payload: ProfileUpdate, profile: Profile) -> ProfileResponse:
    # `exclude_unset` is what separates "not mentioned" from "explicitly null".
    fields = payload.model_dump(exclude_unset=True)
    if fields:
        await profile.update(**fields)
    return ProfileResponse(**await profile.get())


@router.delete(
    "",
    response_model=ProfileResponse,
    summary="Clear the profile",
    description=(
        "Clears the structured profile only. Long-term memories and "
        "conversation history are left untouched; delete those explicitly if "
        "that is what you want."
    ),
)
async def clear_profile(profile: Profile) -> ProfileResponse:
    return ProfileResponse(**await profile.clear())
