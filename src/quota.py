"""Read the same accelerator quota service used by Kaggle's official SDK."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

QUOTA_URL = "https://api.kaggle.com/v1/kernels.KernelsApiService/GetAcceleratorQuotaStatistics"


def _seconds(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str) and value.endswith("s"):
        try:
            return max(0.0, float(value[:-1]))
        except ValueError:
            return None
    return None


def fetch_quota(headers: dict[str, str], auth: tuple[str, str] | None) -> dict[str, Any]:
    """Get a snapshot; unknown/missing values remain unknown, never zero by assumption."""
    if not (headers or auth):
        return {"available": False, "error": "Kaggle credentials are not configured."}
    try:
        response = httpx.post(QUOTA_URL, json={}, headers=headers, auth=auth, timeout=15.0)
        if response.status_code != 200:
            return {"available": False, "error": f"Kaggle quota returned HTTP {response.status_code}."}
        data = response.json()
        gpu = data.get("gpuQuota") or data.get("gpu_quota")
        if not isinstance(gpu, dict):
            return {"available": False, "error": "Kaggle did not return GPU quota information."}
        total = _seconds(gpu.get("totalTimeAllowed", gpu.get("total_time_allowed")))
        used = _seconds(gpu.get("timeUsed", gpu.get("time_used")))
        reserved = _seconds(gpu.get("timeReserved", gpu.get("time_reserved")))
        if total is None or used is None:
            return {"available": False, "error": "Kaggle returned incomplete GPU quota information."}
        return {
            "available": True,
            "used_hours": used / 3600,
            "reserved_hours": None if reserved is None else reserved / 3600,
            "total_hours": total / 3600,
            "remaining_hours": max(0, total - used - reserved) / 3600 if reserved is not None else None,
            "reset_at": data.get("quotaRefreshTime") or data.get("quota_refresh_time"),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return {"available": False, "error": "Could not read Kaggle quota. Check your connection and credentials."}
