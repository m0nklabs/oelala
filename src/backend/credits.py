"""
Oelala Credits System
Pay-as-you-go credit management for AI generation.
"""

import os
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlparse
import httpx
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Debug flag
DEBUG = os.getenv("OELALA_DEBUG", "0") == "1"

# Credits system toggle - set to "0" to disable credits checking
CREDITS_ENABLED = os.getenv("CREDITS_ENABLED", "1") == "1"


class CreditConfigurationError(RuntimeError):
    """Credits are enabled but a required setting is missing or invalid.

    Raised before an HTTP client is built; the HTTP layer maps it to 503 with the
    message as detail, so an unset env var never surfaces as a generic 500.
    """


def validate_supabase_url(value: str) -> str:
    """Validate a Supabase base URL once and return it without trailing slashes.

    The empty value used to travel into httpx, whose "Request URL is missing an
    'http://' or 'https://' protocol." error became `500 Internal generation error`.
    A relative or scheme-less value is refused here for the same reason
    project_paths._override refuses relative paths.
    """
    url = (value or "").strip()
    if not url:
        raise CreditConfigurationError("configuration missing: SUPABASE_URL")
    try:
        parsed = urlparse(url)
        # Accessing .port validates a non-numeric port; urlparse raises ValueError itself for a
        # malformed host such as `https://[broken`. Both must be configuration errors, not 500s.
        _ = parsed.port
        valid = (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
            and bool(parsed.hostname)
        )
    except ValueError as exc:
        raise CreditConfigurationError(
            "configuration invalid: SUPABASE_URL (must be an http(s) URL)"
        ) from exc
    if not valid:
        raise CreditConfigurationError(
            "configuration invalid: SUPABASE_URL (must be an http(s) URL)"
        )
    return url.rstrip("/")


def debug_log(msg: str):
    if DEBUG:
        logger.info(f"💰 CREDITS: {msg}")


# =============================================================================
# Configuration
# =============================================================================

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv(
    "SUPABASE_SERVICE_KEY", ""
)  # Service role key for backend
STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")

# Welcome bonus
WELCOME_CREDITS = 25
VERIFICATION_BONUS = 10


# =============================================================================
# Credit Costs per Generation Type
# =============================================================================


class GenerationType(str, Enum):
    """Types of generation with associated credit costs."""

    # Images
    SDXL = "sdxl"
    SDXL_HD = "sdxl_hd"
    FLUX = "flux"
    FLUX_HD = "flux_hd"
    KREA2 = "krea2"
    KREA2_HD = "krea2_hd"

    # Videos — live families (MiniMax-H3, LTX-2.3)
    VIDEO_I2V_SHORT = "video_i2v_short"  # 3 sec 720p
    VIDEO_I2V_MEDIUM = "video_i2v_medium"  # 5 sec 720p
    VIDEO_I2V_HD_SHORT = "video_i2v_hd_short"  # 3 sec 1080p
    VIDEO_I2V_HD_MEDIUM = "video_i2v_hd_medium"  # 5 sec 1080p
    VIDEO_T2V_SHORT = "video_t2v_short"  # 3 sec
    VIDEO_T2V_MEDIUM = "video_t2v_medium"  # 5 sec

    # Videos — legacy Wan 2.2 tiers, retired 2026-10-01.
    # These members are NOT offered to users anymore. They stay because the
    # generation_type string is persisted in credit_transactions.metadata (see
    # credits_api.deduct_credits), so historical rows must keep resolving to the
    # exact price they were charged. Do not reuse for new generations.
    WAN22_I2V_SHORT = "wan22_i2v_short"  # 3 sec 720p
    WAN22_I2V_MEDIUM = "wan22_i2v_medium"  # 5 sec 720p
    WAN22_I2V_HD_SHORT = "wan22_i2v_hd_short"  # 3 sec 1080p
    WAN22_I2V_HD_MEDIUM = "wan22_i2v_hd_medium"  # 5 sec 1080p
    WAN22_T2V_SHORT = "wan22_t2v_short"  # 3 sec
    WAN22_T2V_MEDIUM = "wan22_t2v_medium"  # 5 sec

    # Audio
    MMAUDIO_SHORT = "mmaudio_short"  # <10 sec
    MMAUDIO_LONG = "mmaudio_long"  # 10-30 sec
    VOICE_CLONE = "voice_clone"


# Base credit costs
CREDIT_COSTS: Dict[GenerationType, int] = {
    # Images (cheap)
    GenerationType.SDXL: 1,
    GenerationType.SDXL_HD: 2,
    GenerationType.FLUX: 2,
    GenerationType.FLUX_HD: 3,
    GenerationType.KREA2: 1,
    GenerationType.KREA2_HD: 2,
    # Videos (expensive) — live tiers
    GenerationType.VIDEO_I2V_SHORT: 5,
    GenerationType.VIDEO_I2V_MEDIUM: 8,
    GenerationType.VIDEO_I2V_HD_SHORT: 10,
    GenerationType.VIDEO_I2V_HD_MEDIUM: 15,
    GenerationType.VIDEO_T2V_SHORT: 8,
    GenerationType.VIDEO_T2V_MEDIUM: 12,
    # Videos — legacy Wan 2.2 tiers (history only, see GenerationType)
    GenerationType.WAN22_I2V_SHORT: 5,
    GenerationType.WAN22_I2V_MEDIUM: 8,
    GenerationType.WAN22_I2V_HD_SHORT: 10,
    GenerationType.WAN22_I2V_HD_MEDIUM: 15,
    GenerationType.WAN22_T2V_SHORT: 8,
    GenerationType.WAN22_T2V_MEDIUM: 12,
    # Audio
    GenerationType.MMAUDIO_SHORT: 3,
    GenerationType.MMAUDIO_LONG: 5,
    GenerationType.VOICE_CLONE: 20,
}


def calculate_credits(
    generation_type: str,
    width: int = 1024,
    height: int = 1024,
    duration_seconds: Optional[int] = None,
    steps: int = 20,
) -> int:
    """
    Calculate credit cost for a generation job.

    Args:
        generation_type: Type of generation (e.g., 'sdxl', 'video_i2v').
            Legacy 'wan22_i2v' / 'wan22_t2v' values still resolve, so historical
            records keep their original price.
        width: Output width in pixels
        height: Output height in pixels
        duration_seconds: Video/audio duration
        steps: Inference steps (affects quality/time)

    Returns:
        Number of credits required
    """
    # Normalize type
    gen_type = generation_type.lower().replace("-", "_")

    # Map API endpoints to generation types
    type_mapping = {
        "generate_image": GenerationType.SDXL,
        "generate_sdxl": GenerationType.SDXL,
        "generate_flux": GenerationType.FLUX,
        "generate": "video_i2v",  # Dynamic based on params
        "generate_text": "video_t2v",
        "generate_pose": "video_i2v",
        "generate_audio": GenerationType.MMAUDIO_SHORT,
        "mmaudio": GenerationType.MMAUDIO_SHORT,
        # Live family aliases
        "video_i2v": "video_i2v",
        "video_t2v": "video_t2v",
        "minimax_h3": "video_i2v",
        "minimax_h3_i2v": "video_i2v",
        "minimax_h3_t2v": "video_t2v",
        "ltx2": "video_i2v",
        "ltx23": "video_i2v",
        # Legacy Wan 2.2 endpoint/type names. Retired 2026-10-01: kept so the
        # generation_type strings stored on historical credit_transactions
        # still price identically.
        "generate_wan22": "wan22_i2v",
        "generate_wan22_comfyui": "wan22_i2v",
        "generate_wan22_async": "wan22_i2v",
        "wan22_i2v": "wan22_i2v",
        "wan22_t2v": "wan22_t2v",
    }

    # Get base generation type
    mapped = type_mapping.get(gen_type, gen_type)

    # Dynamic video type based on duration and resolution.
    # Each family maps to (hd_long, hd_short, sd_long, sd_short) for I2V and
    # (long, short) for T2V.
    video_tiers = {
        "video_i2v": (
            GenerationType.VIDEO_I2V_HD_MEDIUM,
            GenerationType.VIDEO_I2V_HD_SHORT,
            GenerationType.VIDEO_I2V_MEDIUM,
            GenerationType.VIDEO_I2V_SHORT,
        ),
        "wan22_i2v": (
            GenerationType.WAN22_I2V_HD_MEDIUM,
            GenerationType.WAN22_I2V_HD_SHORT,
            GenerationType.WAN22_I2V_MEDIUM,
            GenerationType.WAN22_I2V_SHORT,
        ),
        "video_t2v": (
            GenerationType.VIDEO_T2V_MEDIUM,
            GenerationType.VIDEO_T2V_SHORT,
        ),
        "wan22_t2v": (
            GenerationType.WAN22_T2V_MEDIUM,
            GenerationType.WAN22_T2V_SHORT,
        ),
    }

    if mapped in video_tiers:
        tiers = video_tiers[mapped]
        is_hd = width > 1280 or height > 720
        is_long = bool(duration_seconds and duration_seconds > 3)

        if len(tiers) == 4:
            if is_hd and is_long:
                base_type = tiers[0]
            elif is_hd:
                base_type = tiers[1]
            elif is_long:
                base_type = tiers[2]
            else:
                base_type = tiers[3]
        else:
            base_type = tiers[0] if is_long else tiers[1]
    elif isinstance(mapped, GenerationType):
        base_type = mapped
    else:
        # Try direct enum lookup
        try:
            base_type = GenerationType(gen_type)
        except ValueError:
            debug_log(f"Unknown generation type: {gen_type}, defaulting to 2 credits")
            return 2  # Default cost for unknown types

    # Get base cost
    base_cost = CREDIT_COSTS.get(base_type, 2)

    # HD resolution multiplier (>720p)
    is_hd = width > 1280 or height > 720
    if is_hd and "_hd" not in base_type.value:
        base_cost = int(base_cost * 1.5)

    # Duration multiplier for video/audio: tiered by duration. The original
    # branch order made the 2.0x tier unreachable (anything >10 is also >5, so
    # the elif never fired) — every video above 5 s paid flat 1.5x. Reordered
    # so the tiers actually apply.
    if duration_seconds:
        if duration_seconds > 10:
            base_cost = int(base_cost * 2.0)
        elif duration_seconds > 5:
            base_cost = int(base_cost * 1.5)

    # Steps multiplier (for image generation)
    if steps > 30:
        base_cost = int(base_cost * 1.2)

    debug_log(f"Calculated {base_cost} credits for {gen_type} ({width}x{height})")
    return max(1, base_cost)


# =============================================================================
# Credit Packages
# =============================================================================


@dataclass
class CreditPackage:
    """Credit package available for purchase."""

    id: str
    name: str
    credits: int
    price_cents: int
    currency: str = "EUR"
    stripe_price_id: Optional[str] = None
    is_active: bool = True


# Default packages (also stored in database)
DEFAULT_PACKAGES: List[CreditPackage] = [
    CreditPackage("starter", "Starter", 100, 500, "EUR"),
    CreditPackage("basic", "Basic", 500, 2000, "EUR"),
    CreditPackage("pro", "Pro", 1500, 5000, "EUR"),
    CreditPackage("studio", "Studio", 5000, 15000, "EUR"),
    CreditPackage("enterprise", "Enterprise", 20000, 50000, "EUR"),
]


# =============================================================================
# Pydantic Models for API
# =============================================================================


class CreditBalance(BaseModel):
    """User credit balance response."""

    balance: int
    lifetime_purchased: int
    lifetime_used: int


class CreditPackageResponse(BaseModel):
    """Credit package for API response."""

    id: str
    name: str
    credits: int
    price_cents: int
    currency: str


class CreditEstimate(BaseModel):
    """Credit cost estimate response."""

    estimated_credits: int
    breakdown: Dict[str, Any]
    current_balance: Optional[int] = None
    sufficient: Optional[bool] = None


class CreditTransaction(BaseModel):
    """Credit transaction record."""

    id: str
    amount: int
    type: str  # 'purchase', 'bonus', 'generation', 'refund', 'admin'
    description: Optional[str]
    reference_id: Optional[str]
    created_at: datetime


class InsufficientCreditsError(Exception):
    """Raised when user doesn't have enough credits."""

    def __init__(
        self, required: int, available: int, packages: List[CreditPackage] = None
    ):
        self.required = required
        self.available = available
        self.packages = packages or DEFAULT_PACKAGES
        super().__init__(f"Insufficient credits: need {required}, have {available}")


# =============================================================================
# Credit Manager
# =============================================================================


class CreditManager:
    """
    Manages user credits via Supabase.

    Handles:
    - Balance queries
    - Credit deduction (with atomic transactions)
    - Credit addition (purchases, bonuses)
    - Transaction logging
    """

    def __init__(self, supabase_url: str = None, service_key: str = None):
        self.supabase_url = supabase_url or SUPABASE_URL
        self.service_key = service_key or SUPABASE_SERVICE_KEY
        self._client: Optional[httpx.AsyncClient] = None
        self._configuration_checked = False
        self._configuration_error: Optional[str] = None

    def _configuration_problem(self) -> Optional[str]:
        """Return why the manager cannot call Supabase, validating once per instance.

        Validation is skipped entirely while ``CREDITS_ENABLED`` is false: a deployment
        that runs without credits must not need Supabase configuration. The result is
        cached so each manager validates its base URL only once.
        """
        if not CREDITS_ENABLED:
            return None
        if self._configuration_checked:
            return self._configuration_error
        try:
            self.supabase_url = validate_supabase_url(self.supabase_url)
        except CreditConfigurationError as exc:
            self._configuration_error = str(exc)
        self._configuration_checked = True
        return self._configuration_error

    @property
    def headers(self) -> Dict[str, str]:
        """Auth headers for Supabase REST API."""
        return {
            "apikey": self.service_key,
            "Authorization": f"Bearer {self.service_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }

    async def get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        problem = self._configuration_problem()
        if problem:
            raise CreditConfigurationError(problem)
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=f"{self.supabase_url}/rest/v1",
                headers=self.headers,
                timeout=30.0,
            )
        return self._client

    async def close(self):
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    # -------------------------------------------------------------------------
    # Balance Operations
    # -------------------------------------------------------------------------

    async def get_balance(self, user_id: str) -> CreditBalance:
        """
        Get user's current credit balance.

        Creates record with welcome bonus if user doesn't exist.
        """
        # Return unlimited credits if system is disabled
        if not CREDITS_ENABLED:
            debug_log(f"Credits disabled - returning unlimited balance for {user_id}")
            return CreditBalance(
                balance=999999,
                lifetime_purchased=0,
                lifetime_used=0,
            )

        client = await self.get_client()

        # Try to get existing balance
        response = await client.get(
            "/user_credits",
            params={"user_id": f"eq.{user_id}", "select": "*"},
        )

        if response.status_code == 200 and response.json():
            data = response.json()[0]
            return CreditBalance(
                balance=data["balance"],
                lifetime_purchased=data["lifetime_purchased"],
                lifetime_used=data["lifetime_used"],
            )

        # Create new record with welcome bonus
        debug_log(f"Creating credit record for new user {user_id}")
        return await self._create_user_credits(user_id)

    async def _create_user_credits(
        self, user_id: str, _retry: bool = False
    ) -> CreditBalance:
        """Create credit record for new user with welcome bonus."""
        client = await self.get_client()

        # Insert user_credits
        response = await client.post(
            "/user_credits",
            json={
                "user_id": user_id,
                "balance": WELCOME_CREDITS,
                "lifetime_purchased": 0,
                "lifetime_used": 0,
            },
        )

        if response.status_code not in (200, 201):
            # Might already exist (race condition) - but don't recurse infinitely
            if _retry:
                debug_log(
                    f"Failed to create/get credits for {user_id}: {response.status_code} {response.text}"
                )
                raise ValueError(
                    f"Failed to create user credits: {response.status_code}"
                )
            # Try to get existing record once more
            client2 = await self.get_client()
            get_response = await client2.get(
                "/user_credits",
                params={"user_id": f"eq.{user_id}", "select": "*"},
            )
            if get_response.status_code == 200 and get_response.json():
                data = get_response.json()[0]
                return CreditBalance(
                    balance=data["balance"],
                    lifetime_purchased=data["lifetime_purchased"],
                    lifetime_used=data["lifetime_used"],
                )
            # Still nothing? Error out instead of infinite loop
            debug_log(
                f"Cannot create or find credits for {user_id}: POST={response.status_code}, GET={get_response.status_code}"
            )
            raise ValueError(f"Failed to create or retrieve user credits for {user_id}")

        # Log welcome bonus transaction
        await self._log_transaction(
            user_id=user_id,
            amount=WELCOME_CREDITS,
            type="bonus",
            description="Welcome bonus credits",
        )

        return CreditBalance(
            balance=WELCOME_CREDITS,
            lifetime_purchased=0,
            lifetime_used=0,
        )

    # -------------------------------------------------------------------------
    # Credit Operations
    # -------------------------------------------------------------------------

    async def check_and_reserve(self, user_id: str, amount: int) -> bool:
        """
        Check if user has enough credits and reserve them atomically.

        Uses Supabase RPC for atomic operation.
        Returns True if reserved, raises InsufficientCreditsError if not.
        Raises HTTPException 403 if user is suspended.
        """
        # Bypass credits if disabled
        if not CREDITS_ENABLED:
            debug_log(f"Credits disabled - bypassing check for {user_id}")
            return True

        if amount <= 0:
            return True

        client = await self.get_client()

        # Check if user is suspended FIRST before checking credits
        from fastapi import HTTPException

        suspend_response = await client.get(
            "/user_credits",
            params={
                "user_id": f"eq.{user_id}",
                "select": "is_suspended,suspension_reason",
            },
        )

        if suspend_response.status_code == 200:
            data = suspend_response.json()
            if data and data[0].get("is_suspended"):
                reason = data[0].get("suspension_reason") or "Account suspended"
                debug_log(f"User {user_id} is suspended: {reason}")
                raise HTTPException(
                    status_code=403,
                    detail=f"Account suspended: {reason}. Contact support if you believe this is an error.",
                )

        # Atomic decrement with balance check
        # UPDATE user_credits SET balance = balance - $amount
        # WHERE user_id = $user_id AND balance >= $amount
        response = await client.patch(
            "/user_credits",
            params={
                "user_id": f"eq.{user_id}",
                "balance": f"gte.{amount}",  # Only if balance >= amount
            },
            json={
                "balance": f"balance - {amount}",  # Raw SQL expression doesn't work in REST
            },
        )

        # Supabase REST doesn't support raw SQL expressions
        # We need to use RPC or do a transaction manually
        # For now, use two-step approach with optimistic locking

        balance = await self.get_balance(user_id)
        if balance.balance < amount:
            raise InsufficientCreditsError(
                required=amount,
                available=balance.balance,
                packages=DEFAULT_PACKAGES,
            )

        # Deduct credits
        response = await client.patch(
            "/user_credits",
            params={"user_id": f"eq.{user_id}"},
            json={
                "balance": balance.balance - amount,
                "lifetime_used": balance.lifetime_used + amount,
                "updated_at": datetime.utcnow().isoformat(),
            },
        )

        if response.status_code not in (200, 204):
            logger.error(f"Failed to deduct credits: {response.text}")
            raise Exception("Failed to reserve credits")

        debug_log(f"Reserved {amount} credits for user {user_id}")
        return True

    async def deduct(
        self,
        user_id: str,
        amount: int,
        reference_id: str,
        description: str = None,
        metadata: Dict[str, Any] = None,
    ) -> bool:
        """
        Deduct credits and log transaction atomically.

        Call this after generation completes successfully.
        Balance should be verified with check_credits before calling this.

        Uses database RPC function to avoid race conditions.
        """
        client = await self.get_client()

        # Use atomic database RPC function to deduct credits
        # This handles: balance check, deduction, lifetime_used update, and transaction logging
        response = await client.post(
            "/rpc/deduct_credits",
            json={
                "p_user_id": user_id,
                "p_amount": amount,
                "p_description": description or "Generation job",
                "p_reference_id": reference_id,
                "p_metadata": metadata or {},
            },
        )

        if response.status_code not in (200, 201):
            logger.error(f"Failed to deduct credits via RPC: {response.text}")
            raise Exception("Failed to deduct credits")

        # Check RPC result
        result = response.json()
        if result and len(result) > 0:
            result_row = result[0]
            if not result_row.get("success", False):
                error_msg = result_row.get("error", "Unknown error")
                logger.error(f"Credit deduction failed: {error_msg}")
                raise Exception(f"Failed to deduct credits: {error_msg}")

            debug_log(
                f"Deducted {amount} credits from user {user_id}, new balance: {result_row.get('new_balance')}, ref={reference_id}"
            )
        else:
            logger.warning("RPC returned empty result")

        return True

    async def add_credits(
        self,
        user_id: str,
        amount: int,
        type: str,
        description: str = None,
        reference_id: str = None,
        metadata: Dict[str, Any] = None,
    ) -> CreditBalance:
        """
        Add credits to user account (purchase, bonus, refund).
        """
        client = await self.get_client()

        # Get current balance
        balance = await self.get_balance(user_id)

        # Update with addition
        new_balance = balance.balance + amount
        new_lifetime = balance.lifetime_purchased + (
            amount if type == "purchase" else 0
        )

        response = await client.patch(
            "/user_credits",
            params={"user_id": f"eq.{user_id}"},
            json={
                "balance": new_balance,
                "lifetime_purchased": new_lifetime,
                "updated_at": datetime.utcnow().isoformat(),
            },
        )

        if response.status_code not in (200, 204):
            logger.error(f"Failed to add credits: {response.text}")
            raise Exception("Failed to add credits")

        # Log transaction
        await self._log_transaction(
            user_id=user_id,
            amount=amount,
            type=type,
            description=description,
            reference_id=reference_id,
            metadata=metadata,
        )

        debug_log(f"Added {amount} credits to user {user_id}, type={type}")

        return CreditBalance(
            balance=new_balance,
            lifetime_purchased=new_lifetime,
            lifetime_used=balance.lifetime_used,
        )

    async def refund(
        self,
        user_id: str,
        amount: int,
        reference_id: str,
        reason: str = None,
    ) -> CreditBalance:
        """
        Refund credits for failed generation.
        """
        return await self.add_credits(
            user_id=user_id,
            amount=amount,
            type="refund",
            description=reason or "Generation failed - credits refunded",
            reference_id=reference_id,
        )

    async def has_refund_transaction(self, user_id: str, reference_id: str) -> bool:
        """Return whether a refund for ``reference_id`` is already logged.

        Used as an idempotency guard before retrying a refund. Raises when the
        lookup fails so callers never mistake an unavailable check for "no
        refund exists" and credit the user a second time.
        """
        client = await self.get_client()
        response = await client.get(
            "/credit_transactions",
            params={
                "user_id": f"eq.{user_id}",
                "type": "eq.refund",
                "reference_id": f"eq.{reference_id}",
                "select": "id",
                "limit": 1,
            },
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to check refund transaction for {reference_id}: "
                f"{response.status_code} {response.text}"
            )
        return bool(response.json())

    # -------------------------------------------------------------------------
    # Transaction Log
    # -------------------------------------------------------------------------

    async def _log_transaction(
        self,
        user_id: str,
        amount: int,
        type: str,
        description: str = None,
        reference_id: str = None,
        metadata: Dict[str, Any] = None,
    ):
        """Log a credit transaction."""
        client = await self.get_client()

        response = await client.post(
            "/credit_transactions",
            json={
                "user_id": user_id,
                "amount": amount,
                "type": type,
                "description": description,
                "reference_id": reference_id,
                "metadata": metadata or {},
            },
        )

        if response.status_code not in (200, 201):
            logger.warning(f"Failed to log transaction: {response.text}")

    async def get_transactions(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> List[CreditTransaction]:
        """Get user's transaction history."""
        client = await self.get_client()

        response = await client.get(
            "/credit_transactions",
            params={
                "user_id": f"eq.{user_id}",
                "select": "*",
                "order": "created_at.desc",
                "limit": limit,
                "offset": offset,
            },
        )

        if response.status_code != 200:
            return []

        return [
            CreditTransaction(
                id=row["id"],
                amount=row["amount"],
                type=row["type"],
                description=row.get("description"),
                reference_id=row.get("reference_id"),
                created_at=datetime.fromisoformat(
                    row["created_at"].replace("Z", "+00:00")
                ),
            )
            for row in response.json()
        ]

    # -------------------------------------------------------------------------
    # Packages
    # -------------------------------------------------------------------------

    async def get_packages(self) -> List[CreditPackageResponse]:
        """Get available credit packages."""
        client = await self.get_client()

        response = await client.get(
            "/credit_packages",
            params={
                "is_active": "eq.true",
                "select": "id,name,credits,price_cents,currency",
                "order": "sort_order.asc",
            },
        )

        if response.status_code != 200 or not response.json():
            # Return defaults if DB not set up
            return [
                CreditPackageResponse(
                    id=p.id,
                    name=p.name,
                    credits=p.credits,
                    price_cents=p.price_cents,
                    currency=p.currency,
                )
                for p in DEFAULT_PACKAGES
            ]

        return [CreditPackageResponse(**row) for row in response.json()]


# =============================================================================
# Singleton Instance
# =============================================================================

_credit_manager: Optional[CreditManager] = None


def get_credit_manager() -> CreditManager:
    """Get singleton CreditManager instance."""
    global _credit_manager
    if _credit_manager is None:
        _credit_manager = CreditManager()
    return _credit_manager


# =============================================================================
# FastAPI Dependency
# =============================================================================


async def require_credits(amount: int):
    """
    FastAPI dependency to require credits for an endpoint.

    Usage:
        @app.post("/generate")
        async def generate(user: User = Depends(get_current_user)):
            credits_required = calculate_credits("sdxl", 1024, 1024)
            await require_credits(credits_required)(user)
            # ... do generation
    """

    async def check(user):
        from fastapi import HTTPException

        manager = get_credit_manager()
        try:
            await manager.check_and_reserve(user.id, amount)
        except CreditConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        return amount

    return check
