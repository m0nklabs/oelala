"""
Oelala Discord Bot Example
=========================

A Discord bot that dispatches AI images and videos through the Oelala V2 API.

Setup:
    1. pip install discord.py oelala
    2. Create a Discord bot at https://discord.com/developers/applications
    3. Set environment variables:
       - DISCORD_TOKEN: Your Discord bot token
       - OELALA_ACCESS_TOKEN: Supabase JWT bearer token for the V2 API
       - OELALA_API_KEY: Optional oelala_ API key (only needed for /credits)
       - OELALA_BASE_URL: Optional API base URL (defaults to the SDK default)
    4. python discord_bot.py

Notes:
    V2 generation (POST /v2/generate) is bearer-token only today: oelala_ API
    keys (X-API-Key) authenticate only GET /api/v1/credits and
    GET /api/v1/health, and API-key auth on V2 is not available yet (epic #317
    S3). POST /v2/estimate and GET /v2/adapters are public. There is no
    /v2/jobs resource, so the generation commands report the V2 dispatch ack
    (prompt_id, status, adapter, credits used) and do not poll or download
    results.

Commands:
    /imagine <prompt>          - Dispatch a V2 text-to-image generation
    /video <prompt>            - Dispatch a V2 text-to-video generation
    /animate <image> <prompt>  - Dispatch a V2 image-to-video generation
    /adapters                  - List the registered V2 adapters
    /credits                   - Check your credit balance (needs OELALA_API_KEY)
"""

import base64
import os

import discord
from discord import app_commands

# Install: pip install oelala
from oelala import AsyncOelalaClient, V2GenerationRequest

# ── Configuration ────────────────────────────────────────────────

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
OELALA_ACCESS_TOKEN = os.environ["OELALA_ACCESS_TOKEN"]
OELALA_API_KEY = os.environ.get("OELALA_API_KEY") or None
OELALA_BASE_URL = os.environ.get("OELALA_BASE_URL") or None

# ── Bot Setup ────────────────────────────────────────────────────

intents = discord.Intents.default()
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)
oelala = AsyncOelalaClient(
    api_key=OELALA_API_KEY,
    access_token=OELALA_ACCESS_TOKEN,
    **({"base_url": OELALA_BASE_URL} if OELALA_BASE_URL else {}),
)


@client.event
async def on_ready():
    await tree.sync()
    print(f"✅ Bot ready as {client.user} — {len(client.guilds)} guilds")


async def dispatch(interaction: discord.Interaction, request: V2GenerationRequest, label: str):
    """Price and dispatch a V2 request, then report the dispatch ack."""
    estimate = await oelala.v2_estimate(request)
    result = await oelala.v2_generate(request)
    await interaction.followup.send(
        f"{label}\n> {request.prompt}\n"
        f"Adapter `{estimate.adapter}` — {estimate.credits_required} credits\n"
        f"Job `{result.prompt_id}` — {result.status} ({result.compute_target}), "
        f"{result.credits_used} credits used"
    )


# ── /imagine ─────────────────────────────────────────────────────

@tree.command(name="imagine", description="Dispatch a V2 text-to-image generation")
@app_commands.describe(
    prompt="Describe the image you want to create",
    width="Image width in pixels (adapter constraints apply)",
    height="Image height in pixels (adapter constraints apply)",
)
async def imagine(
    interaction: discord.Interaction,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
):
    await interaction.response.defer(thinking=True)

    try:
        request = V2GenerationRequest(
            operation="generate",
            target_type="image",
            prompt=prompt,
            width=width,
            height=height,
        )
        await dispatch(interaction, request, "🎨 Dispatching image generation...")
    except Exception as e:
        await interaction.followup.send(f"❌ Error: {e}")


# ── /video ───────────────────────────────────────────────────────

@tree.command(name="video", description="Dispatch a V2 text-to-video generation")
@app_commands.describe(
    prompt="Describe the video you want to create",
    aspect_ratio="Output aspect ratio (adapter constraints apply, e.g. 16:9)",
)
async def video(
    interaction: discord.Interaction,
    prompt: str,
    aspect_ratio: str = "16:9",
):
    await interaction.response.defer(thinking=True)

    try:
        # Frame count / FPS fall back to the selected adapter's defaults
        # (the MiniMax-H3 adapters use 124 frames at 24 fps, about 5 seconds).
        request = V2GenerationRequest(
            operation="generate",
            target_type="video",
            prompt=prompt,
            aspect_ratio=aspect_ratio,
        )
        await dispatch(interaction, request, "🎬 Dispatching video generation...")
    except Exception as e:
        await interaction.followup.send(f"❌ Error: {e}")


# ── /animate ─────────────────────────────────────────────────────

@tree.command(name="animate", description="Dispatch a V2 image-to-video generation")
@app_commands.describe(
    image="Upload the image to animate",
    prompt="Describe how the image should be animated",
)
async def animate(
    interaction: discord.Interaction,
    image: discord.Attachment,
    prompt: str,
):
    await interaction.response.defer(thinking=True)

    if not image.content_type or not image.content_type.startswith("image/"):
        await interaction.followup.send("❌ Please upload an image file.")
        return

    try:
        raw = await image.read()
        data_uri = f"data:{image.content_type};base64,{base64.b64encode(raw).decode('ascii')}"
        request = V2GenerationRequest(
            operation="generate",
            target_type="video",
            prompt=prompt,
            input_images=[data_uri],
        )
        await dispatch(interaction, request, "🎞️ Dispatching animation...")
    except Exception as e:
        await interaction.followup.send(f"❌ Error: {e}")


# ── /adapters ────────────────────────────────────────────────────

@tree.command(name="adapters", description="List registered V2 adapters")
async def adapters(interaction: discord.Interaction):
    await interaction.response.defer(thinking=True)

    try:
        response = await oelala.v2_adapters()
        lines = [
            f"`{a.name}` — {', '.join(a.supported_ops)} → {a.output_type} ({a.compute})"
            for a in response.adapters
        ]
        await interaction.followup.send(f"{response.count} V2 adapters:\n" + "\n".join(lines))
    except Exception as e:
        await interaction.followup.send(f"❌ Error: {e}")


# ── /credits ─────────────────────────────────────────────────────

@tree.command(name="credits", description="Check your Oelala credit balance")
async def credits(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)

    if not OELALA_API_KEY:
        await interaction.followup.send(
            "Set OELALA_API_KEY (an oelala_ API key) to use /credits. "
            "API keys currently cover only GET /api/v1/credits and GET /api/v1/health; "
            "V2 generation uses OELALA_ACCESS_TOKEN.",
            ephemeral=True,
        )
        return

    try:
        balance = await oelala.get_credits()
        embed = discord.Embed(title="💰 Credit Balance", color=0x7C3AED)
        embed.add_field(name="Available", value=f"{balance.balance:,}", inline=True)
        embed.add_field(name="Total Used", value=f"{balance.lifetime_used:,}", inline=True)
        embed.add_field(name="Total Purchased", value=f"{balance.lifetime_purchased:,}", inline=True)
        await interaction.followup.send(embed=embed, ephemeral=True)
    except Exception as e:
        await interaction.followup.send(f"❌ Error: {e}", ephemeral=True)


# ── Run ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    client.run(DISCORD_TOKEN)
