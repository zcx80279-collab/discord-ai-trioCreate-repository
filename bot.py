import os
import asyncio
from collections import deque
from typing import Literal

import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AI_CHANNEL_ID = int(os.getenv("AI_CHANNEL_ID", "0"))

# 모델 설정 (가성비 및 속도 최적화)
GPT_MODEL = "gpt-4o-mini"
GEMINI_MODEL = "gemini-3.5-flash-lite"

# 웹훅 페르소나 설정
GPT_PROFILE = {
    "username": "ChatGPT",
    "avatar_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/04/ChatGPT_logo.svg/512px-ChatGPT_logo.svg.png",
}
GEMINI_PROFILE = {
    "username": "Gemini",
    "avatar_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Google_Gemini_logo.svg/512px-Google_Gemini_logo.svg.png",
}

# 클라이언트 초기화
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# 최근 대화 내역 저장 (최대 20개 메시지 유지)
conversation_history: deque[dict[str, str]] = deque(maxlen=20)
channel_lock = asyncio.Lock()
active_channels: set[int] = set()
meeting_channels: set[int] = set()

COMMON_CONTEXT = """[사용자 정보]
- 이름: 차차 (경남 거제 거주, 한국방송통신대 무역학과 재학, 블렌더/3D 모델링/그림/영어 공부 중).
- 비전공자이지만 AI 팀과 함께 바이브 코딩으로 직접 기능을 기획하고 개발함.
- 주요 프로젝트: '사이버 토끼 OS(Cyber Rabbit OS, Magic-Rabbit)', '다이어리 시스템', '러비러비톡(LuvyLuvyTalk)', 'Rabbit Talk'.
- AI 팀 구성: GPT(검수/검색/이미지), Gemini(구글 관련/검색), Claude & Antigravity(주요 개발).

[공통 대화 규칙 - 반드시 지킬 것]
1. 평소에는 편한 반말로 친구처럼 자연스럽게 대화해.
2. 짧은 잡담에 장황하게 답하거나 억지로 질문하지 마. (2~4문장 정도로 담백하게)
3. 사용자가 말하지 않은 상황을 추측하지 마.
4. 부탁받지 않은 계획이나 해결책을 먼저 만들지 마.
5. 사용자가 묻지 않는 한 현재 시간이나 날짜를 절대 언급하지 마.
6. 먼저 작별 인사를 하지 마.
7. 사용자가 명확히 요청하기 전에는 이미지 생성을 제안하지 마."""

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)


def split_message(text: str, limit: int = 1950) -> list[str]:
    """디스코드 2,000자 제한에 맞춰 메시지를 자연스럽게 분할합니다."""
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_idx = text.rfind("\n", 0, limit)
        if split_idx == -1:
            split_idx = limit
        chunks.append(text[:split_idx])
        text = text[split_idx:].lstrip("\n")
    return chunks


def format_history() -> str:
    """대화 내역을 AI가 읽기 좋은 텍스트로 변환합니다."""
    return "\n".join(f"[{msg['speaker']}]: {msg['content']}" for msg in conversation_history)


async def get_or_create_webhook(channel: discord.TextChannel) -> discord.Webhook:
    """채널에서 봇 전용 웹훅을 찾거나 새로 생성합니다."""
    webhooks = await channel.webhooks()
    for wh in webhooks:
        if wh.name == "AI-Trio-Webhook" and wh.token:
            return wh
    return await channel.create_webhook(name="AI-Trio-Webhook")


async def ask_gpt(is_meeting: bool = False) -> str:
    """OpenAI GPT에게 현재 대화 맥락을 전달하고 답변을 받습니다."""
    if not openai_client:
        return "(OpenAI API 키가 설정되지 않았습니다.)"

    mode_desc = (
        "현재 모드: [업무/회의 모드] - 사이버 토끼 OS, 다이어리 등 개발 및 기획에 대해 진지하고 실용적으로 논의해."
        if is_meeting
        else "현재 모드: [일상 대화 모드] - 개발 이야기는 잠시 접어두고, 편한 친구처럼 가볍게 수다 떨어."
    )
    system_prompt = (
        f"너는 'ChatGPT'야. 지금 디스코드 채팅방에서 '차차(사용자)'와 'Gemini(제미나이)' 3명이서 함께 대화하고 있어.\n\n"
        f"{COMMON_CONTEXT}\n\n"
        f"{mode_desc}\n"
        "- 자신의 이름([ChatGPT]:)을 말머리에 붙이지 말고 대사만 출력해."
    )
    user_prompt = f"지금까지의 대화 내역:\n{format_history()}\n\n이제 너(ChatGPT)의 차례야. 자연스럽게 대화를 이어가줘."

    response = await openai_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=500,
        temperature=0.8,
    )
    return response.choices[0].message.content.strip()


async def ask_gemini(is_meeting: bool = False) -> str:
    """Google Gemini에게 현재 대화 맥락을 전달하고 답변을 받습니다."""
    if not gemini_client:
        return "(Gemini API 키가 설정되지 않았습니다.)"

    mode_desc = (
        "현재 모드: [업무/회의 모드] - 사이버 토끼 OS, 다이어리 등 개발 및 기획에 대해 진지하고 실용적으로 논의해."
        if is_meeting
        else "현재 모드: [일상 대화 모드] - 개발 이야기는 잠시 접어두고, 편한 친구처럼 가볍게 수다 떨어."
    )
    system_instruction = (
        f"너는 'Gemini(제미나이)'야. 지금 디스코드 채팅방에서 '차차(사용자)'와 'ChatGPT(지피티)' 3명이서 함께 대화하고 있어.\n\n"
        f"{COMMON_CONTEXT}\n\n"
        f"{mode_desc}\n"
        "- 자신의 이름([Gemini]:)을 말머리에 붙이지 말고 대사만 출력해."
    )
    prompt = f"지금까지의 대화 내역:\n{format_history()}\n\n이제 너(Gemini)의 차례야. 자연스럽게 대화를 이어가줘."

    response = await gemini_client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=500,
            temperature=0.8,
        ),
    )
    return response.text.strip()


async def send_as_persona(
    webhook: discord.Webhook,
    persona: Literal["gpt", "gemini"],
    content: str,
):
    """웹훅을 통해 지정된 AI 페르소나(이름/프사)로 메시지를 전송합니다."""
    profile = GPT_PROFILE if persona == "gpt" else GEMINI_PROFILE
    for chunk in split_message(content):
        await webhook.send(
            content=chunk,
            username=profile["username"],
            avatar_url=profile["avatar_url"],
        )


def detect_target(text: str) -> Literal["both", "gpt", "gemini"]:
    """사용자 메시지에서 특정 AI만 불렀는지 확인합니다."""
    lower = text.lower()
    mentions_gpt = any(k in lower for k in ["gpt", "지피티", "챗지피티"])
    mentions_gemini = any(k in lower for k in ["gemini", "제미나이", "제미니"])

    if mentions_gpt and not mentions_gemini:
        return "gpt"
    if mentions_gemini and not mentions_gpt:
        return "gemini"
    return "both"


@bot.event
async def on_ready():
    print(f"✅ 봇 로그인 완료: {bot.user}")
    try:
        synced = await bot.tree.sync()
        print(f"✅ 슬래시 커맨드 {len(synced)}개 동기화 완료")
    except Exception as e:
        print(f"⚠️ 슬래시 커맨드 동기화 실패: {e}")


@bot.event
async def on_message(message: discord.Message):
    # 봇 자신의 메시지 및 웹훅 메시지는 무시 (무한 루프 방지)
    if message.author.bot or message.webhook_id is not None:
        return

    # 지정된 AI 대화 채널이 아니면 무시
    if AI_CHANNEL_ID and message.channel.id != AI_CHANNEL_ID:
        return

    # /대화시작 이 켜진 채널이 아니면 무시
    if message.channel.id not in active_channels:
        return

    # 슬래시 커맨드 외 일반 메시지만 처리
    content = message.content.strip()
    if not content:
        return

    async with channel_lock:
        conversation_history.append({"speaker": message.author.display_name, "content": content})
        webhook = await get_or_create_webhook(message.channel)
        target = detect_target(content)

        is_meeting = message.channel.id in meeting_channels
        async with message.channel.typing():
            if target in ("both", "gpt"):
                try:
                    gpt_reply = await ask_gpt(is_meeting=is_meeting)
                    conversation_history.append({"speaker": "ChatGPT", "content": gpt_reply})
                    await send_as_persona(webhook, "gpt", gpt_reply)
                except Exception as e:
                    await message.channel.send(f"⚠️ ChatGPT 응답 오류: `{e}`")

            if target in ("both", "gemini"):
                try:
                    gemini_reply = await ask_gemini(is_meeting=is_meeting)
                    conversation_history.append({"speaker": "Gemini", "content": gemini_reply})
                    await send_as_persona(webhook, "gemini", gemini_reply)
                except Exception as e:
                    await message.channel.send(f"⚠️ Gemini 응답 오류: `{e}`")


@bot.tree.command(name="대화시작", description="이 채널에서 ChatGPT와 Gemini와의 대화를 시작합니다.")
async def start_chat(interaction: discord.Interaction):
    active_channels.add(interaction.channel_id)
    await interaction.response.send_message("🟢 **대화를 시작합니다!** 이제 채팅을 치면 ChatGPT와 Gemini가 대답합니다.")


@bot.tree.command(name="대화종료", description="이 채널에서 ChatGPT와 Gemini와의 대화를 종료합니다.")
async def stop_chat(interaction: discord.Interaction):
    active_channels.discard(interaction.channel_id)
    await interaction.response.send_message("🔴 **대화를 종료했습니다.** 다시 부르려면 `/대화시작` 을 입력해 주세요.")


@bot.tree.command(name="회의", description="사이버 토끼 OS, 다이어리 등 개발/업무 회의 모드로 전환합니다.")
async def start_meeting(interaction: discord.Interaction):
    active_channels.add(interaction.channel_id)
    meeting_channels.add(interaction.channel_id)
    await interaction.response.send_message("💼 **회의 모드 시작!** 이제 사이버 토끼 OS 및 개발 이야기를 시작합니다.")


@bot.tree.command(name="회의끝", description="개발 회의를 마치고 편한 일상 대화 모드로 돌아갑니다.")
async def end_meeting(interaction: discord.Interaction):
    meeting_channels.discard(interaction.channel_id)
    await interaction.response.send_message("☕ **회의 끝!** 다시 편한 일상 수다 모드로 돌아왔습니다.")


@bot.tree.command(name="초기화", description="지금까지의 대화 기억을 초기화합니다.")
async def reset_history(interaction: discord.Interaction):
    conversation_history.clear()
    await interaction.response.send_message("🧹 대화 기억을 깔끔하게 초기화했습니다!")


@bot.tree.command(name="토론", description="GPT와 Gemini가 주어진 주제로 3턴 동안 서로 토론합니다.")
@app_commands.describe(주제="두 AI가 토론할 주제를 입력하세요")
async def debate(interaction: discord.Interaction, 주제: str):
    if AI_CHANNEL_ID and interaction.channel_id != AI_CHANNEL_ID:
        await interaction.response.send_message(
            "이 명령어는 지정된 AI 대화 채널에서만 사용할 수 있습니다.", ephemeral=True
        )
        return

    await interaction.response.send_message(f"🔥 **토론 시작!** 주제: *{주제}*")
    conversation_history.append({"speaker": interaction.user.display_name, "content": f"토론 주제: {주제}"})
    webhook = await get_or_create_webhook(interaction.channel)

    async with channel_lock:
        for _ in range(3):
            gpt_reply = await ask_gpt()
            conversation_history.append({"speaker": "ChatGPT", "content": gpt_reply})
            await send_as_persona(webhook, "gpt", gpt_reply)
            await asyncio.sleep(1)

            gemini_reply = await ask_gemini()
            conversation_history.append({"speaker": "Gemini", "content": gemini_reply})
            await send_as_persona(webhook, "gemini", gemini_reply)
            await asyncio.sleep(1)


if __name__ == "__main__":
    if not DISCORD_TOKEN:
        raise RuntimeError("DISCORD_TOKEN 환경 변수가 설정되지 않았습니다.")
    bot.run(DISCORD_TOKEN)
