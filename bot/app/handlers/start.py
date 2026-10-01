"""Handler for the Telegram start command."""

from aiogram import Router
from aiogram.filters import CommandStart
from aiogram.types import Message

router = Router()


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    """Welcome a user and explain how to ask for a recommendation."""
    await message.answer(
        "Привет! Я помогу выбрать фильм. Напишите, что вам хочется посмотреть: "
        "жанр, настроение, любимый фильм или ограничения по длительности."
    )
