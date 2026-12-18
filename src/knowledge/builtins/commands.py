import asyncio
from collections.abc import Awaitable, Callable
from types import ModuleType
from typing import Any

from arclet.alconna import Alconna, Arparma
from nonebot import get_driver, logger
from nonebot.adapters import Bot, Event
from nonebot.matcher import current_bot, current_event
from nonebot.permission import SUPERUSER
from nonebot_plugin_alconna import on_alconna
from nonebot_plugin_waiter import prompt
from pydantic import TypeAdapter, ValidationError

from ..errors import InvalidOperationError, KnowledgeError
from ..i18n import Lang

messages = Lang.nbp_knowledge.command
_response = TypeAdapter(Any)


def invalid() -> InvalidOperationError:
    return InvalidOperationError(messages.invalid())


_pending: set[tuple[Bot, str, str]] = set()


async def confirm(target: str, read: Callable[[], Awaitable[Any]]) -> None:
    before = await read()
    if before is None:
        raise invalid()
    origin = current_event.get()
    key = current_bot.get(), origin.get_session_id(), origin.get_user_id()
    if key in _pending:
        raise InvalidOperationError(messages.busy())

    async def same_sender(bot: Bot, event: Event) -> bool:
        return (bot, event.get_session_id(), event.get_user_id()) == key

    _pending.add(key)
    try:
        reply = await prompt(messages.confirm(target=target), timeout=30, rule=same_sender)
    finally:
        _pending.remove(key)
    if str(reply).strip() != "YES" or before != await read():
        raise InvalidOperationError(messages.cancelled())


def register(modules: list[ModuleType]) -> None:
    routes = {cmd.name: module for module in modules for cmd in module.commands}
    command = Alconna("kb", *(cmd for module in modules for cmd in module.commands))
    matcher = on_alconna(command, use_cmd_start=True, permission=SUPERUSER, block=True, auto_send_output=False)

    @matcher.handle()
    async def handle(result: Arparma) -> None:
        try:
            if len(result.subcommands) != 1:
                raise invalid()
            name, branch = next(iter(result.subcommands.items()))
            if len(branch.subcommands) > 1:
                raise invalid()
            action = next(iter(branch.subcommands), "")
            value = await routes[name].execute(name, action, **result.all_matched_args)
            if value is None:
                message = messages.done()
            elif isinstance(value, str):
                message = value
            else:
                message = _response.dump_json(value).decode()
        except KnowledgeError as exc:
            message = str(exc)
        except (ValidationError, FileNotFoundError):
            message = messages.invalid()
        except Exception:
            logger.exception(messages.failure(name="kb"))
            message = messages.failed()
        await matcher.finish(message)


def schedule(name: str, interval: int, run: Callable[[], Awaitable[Any]]) -> None:
    if not interval:
        return
    driver = get_driver()
    stop = asyncio.Event()
    finished = asyncio.Event()

    async def loop() -> None:
        try:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), interval)
                except asyncio.TimeoutError:
                    try:
                        await run()
                    except Exception:
                        logger.exception(messages.failure(name=name))
        finally:
            finished.set()

    @driver.on_startup
    async def start() -> None:
        stop.clear()
        finished.clear()
        driver.task_group.start_soon(loop)

    @driver.on_shutdown
    async def shutdown() -> None:
        stop.set()
        await finished.wait()
