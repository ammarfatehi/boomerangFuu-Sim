from chiraag_bot.agent import Bot
from chiraag_bot.dials import DialPilot
from chiraag_bot.guard import GuardPilot
from chiraag_bot.history import ControllerHistory
from chiraag_bot.interface import InterfacePilot
from chiraag_bot.layered import LayeredPilot
from chiraag_bot.memory import SkillMemory
from chiraag_bot.navigation import RoutePilot
from chiraag_bot.skills import Pilot
from chiraag_bot.targets import TargetPilot


class SkillsBot(Pilot):
    def __init__(self) -> None:
        super().__init__(Bot())


class HistoryBot(ControllerHistory):
    def __init__(self) -> None:
        network = Bot()
        super().__init__(network, network.interface)


class MemoryBot(SkillMemory):
    def __init__(self) -> None:
        network = Bot()
        super().__init__(network, network.interface)


class DialBot(DialPilot):
    def __init__(self) -> None:
        network = Bot()
        super().__init__(network, network.interface)


class LayeredBot(LayeredPilot):
    def __init__(self) -> None:
        super().__init__(Bot())


class RouteBot(RoutePilot):
    def __init__(self) -> None:
        super().__init__(Bot())


class GuardBot(GuardPilot):
    def __init__(self) -> None:
        super().__init__(Bot())


class TargetBot(TargetPilot):
    def __init__(self) -> None:
        super().__init__(Bot())


class InterfaceBot(InterfacePilot):
    def __init__(self) -> None:
        network = Bot()
        super().__init__(network, network.interface)
