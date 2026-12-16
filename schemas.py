

from dataclasses import asdict, dataclass, field



# Scenario specs
@dataclass
class ObjSpec:
    name: str
    shape: str = "box"      # "box" | "cylinder"
    color: str = "red"
    size: float = 0.02
    mass: float = 0.05
    friction: float = 1.5


@dataclass
class Scenario:
    name: str
    target: ObjSpec
    distractors: list = field(default_factory=list)
    goal_color: str = "green"
    table_friction: float = 1.0
    swap_sides: bool = False    # object starts in the goal's usual region and the goal goes in the object's

    @property
    def instruction(self):
        t = self.target
        return f"put the {t.color} {'cube' if t.shape == 'box' else 'cylinder'} on the {self.goal_color} pad"


