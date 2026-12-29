from dataclasses import dataclass

@dataclass (frozen=True)
class Swimmer:
    number: int
    sex: str
    age: int
    freestyle: float | None
    back: float | None
    breast: float | None       
    fly: float | None

    def get_time(self, stroke: str) -> float | None:
        if stroke == 'freestyle':
            return self.freestyle
        elif stroke == 'back':
            return self.back
        elif stroke == 'breast':
            return self.breast
        elif stroke == 'fly':
            return self.fly
        else:
            raise ValueError(f"Invalid stroke: {stroke}")

    get_number = lambda self: self.number

    get_sex = lambda self: self.sex