"""Single-stream inference. Each call receives only a single input frame."""
from . import filter as model, returning


class Tracker:
    def __init__(self, surface, start, stride, preference):
        self.grid = model.Plane(surface, start, stride, 'blended')
        self.screen = model.Display()
        self.bridge = returning.Bridge(preference)

    def tick(self, control, age, heading, velocity, turn, rise, gps, mag, power, radio):
        wifi, weight = radio
        if (age > 0. and (wifi.any() or weight.any())) or age < 0. or age != age:
            raise ValueError('Masked observations must be empty')
        f = control[2]
        points, support, step = self.grid.tick(f,heading,velocity,turn,rise,gps,mag,power,
                                               wifi,weight,control)
        single = self.screen.tick(points[0],step,f)
        raw,smooth = self.bridge.tick(control,single,age,support,power,rise)
        return smooth,points,support
