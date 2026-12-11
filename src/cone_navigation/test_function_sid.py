from cone_navigation.actuation import ActuatorMapper
from cone_navigation.config import load_config
import inspect
print("Imported module:", inspect.getfile(ActuatorMapper))
print("Method signature:", inspect.signature(ActuatorMapper.to_command))
cfg = load_config("configs/default.yaml")

mapper = ActuatorMapper(
    cfg["actuation"],
    cfg["vehicle"]
)

# Forward acceleration
forward = mapper.to_command(
    accel=0.5,
    delta=0.0,
    v_now=1.0,
    v_next=1.05,
    reverse=False
)

# Reverse acceleration
mapper.reset()

backward = mapper.to_command(
    accel=-0.5,
    delta=0.0,
    v_now=-0.5,
    v_next=-0.55,
    reverse=True
)

# Reverse deceleration
mapper.reset()

reverse_brake = mapper.to_command(
    accel=0.5,
    delta=0.0,
    v_now=-0.5,
    v_next=-0.45,
    reverse=True
)

print("Forward:", forward)
print("Reverse:", backward)
print("Reverse braking:", reverse_brake)