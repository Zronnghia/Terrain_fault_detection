import random

COAST = 32767


def calib_profile(seed: int = 0):
    rnd = random.Random(seed)
    cmds = []
    for sgn in (+1, -1):
        for lvl in (60, 90, 120, 160, 200, 255):
            cmds.append((sgn * lvl, sgn * lvl, 3000, "brake"))
        cmds.append((0, 0, 600, "brake"))
    levels = [-255, -200, -160, -120, -90, 0, 90, 120, 160, 200, 255]
    prev_l = prev_r = 0
    for _ in range(30):
        l = rnd.choice([x for x in levels if abs(x - prev_l) <= 255])
        r = rnd.choice([x for x in levels if abs(x - prev_r) <= 255])
        cmds.append((l, r, 600, "brake"))
        prev_l, prev_r = l, r
    cmds.append((0, 0, 600, "brake"))
    for _ in range(4):
        cmds.append((200, 200, 2500, "coast"))
        cmds.append((COAST, COAST, 2500, "coast"))
    return cmds


def calib_soft_profile(seed: int = 0):
    rnd = random.Random(seed)
    cmds = []
    for sgn in (+1, -1):
        for lvl in (40, 60, 80, 100, 120, 140, 160):
            cmds.append((sgn * lvl, sgn * lvl, 3000, "brake"))
        cmds.append((0, 0, 600, "brake"))
    levels = [-160, -140, -120, -100, -80, 0, 80, 100, 120, 140, 160]
    prev_l = prev_r = 0
    for _ in range(40):
        l = rnd.choice([x for x in levels if abs(x - prev_l) <= 160])
        r = rnd.choice([x for x in levels if abs(x - prev_r) <= 160])
        cmds.append((l, r, 600, "brake"))
        prev_l, prev_r = l, r
    cmds.append((0, 0, 600, "brake"))
    for _ in range(4):
        cmds.append((160, 160, 2500, "coast"))
        cmds.append((COAST, COAST, 2500, "coast"))
    return cmds


def terrain_profile(reps: int = 3):
    seq = []
    for v, ms in ((100, 3000), (160, 2500), (210, 1500)):
        seq += [(v, v, ms, "brake"), (0, 0, 300, "brake"), (-v, -v, ms, "brake"), (0, 0, 300, "brake")]
    seq += [(120, -120, 2000, "brake"), (0, 0, 300, "brake"), (-120, 120, 2000, "brake"), (0, 0, 300, "brake")]
    return seq * reps


def terrain_short_profile(reps: int = 3):
    straight = []
    for v, ms in ((75, 2000), (95, 2000), (115, 2000)):
        straight += [(v, v, ms, "brake"), (0, 0, 300, "brake"), (-v, -v, ms, "brake"), (0, 0, 300, "brake")]
    spin = [(110, -110, 2000, "brake"), (0, 0, 300, "brake"), (-110, 110, 2000, "brake"), (0, 0, 300, "brake")]
    return straight * reps + spin * 2


PROFILES = {"calib": calib_profile, "calib_soft": calib_soft_profile, "terrain": terrain_profile, "terrain_short": terrain_short_profile}


def total_ms(cmds):
    return sum(c[2] for c in cmds)
