"""Build a binary MiniLM dataset from synthetic, region-specific captions."""

import json
import random
from itertools import chain
from modules.data import DATA, audit_rows
from modules.features import Features, digest, save

OUTPUT = DATA / "embeddings.json"
SEED = 42
# Limit the influence of correlated synthetic variants. Selected against
# existing regression examples, not an independent estimate of accuracy.
MEDIA_WEIGHTS = {"projection": 0.5, "effects": 0.1, "contrast": 0.15}
# Different flame sources, presentation media and sentence patterns per split.
SETS = {
    "train": (
        [
            "a cigarette lighter held in one hand",
            "a candle wick",
            "a gas stove burner",
            "a pile of dry leaves",
            "logs in a fireplace",
            "a burning car",
            "a cutting torch",
            "a sheet of paper",
            "a waste bin",
            "a frying pan",
            "a matchstick",
            "a charcoal grill",
            "a sofa",
            "a roadside grass fire",
            "a wooden shed",
            "a ruptured gas line",
            "a pile of cardboard",
            "a fuel spill",
            "a birthday cake candle",
            "a tree trunk",
            "a kerosene lamp",
            "a warehouse roof",
            "a burning tire",
            "a small campfire",
        ],
        [
            "a smartphone screen",
            "a television screen",
            "a laptop display",
            "a tablet screen",
            "a printed poster",
            "a photograph",
            "a projected image",
            "an LED billboard",
            "a computer monitor",
            "a drawing on paper",
            "a digital fireplace display",
            "a glossy magazine illustration",
        ],
        [
            (
                "The {f} is coming from {s}, with {m} nearby.",
                "The {f} is coming from {s} shown on {m}.",
            ),
            (
                "A {f} rises from {s} in front of {m}.",
                "A {f} rises from {s} in the image on {m}.",
            ),
            (
                "The {f} burns at {s}, not on {m}.",
                "The {f} appears on {m}, depicting {s}.",
            ),
            ("There is a {f} on {s}.", "There is a {f} on {m}."),
            (
                "The {f} extends upward from {s} beside {m}.",
                "The {f} extends upward from {s} within the borders of {m}.",
            ),
            (
                "A {f} flickers above {s}, casting light on nearby surfaces.",
                "A {f} flickers above {s} in a close-up on {m}.",
            ),
            (
                "The {f} originates from {s} behind {m}.",
                "The {f} originates from {s} visible only on {m}.",
            ),
            (
                "A {f} can be seen at {s}, with smoke rising above it.",
                "A {f} and smoke can be seen on {m} showing {s}.",
            ),
            (
                "The {f} is on {s} next to a person holding a phone.",
                "The phone screen shows a {f} on {s}.",
            ),
            (
                "A {f} rises from {s}, reflected in the dark phone screen.",
                "A {f} rises from {s} displayed on the phone screen.",
            ),
            (
                "The {f} is visible around {s}.",
                "The {f} is part of a graphic of {s} on {m}.",
            ),
            ("A {f} coming from {s}.", "A {f} coming from {s} on the screen."),
        ],
    ),
    "val": (
        [
            "a fire pit",
            "a burning curtain",
            "a propane burner",
            "a pile of brush",
            "a handheld torch",
        ],
        ["a mobile phone display", "a wall projection", "a printed banner"],
        [
            ("Beside {m}, a {f} emerges from {s}.", "On {m}, a {f} emerges from {s}."),
            (
                "A {f} surrounds {s} as smoke drifts away.",
                "The picture on {m} contains {s} surrounded by a {f}.",
            ),
        ],
    ),
    "test": (
        [
            "a pocket lighter",
            "a bonfire",
            "a burning motorcycle",
            "an oil lamp",
            "a kitchen range",
            "a field of dry grass",
        ],
        [
            "a handheld phone screen",
            "a television set",
            "a photo in a book",
            "a video wall",
        ],
        [
            (
                "Just beyond {m} there is a {f} burning on {s}.",
                "The scene depicted on {m} includes a {f} burning on {s}.",
            ),
            (
                "The source of the {f} appears to be {s}.",
                "The source of the {f} appears to be {s} pictured on {m}.",
            ),
            (
                "Near {m}, {s} gives off a {f}.",
                "The {f} belongs to an image of {s} reproduced on {m}.",
            ),
        ],
    ),
}
FLAMES = [
    "flame",
    "small blue flame",
    "bright orange flame",
    "faint flame",
    "yellow flame",
    "flickering orange flame",
    "large flame",
    "blue and yellow flame",
    "dim red flame",
    "partially obscured flame",
]

# Matched observations from plausible indoor, outdoor and surveillance scenes.
# Keep entire scenario families in one partition even when wording changes.
SCENES = {
    "train": [
        (
            "A {f} comes out of a red lighter held just above the phone.",
            "The phone shows a hand holding a red lighter with a {f} coming out of it.",
        ),
        (
            "The green box marks a {f} at the tip of a lighter held next to the screen.",
            "The green box marks a {f} at the tip of a lighter in a video playing on the screen.",
        ),
        (
            "A {f} rises from a candle on the desk below the monitor.",
            "The monitor displays a candle on a desk with a {f} rising from its wick.",
        ),
        (
            "The {f} is attached to the wick of a candle standing in front of a dark television.",
            "A candle with a {f} is visible in the lower left corner of the television picture.",
        ),
        (
            "A {f} burns under a pot, with a cooking tutorial open on the tablet behind it.",
            "The {f} under the pot is part of the cooking tutorial on the tablet.",
        ),
        (
            "A hand shields a {f} on a match from the wind as another person films it.",
            "The screen of a handheld device shows a hand shielding a match with a {f}.",
        ),
        (
            "The {f} is outside the phone, on a grill that the phone camera is pointed at.",
            "The {f} is inside the camera preview on the phone, above a grill.",
        ),
        (
            "A {f} is spreading along the top of the television casing, above the picture.",
            "A {f} is visible near the top of the picture on the television.",
        ),
        (
            "A {f} rises from the damaged battery on the back of a phone.",
            "A {f} is visible in the wallpaper on the phone's lock screen.",
        ),
        (
            "Smoke and a {f} emerge from the charging port below the display.",
            "A video of a smoking charging port with a {f} is playing on the display.",
        ),
        (
            "A {f} curls up the paper at the edge of the poster.",
            "The {f} is printed along the edge of the poster.",
        ),
        (
            "The {f} is on the fabric of a shirt and the sleeve is smoking.",
            "The {f} is a design printed on the sleeve of a shirt.",
        ),
        (
            "A {f} rises above the hood of a parked truck on the road.",
            "A {f} is painted on the hood of a parked truck.",
        ),
        (
            "A {f} appears between charred logs with glowing embers underneath.",
            "An electric heater shows a looping animation of a {f} between logs.",
        ),
        (
            "The {f} is coming from wood behind the glass door of a stove.",
            "The glass front of the heater displays an imitation {f} made by LEDs.",
        ),
        (
            "A {f} is burning on a wick inside a lantern.",
            "A plastic candle has a flickering LED shaped like a {f}.",
        ),
        (
            "A {f} is coming from a burner near the stage floor.",
            "A fan blows illuminated silk strips upward to resemble a {f} on stage.",
        ),
        (
            "A {f} can be seen through a window with smoke escaping the frame.",
            "The shop window has a vinyl decal of a {f}.",
        ),
        (
            "The {f} is on a pile of debris below the roadside sign.",
            "A {f} is part of the advertisement on the roadside sign.",
        ),
        (
            "The {f} is spreading across the carpet under the projector.",
            "An image of a {f} is projected onto the carpet.",
        ),
        (
            "A {f} is visible at the tip of a torch held by the performer.",
            "The performer stands in front of a video backdrop showing a torch with a {f}.",
        ),
        (
            "The {f} comes from a barrel beside the building, partly hidden by a fence.",
            "The security monitor shows a grainy image of a barrel with a {f} beside a building.",
        ),
        (
            "A {f} rises from the box on the floor behind the laptop.",
            "The laptop shows a game in which a {f} rises from a box on the floor.",
        ),
        (
            "The {f} appears to originate from the outlet, with dark marks on the wall.",
            "The {f} is part of a diagram of an outlet in a safety manual.",
        ),
        (
            "A {f} is burning at the edge of a newspaper held over a sink.",
            "A picture of a {f} covers part of the newspaper's front page.",
        ),
        (
            "The {f} is on the cake in front of the person holding the smartphone.",
            "The {f} is visible on the screen of a smartphone held by a person, showing a birthday cake.",
        ),
        (
            "There is a {f} on the stove itself. The phone beside it is switched off.",
            "There is a {f} in the photo of the stove on the phone. The stove itself is off.",
        ),
        (
            "The {f} is on the table in front of the screen showing a fireplace.",
            "The {f} is in the fireplace video on the screen behind the table.",
        ),
        (
            "The {f} is on the lighter, not part of the video on the phone.",
            "The {f} is shown in a video of a lighter, not coming from the phone itself.",
        ),
        (
            "The {f} is coming from a lighter held by the person in the green shirt.",
            "A {f} is visible on a smartphone screen, which is displaying a video of a person lighting a lighter.",
        ),
    ],
    "val": [
        (
            "A {f} rises from a burner beside a menu board.",
            "The restaurant menu board shows a picture of a burner with a {f}.",
        ),
        (
            "The {f} is consuming the corner of a cardboard package.",
            "A {f} symbol is stamped onto a cardboard package.",
        ),
        (
            "There is a {f} at the edge of a curtain near a wall projection.",
            "A projection of a {f} falls across a curtain.",
        ),
    ],
    "test": [
        (
            "A {f} is burning on the end of a sparkler held in front of a camera.",
            "The camera's rear LCD shows a sparkler with a {f} at the end.",
        ),
        (
            "The {f} is moving through dry grass beside a cinema screen.",
            "The {f} is in a movie scene of dry grass burning at an outdoor cinema.",
        ),
        (
            "A {f} is coming from the fuel tank below the motorcycle seat.",
            "A decal in the shape of a {f} decorates the motorcycle's fuel tank.",
        ),
        (
            "A {f} rises from incense paper in a bowl on the altar.",
            "The mural behind the altar depicts a bowl with a {f} rising from it.",
        ),
        (
            "The {f} is burning on a pocket lighter held in front of a video wall.",
            "The video wall shows a close-up of a pocket lighter producing a {f}.",
        ),
    ],
}


# Fictional observations inspired by the settings documented in reports/vietnam_demo.md.
VN = {
    "train": {
        "khuong_ha": [
            "under the seat of a parked scooter",
            "between tightly parked motorbikes on the ground floor",
            "near the front wheel of a scooter behind a metal gate",
            "along a row of helmets and scooters beneath the apartments",
        ],
        "trung_kinh": [
            "beside an electric bicycle in a rental courtyard",
            "in a bicycle repair shop at the end of a narrow alley",
            "among parked bikes below an open corridor",
            "behind the gate of a boarding house at night",
        ],
        "doc_lap": [
            "at a ground-floor apartment entrance after dark",
            "under an awning below a block of flats",
            "behind a barred window on the lowest floor",
            "around a doorway beneath balconies at night",
        ],
        "binh_phu": [
            "inside a furniture workshop",
            "above stacks of timber under a metal roof",
            "behind a partially open workshop shutter",
            "along the edge of a woodworking shed",
        ],
    },
    "val": {
        "shop": [
            "inside a fabric shop below a family home",
            "above rolls of cloth in a storefront",
        ]
    },
    "test": {
        "market": [
            "under the tarpaulin of a night market stall",
            "among plastic crates in a covered market",
            "along the roof of a row of street stalls",
        ]
    },
}

# The physical phone is deliberately present on both sides of many pairs.
LIGHTER = {
    "train": [
        (
            "The {f} inside the green rectangle is on the {l}, which is being held in front of a smartphone by a person in the foreground.",
            "The {f} inside the green rectangle is on the {l}, which is being held by a person shown in a video on the smartphone screen.",
        ),
        (
            "The {f} is coming from the {l} held up close to the camera, with a mobile phone in the background.",
            "The {f} is coming from the {l} in a close-up being shown on the display of a mobile phone.",
        ),
        (
            "A person in the foreground holds the {l} with a {f} above it while the phone behind them records the scene.",
            "A person holds up a phone that displays an image of the {l} with a {f} above it.",
        ),
        (
            "The {f} is the lit tip of the {l} protruding past the side of the phone.",
            "The {f} is the lit tip of the {l} depicted within the borders of the mobile device display.",
        ),
        (
            "The {f} is attached to the {l} held in front of a smartphone with a black screen.",
            "A {f} is attached to the {l} seen in a video displayed on a smartphone with a black frame.",
        ),
        (
            "The {l} in the person's hand has a {f}, and a phone is visible farther back on the table.",
            "The {l} in the person's hand has a {f}, and this is a scene displayed on the phone they are holding.",
        ),
        (
            "The {f} is on the {l} in the foreground, separate from the phone and its display in the background.",
            "The {f} is on the {l} in the foreground of the video on the phone display.",
        ),
        (
            "A {f} appears at the top of the {l} close to the person's face, next to the phone.",
            "A {f} appears at the top of the {l} in a picture on a handheld device close to the person's face.",
        ),
        (
            "A {f} from the {l} is in front of a video playing on the display behind it.",
            "A {f} from the {l} is part of a video playing on the display of the device.",
        ),
        (
            "The {f} burns just above the {l} in the space between a hand and a cell phone.",
            "The {f} burns just above the {l} in an image on a cell phone.",
        ),
        (
            "A {f} comes from the metal tip of the {l} held between two fingers.",
            "A smartphone screen shows two fingers holding the {l} with a {f} at its tip.",
        ),
        (
            "The {f} is on the {l} in the left hand, beside the phone in the right hand.",
            "The {f} is on the {l} in a clip playing on the phone in the right hand.",
        ),
        (
            "The {f} extends above the top edge of the phone from the {l} behind it.",
            "The {f} on the {l} is visible near the top edge of the phone screen in a video.",
        ),
        (
            "The green rectangle encloses a {f} on the {l} in front of the phone.",
            "The green rectangle encloses a {f} on the {l} displayed on the phone.",
        ),
        (
            "A {f} rises from the {l} to the left of the screen.",
            "A {f} rises from the {l} on the left side of the smartphone display.",
        ),
        (
            "The {f} is at the nozzle of the {l}, illuminating the thumb below.",
            "The {f} is at the nozzle of the {l} in a paused video on a mobile phone.",
        ),
        (
            "The {l} produces a {f} just outside the screen, next to the bezel.",
            "The {l} produces a {f} in the footage inside the phone bezel.",
        ),
        (
            "A {f} is burning on the {l} held against a plain wall.",
            "A full-screen recording shows a {f} burning on the {l} against a plain wall.",
        ),
        (
            "The {f} comes from the {l} beside a phone playing a different video.",
            "The {f} comes from the {l} in the video playing on the phone beside an unlit lighter.",
        ),
        (
            "The {f} is attached to the {l} in front of a phone showing the same scene.",
            "The {f} is the image of the {l} in the phone's live camera preview.",
        ),
        (
            "A {f} is visible on the {l} while a second person records it with a smartphone.",
            "A {f} is visible on the {l} held by a person in a smartphone recording on the display.",
        ),
        (
            "The {f} sits above the {l} held near a phone with its screen off.",
            "The {f} sits above the {l} shown on a phone held horizontally.",
        ),
        (
            "A hand is holding the {l} with a {f} in the foreground. A phone is lying on the table.",
            "A hand is holding the {l} with a {f}. Both the hand and the lighter appear on the screen.",
        ),
        (
            "The {f} is coming from the {l} itself, not from the nearby smartphone screen.",
            "The {f} appears on the screen of a smartphone displaying the {l}, not in the room.",
        ),
        (
            "The {f} is directly over the {l} in the person's hand.",
            "The {f} is directly over the {l} in the person's hand, as seen on the phone's screen.",
        ),
        (
            "A {f} from the {l} lights up the fingers in front of the camera.",
            "A {f} from the {l} fills most of the phone display, with only a thin black border visible.",
        ),
    ],
    "val": [
        (
            "The {f} flickers on the {l} beyond the right edge of a handset.",
            "A handset displays a close-up of the {l} with a {f} near the right edge.",
        ),
        (
            "The {f} is on the {l} held below a dark phone.",
            "The phone is replaying footage of the {l} with a {f} near the bottom of the picture.",
        ),
    ],
    "test": [
        (
            "The {l} is lit, with a {f} between the camera and the phone.",
            "The phone held towards the camera is showing the {l} lit with a {f}.",
        ),
        (
            "A {f} emerges from the {l} beside the person filming with a mobile.",
            "The mobile's display contains a vertical video of a {f} emerging from the {l}.",
        ),
        (
            "A {f} burns on the {l} a few inches in front of a playback screen.",
            "The playback screen contains the entire image of the {l} and its {f}.",
        ),
        (
            "The {f} is just above the {l} held over the desk.",
            "The {f} is just above the {l} held over the desk in a video on the handset.",
        ),
    ],
}


def focus_pairs():
    rng = random.Random(SEED)
    for split, families in VN.items():
        for family, locations in families.items():
            for loc in locations:
                for flame in (
                    "orange flame",
                    "small flame",
                    "bright flame",
                    "partially obscured flame",
                ):
                    base = f"a {flame} {loc}"
                    for real, fake in [
                        (
                            f"There is {base}, with smoke drifting upwards.",
                            f"The phone is showing news footage of {base}, with smoke drifting upwards.",
                        ),
                        (
                            f"Through the smoke I can see {base}.",
                            f"The security monitor shows {base}.",
                        ),
                        (
                            f"A bystander is filming {base} with a phone.",
                            f"A bystander is showing a recording of {base} on a phone.",
                        ),
                    ][: 3 if split == "train" else 0]:
                        yield split, "vn", family, (real, fake)
                    if split == "val":
                        yield (
                            split,
                            "vn",
                            family,
                            (
                                f"Smoke billows from {base}.",
                                f"A tablet shows smoke billowing from {base}.",
                            ),
                        )
                    if split == "test":
                        yield (
                            split,
                            "vn",
                            family,
                            (
                                f"Beyond the crowd there is {base}.",
                                f"A news broadcast on a mobile screen shows {base}.",
                            ),
                        )
    for split, pairs in LIGHTER.items():
        for i, pair in enumerate(pairs):
            for lighter in (
                "lighter",
                "red cigarette lighter",
                "yellow disposable lighter",
                "small gas lighter",
                "silver lighter",
                "blue plastic lighter",
            ):
                # Draw all three to preserve the existing validation/test sequence.
                variants = rng.sample(
                    [
                        "tiny flame",
                        "flame",
                        "yellow flame",
                        "blue flame",
                        "small bright flame",
                        "orange flame",
                    ],
                    3,
                )
                for flame in variants[:1] if split == "train" else variants:
                    yield (
                        split,
                        "lighter",
                        str(i),
                        tuple(p.format(l=lighter, f=flame) for p in pair),
                    )


# Each pair contrasts combustion with a depiction at a similar location.
# Templates and sites for the additional evaluation are held out together.
MEDIA_PAIRS = {
    "projection": {
        "train": [
            (
                "A {f} is spreading across the wooden stage floor.",
                "A projection of a {f} moves across the wooden stage floor.",
            ),
            (
                "A {f} comes from a lantern by the tent.",
                "The shadow tent is lit by a projected image of a {f}.",
            ),
            (
                "A {f} is consuming the lower edge of a cinema screen.",
                "A movie projector casts a {f} onto a cinema screen.",
            ),
            (
                "A {f} rises from a fire pit beside the fountain.",
                "A laser projection creates a {f} on the fountain spray.",
            ),
            (
                "A {f} bursts from an upstairs window.",
                "Projection mapping makes a {f} appear in an upstairs window.",
            ),
            (
                "A {f} is burning through the paper backdrop.",
                "A projected {f} covers the paper backdrop.",
            ),
            (
                "A {f} rises from a pile of logs in a cabin.",
                "A wall projection shows logs with a {f} above them.",
            ),
            (
                "A {f} is visible on a burning wooden door.",
                "A projected animation of a {f} plays over a wooden door.",
            ),
            (
                "A {f} comes from the power cable beside the projector.",
                "A beam from a projector produces a {f} on a translucent panel.",
            ),
            (
                "A {f} is burning on a boat by the pier.",
                "A projection of a {f} shimmers on mist above the pier.",
            ),
        ],
        "val": [
            (
                "A {f} climbs the side of a festival float.",
                "A light projection of a {f} moves across a festival float.",
            )
        ],
        "test": [
            (
                "A {f} from a ruptured pipe illuminates the tunnel.",
                "A projected scene of a {f} lights up the tunnel lining.",
            ),
            (
                "A {f} is spreading through the canopy of a tree.",
                "An outdoor projector paints a {f} across the canopy of a tree.",
            ),
        ],
    },
    "effects": {
        "train": [
            (
                "A {f} rises from the wick of a tea light.",
                "An LED tea light mimics a {f} with a moving plastic tip.",
            ),
            (
                "A {f} appears between pieces of glowing charcoal.",
                "A rotating reflector creates a {f} above imitation coals.",
            ),
            (
                "A {f} is burning at the mouth of a fuel nozzle.",
                "A fan blows colored silk upward to simulate a {f}.",
            ),
            (
                "A {f} rises from the torch in the parade.",
                "A hologram of a {f} hovers above the parade float.",
            ),
            (
                "A {f} is burning on the performer’s sleeve.",
                "A dancing ribbon of fabric imitates a {f} on the costume.",
            ),
            (
                "A {f} is burning in the grate behind a mesh guard.",
                "Flickering LED lights create the illusion of a {f} in the grate.",
            ),
            (
                "A {f} is rising from the fire bowl in the lobby.",
                "Orange light on water vapor creates a simulated {f} in the lobby.",
            ),
            (
                "A {f} emerges from the burner in a glass tube.",
                "A glowing neon tube is shaped like a {f}.",
            ),
            (
                "A {f} rises from the stunt car engine.",
                "A composited visual effect adds a {f} to the car engine.",
            ),
            (
                "A {f} is visible at the gas jets along the stage.",
                "A row of lamps produces a flickering imitation of a {f} along the stage.",
            ),
            (
                "A {f} rises from the magician’s palm.",
                "A holographic image of a {f} floats over an open palm.",
            ),
            (
                "A {f} is spreading along the wiring inside a light fixture.",
                "A programmed light fixture simulates a {f} with pulsing bulbs.",
            ),
        ],
        "val": [
            (
                "A {f} burns in a metal cauldron.",
                "Illuminated fog in a cauldron resembles a {f}.",
            )
        ],
        "test": [
            (
                "A {f} comes from the wick of a floating lantern.",
                "A battery-powered bulb in a floating lantern mimics a {f}.",
            ),
            (
                "A {f} curls around a pile of driftwood.",
                "A spinning LED display creates a floating image of a {f} over driftwood.",
            ),
        ],
    },
}


# Include a physical flame beside the equipment to avoid treating the mere
# presence of a display, projector or light as evidence of a simulated flame.
NEARBY_MEDIA = [
    ("a candle", "a projector", "a projection on the ceiling"),
    ("a lantern", "a light installation", "a holographic installation"),
    ("a match", "a stage lamp", "a stage projection"),
    ("a burner", "a tablet", "an animation on the tablet"),
    ("a campfire", "a camera", "a simulated campfire in a camera preview"),
    ("a gas torch", "a monitor", "a digital effect on the monitor"),
    ("a lighter", "a recording device", "a projected recording"),
    ("a stove", "a television", "a special effect in a television show"),
    ("a wax candle", "an LED sign", "an LED animation"),
    ("a fire pit", "a spotlight", "a laser show"),
    ("a lantern wick", "a picture frame", "a moving holographic picture"),
    ("a log", "a glass panel", "a projection reflected in glass"),
]


def media_pairs():
    for i, (source, nearby, effect) in enumerate(NEARBY_MEDIA):
        for flame in (
            "flame",
            "bright flame",
            "small flame",
            "blue flame",
            "yellow flame",
            "orange flame",
        ):
            yield (
                "train",
                "contrast",
                str(i),
                (
                    f"A {flame} is visible on {source} in the foreground with {nearby} in the background.",
                    f"A {flame} appears on {source} in {effect}.",
                ),
            )

            yield (
                "train",
                "contrast",
                str(i),
                (
                    f"The {flame} comes from {source}, with someone filming nearby.",
                    f"Colored lights and fabric imitate a {flame} coming from {source}.",
                ),
            )
    for topic, splits in MEDIA_PAIRS.items():
        for split, pairs in splits.items():
            for index, pair in enumerate(pairs):
                for flame in (
                    "flame",
                    "bright flame",
                    "small flame",
                    "yellow flame",
                    "flickering flame",
                    "red flame",
                ):
                    yield (
                        split,
                        topic,
                        str(index),
                        tuple(t.format(f=flame) for t in pair),
                    )


def samples():
    seen = set()
    for row in general_samples():
        seen.add(row["caption"])
        yield row

    for split, topic, family, pair in chain(focus_pairs(), media_pairs()):
        if any(t in seen for t in pair):
            continue
        seen.update(pair)
        for label, text in zip(("REAL", "FAKE"), pair):
            key = digest(text.encode())
            yield dict(
                sample_id=key[:16],
                sha256=key,
                source_group=f"{topic}-{split}-{family}",
                split=split,
                label=label,
                caption=text,
                provenance="synthetic caption",
                template=topic,
                **(
                    {"weight": MEDIA_WEIGHTS[topic]}
                    if split == "train" and topic in MEDIA_WEIGHTS
                    else {}
                ),
            )


def general_samples():
    rng = random.Random(SEED)
    seen = set()
    for split, (sources, media, patterns) in SETS.items():
        for index, pair in enumerate(SCENES[split]):
            for flame in rng.sample(FLAMES, 6):
                for label, pattern in zip(("REAL", "FAKE"), pair):
                    text = pattern.format(f=flame)
                    assert text not in seen
                    seen.add(text)
                    key = digest(text.encode())
                    yield dict(
                        sample_id=key[:16],
                        sha256=key,
                        source_group=f"{split}-scene-{index}",
                        split=split,
                        label=label,
                        caption=text,
                        provenance="synthetic caption",
                        template="scene",
                    )
        for i, source in enumerate(sources):
            for j, pair in enumerate(patterns):
                for medium in rng.sample(media, min(4, len(media))):
                    if (
                        j in (0, 1, 2, 4, 6)
                        and split == "train"
                        and i in (5, 9, 12, 13, 14, 15, 17, 21, 22)
                    ):
                        continue
                    values = dict(f=rng.choice(FLAMES), s=source, m=medium)
                    texts = [pattern.format(**values) for pattern in pair]
                    if any(t in seen for t in texts):
                        continue
                    seen.update(texts)
                    for label, text in zip(("REAL", "FAKE"), texts):
                        key = digest(text.encode())
                        yield dict(
                            sample_id=key[:16],
                            sha256=key,
                            source_group=f"{split}-{i}",
                            split=split,
                            label=label,
                            caption=text,
                            provenance="synthetic caption",
                            template=j,
                        )


def main():
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows, stats = audit_rows(list(samples()))
    print(stats, flush=True)
    f = Features("cpu", visual=False)
    f.encoder_config()
    for i in range(0, len(rows), 64):
        batch = rows[i : i + 64]
        for r, v in zip(
            batch, f.encode_batch([r["caption"] for r in batch]), strict=True
        ):
            r["vector"] = v
    metadata = [
        {k: v for k, v in r.items() if k not in ("caption", "vector")} for r in rows
    ]
    config = dict(
        limit=0,
        encoder=f.text,
        visual=None,
        seed=SEED,
        kind="synthetic_regions",
        selection=digest(json.dumps(metadata, sort_keys=True).encode()),
    )
    save(OUTPUT, dict(config=config, rows=rows))
    print(OUTPUT, len(rows))


if __name__ == "__main__":
    main()
