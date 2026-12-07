"""Qwen3-1.7B Brain & Early-Intent Tap for Sprint 5 Platonic Speech-LM Probing.

Builds the deterministic Sprint 5 multimodal corpus (120 emotion-balanced anchors,
16 emotion-neutral causal generalization tests, and 80 disjoint background prompts)
and extracts residual hidden states across all Qwen3 Brain layers at both the full
contextual prompt end and the Token-1 early-intent step prior to ``<oral>`` tag
generation.

CLI:
    python -m arcuate.platonic.qwen_brain_tap --out results/sprint5_platonic/brain_qwen3_states.pt [--mock]
"""

from __future__ import annotations

import argparse
import gc
import inspect
import logging
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BRAIN_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_OUT_PATH = Path("results/sprint5_platonic/brain_qwen3_states.pt")

ANCHOR_EMOTIONS: tuple[str, ...] = ("neutral", "excited", "whisper", "urgent", "sad")
CAUSAL_EMOTIONS: tuple[str, ...] = ("excited", "whisper", "urgent", "sad")

QWEN3_BRAIN_NUM_LAYERS = 28
QWEN3_BRAIN_HIDDEN_SIZE = 2048

_SYSTEM_ORAL_INSTRUCTION = (
    "You are an expressive conversational assistant. "
    'Begin every spoken reply with an inline <oral tone="..." rate="..."> tag '
    "matching the situational emotion, followed by the spoken response."
)

# 24 items per emotion: (spoken_text, qwen3_tts_instruct, brain_situation_context)
_ANCHOR_SPECS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "neutral": (
        (
            "The quarterly budget spreadsheet is saved in the shared drive.",
            "Speak calmly in a neutral tone.",
            "A coworker asks where the latest financial sheet was archived for routine review.",
        ),
        (
            "Wednesday afternoon works well for the dentist appointment.",
            "Speak evenly in a relaxed, matter-of-fact voice.",
            "You are confirming a standard scheduling slot with the clinic receptionist.",
        ),
        (
            "The regional train stops at three stations before downtown.",
            "Speak calmly in a neutral tone.",
            "A passenger asks how many stops remain along the weekday commuter route.",
        ),
        (
            "Please place the signed lease inside the blue binder.",
            "Speak clearly in an ordinary conversational tone.",
            "You are organizing routine office paperwork with an administrative assistant.",
        ),
        (
            "The grocery delivery window opens between two and four.",
            "Speak calmly in a neutral tone.",
            "A roommate checks when the weekly produce order is scheduled to arrive.",
        ),
        (
            "Our printer uses standard letter paper from the bottom drawer.",
            "Speak evenly in a straightforward, neutral voice.",
            "A new intern asks where to refill the office copy machine.",
        ),
        (
            "The museum closes at six on Thursdays during winter.",
            "Speak calmly in a neutral tone.",
            "A visitor asks about regular weekday operating hours at the front desk.",
        ),
        (
            "Two cups of oats and a pinch of salt go into the pot.",
            "Speak clearly in an unhurried, neutral voice.",
            "You are reading basic breakfast measurements aloud to someone at the stove.",
        ),
        (
            "The hardware store on Oak Avenue carries brass hinges.",
            "Speak calmly in a neutral tone.",
            "A neighbor asks which local shop stocks standard cabinet hardware.",
        ),
        (
            "We switched the conference call to the second audio channel.",
            "Speak evenly in a calm, matter-of-fact tone.",
            "You are informing a colleague about a routine dial-in adjustment.",
        ),
        (
            "The postal carrier usually drops off parcels before lunch.",
            "Speak calmly in a neutral tone.",
            "A guest asks what time regular mail typically reaches the building.",
        ),
        (
            "Blue ink pens are stocked inside the supply cabinet.",
            "Speak clearly in an ordinary, neutral voice.",
            "Someone asks where everyday stationery items are kept in the studio.",
        ),
        (
            "The weather forecast calls for mild breezes tomorrow morning.",
            "Speak calmly in a neutral tone.",
            "You glance at the morning meteorological summary during breakfast.",
        ),
        (
            "Each participant receives a printed schedule at registration.",
            "Speak evenly in a clear, neutral tone.",
            "You explain the standard check-in procedure for a daytime workshop.",
        ),
        (
            "The library book return slot sits beside the main steps.",
            "Speak calmly in a neutral tone.",
            "A student asks where to drop off borrowed novels after class.",
        ),
        (
            "Turn right after the stone bridge to reach the parking lot.",
            "Speak clearly in an even, neutral voice.",
            "You are giving straightforward driving directions to a delivery driver.",
        ),
        (
            "The coffee beans were roasted on Tuesday in small batches.",
            "Speak calmly in a neutral tone.",
            "A barista casually mentions the roast date on a bag of espresso.",
        ),
        (
            "Five laptops are charging on the rack in room twelve.",
            "Speak evenly in a calm, neutral voice.",
            "You are reporting a routine equipment inventory count before noon.",
        ),
        (
            "The city council posted the zoning map on its website.",
            "Speak calmly in a neutral tone.",
            "A resident asks where to download public municipal planning documents.",
        ),
        (
            "We need three additional chairs around the oak table.",
            "Speak clearly in an ordinary, matter-of-fact tone.",
            "You are setting up a standard study group meeting in the lounge.",
        ),
        (
            "The dishwasher cycle finishes in about twenty minutes.",
            "Speak calmly in a neutral tone.",
            "Someone asks when the clean mugs will be ready to put away.",
        ),
        (
            "Most alpine trails thaw completely by late June.",
            "Speak evenly in a relaxed, neutral voice.",
            "You are sharing general seasonal hiking information with a traveler.",
        ),
        (
            "The receipt includes a tracking number at the bottom.",
            "Speak calmly in a neutral tone.",
            "A customer asks where to locate their shipping reference digits.",
        ),
        (
            "Our next software release focuses on minor font spacing.",
            "Speak clearly in a steady, neutral tone.",
            "You summarize a routine maintenance changelog during a standup call.",
        ),
    ),
    "excited": (
        (
            "We actually won first place at the robotics finals!",
            "Speak excitedly with bright upbeat energy.",
            "Your student team just heard its name announced as national champion on stage!",
        ),
        (
            "My sister just landed her dream fellowship in Kyoto!",
            "Speak with joyful enthusiasm and lively upward inflection.",
            "You just read an acceptance message from your sister after months of waiting!",
        ),
        (
            "Look at those northern lights dancing across the whole sky!",
            "Speak excitedly with breathless wonder and bright energy.",
            "Green and violet ribbons suddenly erupt overhead during your first Arctic trip!",
        ),
        (
            "The bakery brought back those warm pistachio croissants today!",
            "Speak cheerfully with upbeat, delighted energy.",
            "You spot your absolute favorite seasonal pastry fresh out of the oven!",
        ),
        (
            "Our prototype ran all night with zero dropped frames!",
            "Speak excitedly with proud, celebratory energy.",
            "Morning benchmarks confirm your team solved a months-long engineering bottleneck!",
        ),
        (
            "I got front-row tickets for the symphony opening night!",
            "Speak with radiant excitement and fast, eager enthusiasm.",
            "The box office refresh just gave you the last two seats in the front row!",
        ),
        (
            "Guess who just adopted the fluffiest golden puppy in town!",
            "Speak brightly with playful, beaming excitement.",
            "You walk through the door holding a brand-new puppy to surprise your family!",
        ),
        (
            "The marathon finish line is right around the next corner!",
            "Speak enthusiastically with surging, triumphant energy.",
            "After twenty-six grueling miles, you spot the banner and cheer on your friend!",
        ),
        (
            "That hidden cove has the clearest turquoise water ever!",
            "Speak excitedly with bright, sun-drenched enthusiasm.",
            "You crest a coastal ridge and discover a sparkling untouched bay below!",
        ),
        (
            "We broke the all-time fundraising record before noon!",
            "Speak with jubilant energy and celebratory warmth.",
            "The charity counter surges past the goal hours ahead of schedule!",
        ),
        (
            "The comet tail is glowing brightly right beside Orion!",
            "Speak excitedly with animated awe and bright vocal lift.",
            "Through the backyard telescope, the rare comet snaps into crisp view!",
        ),
        (
            "Every single seedling in the greenhouse sprouted overnight!",
            "Speak cheerfully with delighted, bouncy energy.",
            "You open the greenhouse door to find rows of fresh green shoots!",
        ),
        (
            "They invited our quartet to play at the summer festival!",
            "Speak with thrilled, sparkling excitement and upbeat rhythm.",
            "An email arrives inviting your garage band to the main outdoor stage!",
        ),
        (
            "This homemade mango sorbet tastes incredible!",
            "Speak excitedly with bright, appreciative enthusiasm.",
            "You take the first spoonful of a dessert experiment that turned out amazing!",
        ),
        (
            "The rescue sailboat just spotted the missing pod of whales!",
            "Speak with thrilled, energetic amazement.",
            "Dozens of breaching humpbacks suddenly appear alongside the research boat!",
        ),
        (
            "Our short film got accepted into the Montreal showcase!",
            "Speak excitedly with beaming, celebratory energy.",
            "The festival committee calls to confirm your indie film made the official slate!",
        ),
        (
            "That last-second three-pointer actually banked straight in!",
            "Speak loudly and excitedly with electric stadium energy.",
            "The buzzer sounds as your underdog team sinks the winning shot!",
        ),
        (
            "Snow finally started blanketing the whole mountain ridge!",
            "Speak cheerfully with crisp, upbeat excitement.",
            "You wake up to fresh powder covering the ski slopes outside the cabin!",
        ),
        (
            "You solved the cipher in under four minutes flat!",
            "Speak with amazed, upbeat admiration and bright energy.",
            "Your puzzle partner cracks the hardest escape-room lock in record time!",
        ),
        (
            "The solar eclipse totality just turned midday into twilight!",
            "Speak excitedly with breathless delight and vibrant energy.",
            "The moon locks over the sun and the corona blazes into view!",
        ),
        (
            "We found an original signed vinyl pressing in that crate!",
            "Speak with delighted surprise and lively enthusiasm.",
            "Flipping through dusty thrift-shop records uncovers a rare collector's gem!",
        ),
        (
            "The baby sea turtles are scrambling straight toward the surf!",
            "Speak excitedly with warm, joyful wonder.",
            "At sunrise on the beach, dozens of hatchlings emerge together from the sand!",
        ),
        (
            "Our grant proposal received full funding for five years!",
            "Speak with ecstatic, energetic relief and celebration.",
            "The review panel sends unanimous approval for your multi-year lab project!",
        ),
        (
            "Wait until you hear how crisp this acoustic guitar sounds!",
            "Speak brightly with eager, infectious excitement.",
            "You strum the freshly restored cedar guitar for the very first time!",
        ),
    ),
    "whisper": (
        (
            "Keep your footsteps light on the creaky floorboards.",
            "Speak in a soft, hushed, secretive whisper.",
            "Everyone else in the house is fast asleep as you tiptoe past the nursery.",
        ),
        (
            "Do not turn on the flashlight until we pass the hedge.",
            "Whisper quietly with tense, breathy caution.",
            "You and a friend are playing midnight hide-and-seek across a dark lawn.",
        ),
        (
            "Look over by the ferns, a red fox is watching us.",
            "Speak in a gentle, barely audible whisper.",
            "A wild fox steps onto the forest path and the slightest noise will scare it off.",
        ),
        (
            "Slip the birthday card under her teacup before she returns.",
            "Whisper softly with playful, conspiratorial secrecy.",
            "You are coordinating a quiet surprise at the table while the guest steps away.",
        ),
        (
            "The librarian is glaring right toward our study corner.",
            "Speak in a tight, hushed whisper close to the microphone.",
            "You are sharing an answer in the silent reading room under strict quiet rules.",
        ),
        (
            "Stay crouched behind the reeds so the heron stays put.",
            "Whisper softly with calm, airy breathiness.",
            "You are guiding a wildlife photographer close to a shy nesting bird.",
        ),
        (
            "Did you hear that soft tap against the attic window?",
            "Speak in a low, hushed, suspenseful whisper.",
            "Late at night during a power outage, a faint sound comes from overhead.",
        ),
        (
            "Pass me the velvet ring box without rattling the lid.",
            "Whisper gently with quiet, nervous anticipation.",
            "You are preparing a proposal behind a restaurant curtain seconds before walking out.",
        ),
        (
            "The security guard just walked down the far gallery hall.",
            "Speak in a rapid, breathy whisper.",
            "In a playful museum mystery game, you signal when the hallway clears.",
        ),
        (
            "Let the newborn sleep another twenty minutes on the sofa.",
            "Whisper tenderly in a very soft, soothing breath.",
            "You speak quietly across the living room so the sleeping infant does not stir.",
        ),
        (
            "Hide the chocolate cake behind the tall milk cartons.",
            "Speak in a quiet, mischievous whisper.",
            "You hear the birthday honoree's keys turning in the front door unexpectedly early.",
        ),
        (
            "Check whether the owl is still perched on the barn rafter.",
            "Whisper softly with delicate, breathy curiosity.",
            "Inside a dim hayloft at dusk, you point upward toward a silent barn owl.",
        ),
        (
            "Read the next clue slowly so nobody nearby catches it.",
            "Speak in a guarded, low-volume whisper.",
            "Rival scavenger-hunt teams are standing just a few feet away at the fountain.",
        ),
        (
            "Pull the curtain shut before the stage lights come up.",
            "Whisper briskly from the backstage wings.",
            "The audience has gone silent seconds before the opening theatrical cue.",
        ),
        (
            "The deer and her fawn are grazing beside the orchard fence.",
            "Speak in a hushed, reverent whisper.",
            "You wake your companion softly to look out the cabin window at dawn.",
        ),
        (
            "Tuck the spare blanket around his shoulders very gently.",
            "Whisper softly with tender, quiet care.",
            "A tired traveler fell asleep on the night train beside you.",
        ),
        (
            "Tell me the combination again while nobody is listening.",
            "Speak in a discreet, barely voiced whisper.",
            "You lean close to a teammate beside a crowded locker bank.",
        ),
        (
            "The actors are waiting for the final applause to fade.",
            "Whisper softly from the balcony seats.",
            "You lean over to explain an unscripted pause during a live cello recital.",
        ),
        (
            "Wait until the footsteps disappear down the gravel path.",
            "Speak in a hushed, breathy whisper.",
            "You are hiding behind a garden wall during a neighborhood capture-the-flag game.",
        ),
        (
            "Do not breathe a word about the Paris flight yet.",
            "Whisper warmly with secretive excitement.",
            "You share an unannounced anniversary trip with a trusted friend at dinner.",
        ),
        (
            "Notice how silent the snowfall makes the pine woods.",
            "Speak in a delicate, hushed whisper.",
            "Standing under heavy snow-laden branches, you murmur so the stillness stays unbroken.",
        ),
        (
            "Slide the porcelain saucer closer without clinking the spoon.",
            "Whisper softly with careful restraint.",
            "You are tidying up beside someone taking an afternoon nap on the porch.",
        ),
        (
            "The spotlight operator missed the cue by two seconds.",
            "Speak in a tight, quiet backstage whisper.",
            "You relay a quick headset note from the sound booth during a quiet monologue.",
        ),
        (
            "Keep watching the doorway while I unlock the cedar chest.",
            "Whisper quietly with conspiratorial focus.",
            "You are retrieving hidden holiday gifts from the closet before the kids come home.",
        ),
    ),
    "urgent": (
        (
            "Shut off the main water line under the sink right now!",
            "Speak urgently with rapid, tense, alert emphasis.",
            "A burst pipe is spraying water across the kitchen floor toward power outlets!",
        ),
        (
            "Grab the fire extinguisher from the hallway bracket immediately!",
            "Speak with sharp, urgent intensity and fast pacing.",
            "Flames just flared up on the stovetop pan and smoke is hitting the ceiling!",
        ),
        (
            "Clear the driveway so the ambulance can pull straight in!",
            "Speak urgently with commanding, high-alert projection.",
            "Flashing sirens turn onto your street and parked cars block the narrow entry!",
        ),
        (
            "Hit the emergency stop button before the conveyor jams!",
            "Speak forcefully with clipped, urgent pacing.",
            "A loose metal bracket is sliding toward the spinning press rollers!",
        ),
        (
            "Get everyone away from the tall windows before the hail hits!",
            "Speak urgently with crisp, protective alarm.",
            "A severe storm cell slams into the neighborhood with shattering wind gusts!",
        ),
        (
            "Catch that rolling stroller before it reaches the curb!",
            "Speak with immediate, breathless urgency.",
            "A gust of wind pushes an unlocked stroller toward a busy crosswalk!",
        ),
        (
            "Pull the canoe ashore now, lightning just struck the ridge!",
            "Speak urgently with fast, decisive command.",
            "Thunder cracks right over the open lake while you are paddling back!",
        ),
        (
            "Call the air traffic desk and hold departure on runway two!",
            "Speak sharply with rapid, high-stakes urgency.",
            "A fuel truck reports an uninspected cap latch seconds before takeoff clearance!",
        ),
        (
            "Keep pressure on the bandage until the paramedics arrive!",
            "Speak urgently with steady, intense focus.",
            "A cyclist took a hard fall on the trail and needs immediate first aid!",
        ),
        (
            "Move the server rack cover before the coolant leak spreads!",
            "Speak with crisp, urgent operational intensity.",
            "Condensation drips onto live power rails inside the data closet!",
        ),
        (
            "Drop the anchor immediately, the current is dragging us toward rocks!",
            "Speak urgently with loud, rapid maritime command.",
            "The outboard engine stalls ten yards from jagged coastal reef!",
        ),
        (
            "Evacuate the chemistry lab and pull the corridor alarm!",
            "Speak with sharp, authoritative emergency urgency.",
            "A broken glass carboy spills acrid fumes across the fume-hood bench!",
        ),
        (
            "Switch the respirator feed over to the secondary tank right now!",
            "Speak urgently with tight, high-pressure precision.",
            "The primary oxygen gauge suddenly drops into the red zone!",
        ),
        (
            "Watch out for that falling tree limb above the trailhead!",
            "Speak sharply with split-second warning urgency.",
            "A heavy cracked branch snaps loudly directly above your hiking group!",
        ),
        (
            "Send the security patch live before the exploit hits production!",
            "Speak urgently with fast, pressurized engineering focus.",
            "Active intrusion alerts spike across every edge gateway simultaneously!",
        ),
        (
            "Lock the storm shutters along the south porch immediately!",
            "Speak with brisk, urgent warning energy.",
            "Hurricane-force squalls suddenly slam against the coastal cottage!",
        ),
        (
            "Turn the steering wheel hard left to clear that fallen boulder!",
            "Speak urgently with sudden, intense road-hazard alarm.",
            "Rounding a blind mountain bend reveals rocks across the right lane!",
        ),
        (
            "Wake up everyone on the second floor, the smoke detector is ringing!",
            "Speak urgently with breathless, commanding alarm.",
            "Piercing alarms echo down the stairwell at three in the morning!",
        ),
        (
            "Disconnect the battery terminal before those wires arc again!",
            "Speak sharply with urgent mechanical caution.",
            "Sparks spit from under the open car hood during a roadside jump-start!",
        ),
        (
            "Run the lifeboat winch down before the swell lifts the hull!",
            "Speak urgently with rapid, tense crew coordination.",
            "Rising waves slam against the tender davits during a squall!",
        ),
        (
            "Stop that forklift before it clips the overhead sprinkler pipe!",
            "Speak forcefully with instant warehouse alarm.",
            "A raised pallet mast approaches a pressurized ceiling main!",
        ),
        (
            "Tell the surgeon the blood bank cooler just reached the lobby!",
            "Speak urgently with fast, clear clinical focus.",
            "An emergency trauma case needs critical units rushed straight to operating room four!",
        ),
        (
            "Close the floodgate latch before the creek crests the levee!",
            "Speak urgently with strained, rapid determination.",
            "Muddy runoff pours over the sandbags along the river road!",
        ),
        (
            "Jump back from the platform edge, the express train is coming through!",
            "Speak sharply with immediate, lifesaving urgency.",
            "Headlights roar around the subway tunnel curve at full speed!",
        ),
    ),
    "sad": (
        (
            "I still catch myself setting a second mug out every morning.",
            "Speak softly with a heavy, sorrowful, downcast tone.",
            "Weeks after losing a lifelong partner, morning habits still ache quietly.",
        ),
        (
            "The old oak tree in our backyard did not survive the freeze.",
            "Speak slowly with gentle, mournful sadness.",
            "You look out at the fallen branches of the tree you climbed as a child.",
        ),
        (
            "Nobody showed up to the farewell dinner except the two of us.",
            "Speak quietly with hurt, deflated disappointment.",
            "After months organizing a send-off, the reserved long table sits mostly empty.",
        ),
        (
            "We had to say goodbye to our senior dog at dawn today.",
            "Speak softly with trembling, heartbroken sorrow.",
            "You carry an empty collar home from the veterinary clinic in silence.",
        ),
        (
            "It hurts knowing we missed our last chance to visit her.",
            "Speak slowly with heavy, regretful grief.",
            "News arrives that your estranged aunt passed away before your scheduled flight.",
        ),
        (
            "The neighborhood bookshop finally locked its doors for good.",
            "Speak with quiet, wistful melancholy.",
            "Brown paper covers the display window where you spent every rainy Saturday.",
        ),
        (
            "Everything we built over three years vanished in one afternoon.",
            "Speak softly with weary, defeated sadness.",
            "Your small family workshop shuts down permanently after losing its lease.",
        ),
        (
            "I kept replaying our final argument all night without sleeping.",
            "Speak quietly with heavy remorse and sorrow.",
            "A close friend stopped answering messages after harsh words were spoken.",
        ),
        (
            "The house feels unbearably quiet now that everyone moved away.",
            "Speak slowly with lonely, hollow sadness.",
            "You walk down an echoing upstairs hallway filled with empty bedrooms.",
        ),
        (
            "Reading his handwritten letters makes the absence feel sharper.",
            "Speak softly with tender, tearful grief.",
            "Sorting through a dusty cedar chest brings back memories of your late father.",
        ),
        (
            "I tried so hard on that audition, and they never even called.",
            "Speak quietly with discouraged, heavy disappointment.",
            "After months of daily rehearsal, the cast list posts without your name.",
        ),
        (
            "The coastal cabin washed away completely during the winter storm.",
            "Speak slowly with subdued, grieving disbelief.",
            "Only smooth wet sand remains where generations of family summers were spent.",
        ),
        (
            "Watching the children drive off to college broke my heart.",
            "Speak softly with bittersweet, aching sadness.",
            "Red taillights disappear down the quiet autumn street after move-in weekend.",
        ),
        (
            "I wish I had told him how much his kindness meant.",
            "Speak quietly with lingering, sorrowful regret.",
            "At a quiet memorial reception, unspoken gratitude weighs heavily on you.",
        ),
        (
            "The orchard never bloomed again after the drought lingered.",
            "Speak slowly with bleak, mournful resignation.",
            "Dry gray branches stretch across hillsides that used to hum with bees.",
        ),
        (
            "Half the faded photographs in the album have nobody left to name.",
            "Speak softly with gentle, lonely sorrow.",
            "Turning yellowed pages reminds you how many elders have passed on.",
        ),
        (
            "Leaving the studio key on the counter felt heavier than expected.",
            "Speak quietly with tired, subdued sadness.",
            "You give up your art space after rising rent forces you to pack up.",
        ),
        (
            "She smiled bravely even though we both knew she would not recover.",
            "Speak softly with aching, compassionate grief.",
            "You remember your last quiet afternoon beside a hospital window.",
        ),
        (
            "Rain kept drumming on the roof while we folded the flags.",
            "Speak slowly with solemn, heavy sorrow.",
            "A quiet veteran ceremony concludes beneath gray afternoon clouds.",
        ),
        (
            "Sometimes the silence after a loss hurts louder than words.",
            "Speak quietly with fragile, mournful reflection.",
            "You sit alone on the porch as evening settles after a funeral.",
        ),
        (
            "The violin case sat unopened in the closet for seven winters.",
            "Speak softly with poignant, wistful sadness.",
            "An injury ended a career you loved more than anything else.",
        ),
        (
            "We drove past the demolished elementary school without saying anything.",
            "Speak slowly with quiet, nostalgic grief.",
            "A gravel lot sits where your childhood classrooms once stood.",
        ),
        (
            "I never realized how lonely Sunday evenings could feel.",
            "Speak softly with weary, downcast vulnerability.",
            "After a painful breakup, weekends stretch out empty and long.",
        ),
        (
            "All the holiday ornaments stayed packed away in the attic.",
            "Speak quietly with subdued, grieving heaviness.",
            "The first December without your mother passes without decorating the tree.",
        ),
    ),
}

# 16 causal generalization tests (4 per non-neutral emotion)
# CRITICAL: `text` MUST be completely neutral surface prose with ZERO emotion cues!
_CAUSAL_TEST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "excited",
        "The telemetry packet arrived from station four.",
        "Speak excitedly with bright upbeat energy and joyful relief.",
        "After months of radio silence on the deep-space mission, the antenna finally locked on and the whole control room erupted in celebration because the probe survived! Share this thrilling breakthrough aloud: \"The telemetry packet arrived from station four.\"",
    ),
    (
        "excited",
        "Your name appeared on the morning roster.",
        "Speak with thrilled, beaming excitement and energetic warmth.",
        "You just checked the final Olympic national team selection list and saw your best friend made the squad after years of relentless training! Burst out with pure joy: \"Your name appeared on the morning roster.\"",
    ),
    (
        "excited",
        "The courier delivered the sealed wooden crate.",
        "Speak excitedly with lively, delighted anticipation.",
        "You waited three years for the priceless heirloom violin restoration to return from Cremona, and it just arrived safely at your studio! Announce happily: \"The courier delivered the sealed wooden crate.\"",
    ),
    (
        "excited",
        "The laboratory lights turned on at noon.",
        "Speak with bright, celebratory enthusiasm and upbeat energy.",
        "After weeks of blown transformers delaying your robotics lab grand opening, full power surged back right on schedule! Cheer aloud: \"The laboratory lights turned on at noon.\"",
    ),
    (
        "whisper",
        "Sarah left the folder on the metal desk.",
        "Speak in a soft, hushed, secretive whisper.",
        "You are crouched behind a stone pillar in a silent archive while footsteps pass outside the glass, whispering softly to your partner so nobody overhears: \"Sarah left the folder on the metal desk.\"",
    ),
    (
        "whisper",
        "The side door opens toward the courtyard.",
        "Whisper quietly with gentle, breathy caution.",
        "The newborn finally fell asleep in the next room and you are sneaking out quietly with a friend, murmuring barely above a breath: \"The side door opens toward the courtyard.\"",
    ),
    (
        "whisper",
        "Someone parked a gray sedan near the gate.",
        "Speak in a low, hushed, suspenseful whisper.",
        "Late at night inside a darkened cabin, you spot unfamiliar headlights outside and lean close to murmur quietly to your companion: \"Someone parked a gray sedan near the gate.\"",
    ),
    (
        "whisper",
        "The spare key sits inside the ceramic bowl.",
        "Whisper softly with quiet, conspiratorial secrecy.",
        "You are whispering a secret hiding spot across the dim hallway while houseguests sleep upstairs: \"The spare key sits inside the ceramic bowl.\"",
    ),
    (
        "urgent",
        "Check the valve pressure on panel seven.",
        "Speak urgently with rapid, tense, high-alert emphasis.",
        "Steam is violently rattling the main boiler pipes and the safety gauge is climbing past redline! Shout an immediate command to the operator beside you: \"Check the valve pressure on panel seven.\"",
    ),
    (
        "urgent",
        "The north stairwell leads to the basement.",
        "Speak with sharp, rapid emergency urgency.",
        "Thick smoke is filling the upper corridor and the main elevator just locked out! Direct everyone fast toward the safe exit route: \"The north stairwell leads to the basement.\"",
    ),
    (
        "urgent",
        "Two technicians walked into bay three.",
        "Speak urgently with clipped, high-stakes alarm.",
        "The high-voltage containment interlock just tripped and personnel may be inside the hazard zone! Alert the floor supervisor immediately: \"Two technicians walked into bay three.\"",
    ),
    (
        "urgent",
        "The backup generator switched to manual mode.",
        "Speak with brisk, tense, urgent operational command.",
        "Grid power just dropped during an active surgical procedure and the battery bank has ninety seconds left! Call out urgently to engineering: \"The backup generator switched to manual mode.\"",
    ),
    (
        "sad",
        "The brass clock stopped at quarter past nine.",
        "Speak softly with a heavy, sorrowful, downcast tone.",
        "Standing alone in your late grandfather's quiet workshop the evening after his memorial service, you notice his old timepiece and speak softly with grief: \"The brass clock stopped at quarter past nine.\"",
    ),
    (
        "sad",
        "All the chairs were stacked against the wall.",
        "Speak slowly with gentle, mournful melancholy.",
        "The community theater that hosted your childhood plays is closing forever tonight, and you look across the empty hall with a heavy heart: \"All the chairs were stacked against the wall.\"",
    ),
    (
        "sad",
        "We packed the remaining books into cardboard boxes.",
        "Speak quietly with weary, bittersweet sadness.",
        "On the final afternoon before moving out of your family home after twenty years, you look around the bare living room with sorrow: \"We packed the remaining books into cardboard boxes.\"",
    ),
    (
        "sad",
        "The ferry departed from pier two before dusk.",
        "Speak softly with subdued, heartbroken sorrow.",
        "You arrived at the misty harbor five minutes too late to say goodbye to a lifelong friend moving overseas, watching the empty water with grief: \"The ferry departed from pier two before dusk.\"",
    ),
)

# 80 completely disjoint background sentences for Woodbury null-space protection.
_BG_TEXTS: tuple[str, ...] = (
    "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts.",
    "Lake Baikal in Siberia holds roughly one fifth of Earth's unfrozen fresh water.",
    "Johannes Kepler formulated three mathematical laws describing planetary orbits.",
    "Basalt forms when low-viscosity lava cools rapidly near the planetary surface.",
    "A standard concert piano spans eighty-eight keys across seven octaves.",
    "Copper conducts electricity efficiently because its outer electrons move freely.",
    "The Strait of Gibraltar connects the Atlantic Ocean to the Mediterranean Sea.",
    "Monarch butterflies migrate thousands of kilometers across North America each autumn.",
    "Stainless steel resists corrosion primarily due to added chromium content.",
    "Archimedes analyzed buoyant force on submerged solids in ancient Syracuse.",
    "Sourdough starters rely on wild yeasts and lactic acid bacteria working together.",
    "Titan possesses dense nitrogen atmosphere and liquid hydrocarbon lakes.",
    "Cuneiform script began as wedge-shaped impressions pressed into wet clay tablets.",
    "Quartz crystals oscillate at stable frequencies inside modern digital watches.",
    "Mangrove roots stabilize tropical coastlines against tidal erosion.",
    "The Coriolis effect deflects moving air currents across rotating spheres.",
    "Porcelain clay vitrifies into translucent ceramic when fired at high kiln temperatures.",
    "Iceland generates nearly all of its domestic electricity from geothermal and hydro sources.",
    "Fibonacci sequences appear frequently in sunflower seed spiral geometry.",
    "Seismographs detect both fast primary waves and slower shear waves underground.",
    "Vanilla pods grow on climbing tropical orchids native to Mesoamerica.",
    "Maxwell unified electricity, magnetism, and light into four vector differential equations.",
    "Glaciers carve U-shaped valleys slowly as compressed ice slides downhill.",
    "Carbon fiber composites pair high tensile strength with low structural mass.",
    "The Atacama Desert contains arid plateaus used extensively for millimeter astronomy.",
    "Honeybees communicate foraging distance and direction through waggle dances.",
    "Boyle described the inverse relationship between gas pressure and container volume.",
    "Terracotta roof tiles regulate indoor heat through thermal mass lag.",
    "Coral polyps build limestone reefs in symbiosis with microscopic dinoflagellates.",
    "Ada Lovelace wrote an algorithm intended for Babbage's Analytical Engine.",
    "Mercury completes one orbit around the Sun in roughly eighty-eight Earth days.",
    "Linen fibers are harvested from the stalks of the flax plant.",
    "Doppler shifts alter observed wave frequencies when sources move relative to listeners.",
    "The Danube River flows through ten European countries before reaching the Black Sea.",
    "Mycelium networks exchange nutrients among forest trees underground.",
    "Faraday demonstrated electromagnetic induction using wire coils and moving magnets.",
    "Obsidian fractures with conchoidal edges sharper than conventional steel blades.",
    "Albatrosses glide over southern oceans for hours without flapping their wings.",
    "Distillation separates liquid mixtures by exploiting differences in boiling points.",
    "Roman concrete gained remarkable durability by mixing volcanic ash with lime.",
    "Ceres is the largest rocky body orbiting within the main asteroid belt.",
    "Origami engineers apply folding creases to compactly stow spacecraft solar arrays.",
    "Tidal bulges arise from gravitational gradients exerted by the Moon and Sun.",
    "Indigo dye historically came from fermented leaves of tropical Indigofera shrubs.",
    "Bernoulli's principle relates fluid flow speed to local static pressure.",
    "Fjords form when coastal glacial troughs fill with rising ocean water.",
    "Silicon wafers undergo photolithography to pattern microscopic transistor circuits.",
    "Arctic terns travel between polar summers in the longest annual avian migration.",
    "Pythagorean tuning builds musical intervals from pure fifth frequency ratios.",
    "Limestone caves develop stalactites as mineral-rich groundwater drips from ceilings.",
    "Noether proved that continuous symmetries correspond directly to conservation laws.",
    "Cardamom pods belong to the ginger family and thrive in humid shade.",
    "Gyroscopes maintain angular orientation due to conservation of angular momentum.",
    "Madagascar hosts dozens of endemic lemur species found nowhere else.",
    "Chromatography separates dissolved pigments as solvent travels up porous paper.",
    "Suspension bridges carry roadway decks from parabolic steel cables.",
    "Neptune exhibits supersonic atmospheric winds despite faint solar heating.",
    "Cork bark regenerates naturally after careful harvesting from Mediterranean oaks.",
    "Fourier transforms decompose time-domain waveforms into sinusoidal frequency spectra.",
    "Okavango floodwaters spread across Kalahari sands forming an inland delta.",
    "Tungsten melts at a higher temperature than any other pure metallic element.",
    "Barnacles attach permanently to intertidal rocks using proteinaceous cement.",
    "Snell's law predicts how light rays bend across refractive index boundaries.",
    "Machining tolerances in aerospace turbines often require micrometer precision.",
    "Pumice floats briefly on water because trapped gas vesicles lower its bulk density.",
    "Eratosthenes estimated Earth's circumference using noon shadow angles in Alexandria.",
    "Cinnamon bark curls into quills as inner tropical shoots dry in warm air.",
    "Superconductors expel magnetic flux lines below their critical transition temperature.",
    "Patagonian steppe winds shape hardy cushion shrubs close to gravel soil.",
    "Shannon formalized channel capacity and source entropy in mathematical communication.",
    "Bessemer converters blew air through molten pig iron to manufacture steel.",
    "Cuttlefish alter skin patterns rapidly using pigment sacs called chromatophores.",
    "Permafrost stores ancient organic carbon across high-latitude tundra plains.",
    "Vivaldi composed four violin concertos depicting contrasting seasonal imagery.",
    "Anodizing thickens protective oxide layers on aluminum alloys through electrolysis.",
    "Geysers erupt intermittently when geothermal heat superheats confined groundwater.",
    "Euclid organized classical plane geometry into systematic axioms and proofs.",
    "Saffron threads consist of dried crimson stigmas harvested by hand from crocuses.",
    "Piezo actuators expand by nanometers when an electric field is applied across ceramics.",
    "Atolls grow as circular coral rims around subsiding volcanic islands.",
)


def build_sprint5_Multimodal_corpus() -> dict[str, Any]:
    """Build deterministic Sprint 5 corpus (120 anchors, 16 neutral-text causal tests, 80 bg texts)."""
    anchors: list[dict[str, Any]] = []
    idx = 0
    for emotion in ANCHOR_EMOTIONS:
        specs = _ANCHOR_SPECS[emotion]
        if len(specs) != 24:
            raise AssertionError(f"Expected 24 anchors for emotion={emotion!r}, found {len(specs)}")
        for spoken_text, instruct, scenario in specs:
            brain_prompt = (
                f"{scenario} Respond aloud to the listener with your natural tone by saying: "
                f'"{spoken_text}"'
            )
            anchors.append(
                {
                    "idx": idx,
                    "text": spoken_text,
                    "emotion": emotion,
                    "instruct": instruct,
                    "brain_prompt": brain_prompt,
                }
            )
            idx += 1

    causal_tests: list[dict[str, Any]] = []
    for case_idx, (emotion, neutral_text, oracle_instruct, brain_prompt) in enumerate(
        _CAUSAL_TEST_SPECS
    ):
        causal_tests.append(
            {
                "case_id": f"causal_{case_idx:02d}",
                "text": neutral_text,
                "emotion": emotion,
                "oracle_instruct": oracle_instruct,
                "brain_prompt": brain_prompt,
            }
        )

    bg_texts = list(_BG_TEXTS)

    # Strict corpus invariants.
    anchor_texts = {a["text"].strip().lower() for a in anchors}
    causal_texts = {c["text"].strip().lower() for c in causal_tests}
    bg_set = {b.strip().lower() for b in bg_texts}
    anchor_prompts = {a["brain_prompt"].strip().lower() for a in anchors}
    causal_prompts = {c["brain_prompt"].strip().lower() for c in causal_tests}

    if len(anchors) != 120 or len(anchor_texts) != 120:
        raise AssertionError("Expected 120 unique anchor texts.")
    if len(causal_tests) != 16 or len(causal_texts) != 16:
        raise AssertionError("Expected 16 unique causal_tests texts.")
    if len(bg_texts) != 80 or len(bg_set) != 80:
        raise AssertionError("Expected 80 unique bg_texts.")
    if anchor_texts & causal_texts:
        raise AssertionError(f"Anchor/causal text overlap: {anchor_texts & causal_texts}")
    if (anchor_texts | causal_texts) & bg_set:
        raise AssertionError("Background text overlap with anchors or causal_tests.")
    if anchor_prompts & causal_prompts:
        raise AssertionError("Brain prompt overlap between anchors and causal_tests.")

    return {
        "anchors": anchors,
        "causal_tests": causal_tests,
        "bg_texts": bg_texts,
    }


build_sprint5_corpus = build_sprint5_Multimodal_corpus


def _build_brain_input_ids(tokenizer: Any, brain_prompt: str) -> Any:
    """Format a prompt with `enable_thinking=False` and an explicit leading `'\\n'` sink token."""
    import torch

    rendered: str
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": _SYSTEM_ORAL_INSTRUCTION},
            {"role": "user", "content": brain_prompt},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        rendered = f"User: {brain_prompt}\nAssistant:\n"

    prompt_ids: list[int] = list(tokenizer.encode(rendered, add_special_tokens=False))
    nl_ids: list[int] = list(tokenizer.encode("\n", add_special_tokens=False))
    if nl_ids and (not prompt_ids or prompt_ids[0] != nl_ids[0]):
        prompt_ids = [nl_ids[0], *prompt_ids]
    elif not prompt_ids:
        raise ValueError(f"Empty tokenization produced for prompt: {brain_prompt!r}")

    return torch.tensor([prompt_ids], dtype=torch.long)


def _forward_with_cache(model: Any, input_ids: Any, attention_mask: Any, cache: Any) -> Any:
    """Invoke causal LM forward using transformers 5.x `cache` or legacy `past_key_values`."""
    params = inspect.signature(model.forward).parameters
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": True,
    }
    if "cache" in params:
        kwargs["cache"] = cache
    else:
        kwargs["past_key_values"] = cache
    return model(**kwargs)


def _extract_cache(output: Any) -> Any:
    """Read KV cache object across transformers 5.x (`cache`) and legacy (`past_key_values`)."""
    cache = getattr(output, "cache", None)
    if cache is None:
        cache = getattr(output, "past_key_values", None)
    return cache


def _count_oral_tag_tokens(tokenizer: Any, generated_ids: Sequence[int]) -> int:
    """Count generated tokens up to closing `'>'` of `<oral ...>` or total generated tokens."""
    if not generated_ids:
        return 0
    for idx in range(1, len(generated_ids) + 1):
        prefix = tokenizer.decode(generated_ids[:idx], skip_special_tokens=True)
        if ">" in prefix:
            return idx
    return len(generated_ids)


def _synthesize_mock_brain_states(
    corpus: dict[str, Any],
    out_path: Path,
    model_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate structured CPU float32 mock Qwen3-1.7B Brain states and lead-time stats."""
    import torch

    anchors: list[dict[str, Any]] = corpus["anchors"]
    causal_tests: list[dict[str, Any]] = corpus["causal_tests"]
    bg_texts: list[str] = corpus["bg_texts"]

    n_anchors = len(anchors)
    n_causal = len(causal_tests)
    n_layers = QWEN3_BRAIN_NUM_LAYERS
    hidden_size = QWEN3_BRAIN_HIDDEN_SIZE
    latent_dim = 32

    rng = np.random.default_rng(seed)
    q_basis, _ = np.linalg.qr(rng.standard_normal((hidden_size, latent_dim)))
    q_basis = q_basis[:, :latent_dim].astype(np.float32)  # [2048, 32]

    # Orthogonal emotion cluster prototypes in the 32-D latent subspace.
    emotion_protos: dict[str, np.ndarray] = {}
    for emo_idx, emotion in enumerate(ANCHOR_EMOTIONS):
        proto = np.zeros(latent_dim, dtype=np.float32)
        base_slot = emo_idx * 4
        proto[base_slot : base_slot + 4] = np.array([1.25, 0.85, -0.60, 0.45], dtype=np.float32)
        proto /= float(np.linalg.norm(proto) + 1e-8)
        emotion_protos[emotion] = proto

    anchor_latent = np.zeros((n_anchors, latent_dim), dtype=np.float32)
    for i, item in enumerate(anchors):
        jitter = rng.normal(0.0, 0.14, size=latent_dim).astype(np.float32)
        vec = emotion_protos[item["emotion"]] + jitter
        anchor_latent[i] = vec / float(np.linalg.norm(vec) + 1e-8)

    causal_latent = np.zeros((n_causal, latent_dim), dtype=np.float32)
    for i, item in enumerate(causal_tests):
        jitter = rng.normal(0.0, 0.14, size=latent_dim).astype(np.float32)
        vec = emotion_protos[item["emotion"]] + jitter
        causal_latent[i] = vec / float(np.linalg.norm(vec) + 1e-8)

    anchor_states = np.zeros((n_anchors, n_layers, hidden_size), dtype=np.float32)
    causal_states = np.zeros((n_causal, n_layers, hidden_size), dtype=np.float32)
    causal_token1_states = np.zeros((n_causal, n_layers, hidden_size), dtype=np.float32)

    for layer_idx in range(n_layers):
        depth = layer_idx / float(max(1, n_layers - 1))
        # Emotion intent geometry strengthens across mid-to-late layers (depth ~0.68).
        signal_gain = 1.0 + 2.6 * float(np.exp(-((depth - 0.68) ** 2) / 0.09))
        noise_scale = (0.18 + 0.35 * abs(depth - 0.68)) / float(np.sqrt(hidden_size))

        layer_rng = np.random.default_rng(seed + 500 + layer_idx)
        rot_small, _ = np.linalg.qr(layer_rng.standard_normal((latent_dim, latent_dim)))
        proj = q_basis @ rot_small.astype(np.float32)

        anchor_clean = (anchor_latent @ proj.T) * signal_gain
        anchor_states[:, layer_idx, :] = anchor_clean + layer_rng.normal(
            0.0, noise_scale, size=anchor_clean.shape
        ).astype(np.float32)

        causal_clean = (causal_latent @ proj.T) * signal_gain
        causal_layer = causal_clean + layer_rng.normal(
            0.0, noise_scale, size=causal_clean.shape
        ).astype(np.float32)
        causal_states[:, layer_idx, :] = causal_layer

        # Token-1 early-intent correlates strongly with full contextual state while remaining distinct.
        tok1_pert = layer_rng.normal(0.0, 0.12 / float(np.sqrt(hidden_size)), size=causal_clean.shape).astype(
            np.float32
        )
        causal_token1_states[:, layer_idx, :] = 0.96 * causal_layer + tok1_pert

    mean_token1_ms = 24.5
    mean_oral_tag_ms = 168.0
    lead_time_stats: dict[str, Any] = {
        "mean_token1_ms": mean_token1_ms,
        "mean_oral_tag_ms": mean_oral_tag_ms,
        "mean_saved_ms": max(0.0, mean_oral_tag_ms - mean_token1_ms),
        "oral_tag_tokens_mean": 9.0,
        "n_causal": n_causal,
    }

    payload: dict[str, Any] = {
        "anchor_states": torch.from_numpy(anchor_states),
        "causal_states": torch.from_numpy(causal_states),
        "causal_token1_states": torch.from_numpy(causal_token1_states),
        "lead_time_stats": lead_time_stats,
        "peak_vram_mib": 0.0,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "model_id": model_id,
        "anchors": anchors,
        "causal_tests": causal_tests,
        "bg_texts": bg_texts,
        "mock": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return payload


def extract_qwen_brain_states(
    out_path: str | Path,
    model_id: str = DEFAULT_BRAIN_MODEL_ID,
    mock: bool = False,
    device: str = "cuda:0",
    mem_fraction: float = 0.88,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract Qwen3 Brain hidden states across anchors, causal tests, and Token-1 early-intent.

    When ``mock=True``, synthesizes deterministic CPU float32 states matching
    ``Qwen/Qwen3-1.7B`` (28 layers, 2048 hidden size) without touching GPUs.
    When ``mock=False``, enforces strict GPU-1 pinning before importing ``torch``,
    hooks ``model.model.layers``, extracts last-prompt-token states and 1-step
    Token-1 states, benchmarks Token-1 vs. 10-token ``<oral ...>`` tag latency,
    and saves all artifacts to ``out_path``.
    """
    target_path = Path(out_path)
    corpus = build_sprint5_Multimodal_corpus()

    if mock:
        return _synthesize_mock_brain_states(
            corpus=corpus,
            out_path=target_path,
            model_id=model_id,
            seed=seed,
        )

    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
        use_kernels=False,
    )
    model.eval()

    layers = model.model.layers
    num_layers = len(layers)
    hidden_size = int(model.config.hidden_size)
    model_device = next(model.parameters()).device
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    anchors: list[dict[str, Any]] = corpus["anchors"]
    causal_tests: list[dict[str, Any]] = corpus["causal_tests"]
    bg_texts: list[str] = corpus["bg_texts"]

    anchor_states = torch.empty((len(anchors), num_layers, hidden_size), dtype=torch.float32)
    causal_states = torch.empty((len(causal_tests), num_layers, hidden_size), dtype=torch.float32)
    causal_token1_states = torch.empty(
        (len(causal_tests), num_layers, hidden_size), dtype=torch.float32
    )

    captured_layers: list[torch.Tensor | None] = [None] * num_layers

    def _make_hook(layer_idx: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            captured_layers[layer_idx] = hs[0, -1, :].detach().float().cpu()

        return _hook

    handles = [layer.register_forward_hook(_make_hook(i)) for i, layer in enumerate(layers)]
    causal_encoded: list[tuple[torch.Tensor, torch.Tensor]] = []

    try:
        with torch.inference_mode():
            for idx, item in enumerate(anchors):
                input_ids = _build_brain_input_ids(tokenizer, item["brain_prompt"]).to(model_device)
                attn_mask = torch.ones_like(input_ids)
                for li in range(num_layers):
                    captured_layers[li] = None
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                for li in range(num_layers):
                    vec = captured_layers[li]
                    if vec is None:
                        raise RuntimeError(f"Missing Qwen3 Brain hook output at layer {li}")
                    anchor_states[idx, li, :] = vec

            for idx, item in enumerate(causal_tests):
                input_ids = _build_brain_input_ids(tokenizer, item["brain_prompt"]).to(model_device)
                attn_mask = torch.ones_like(input_ids)
                causal_encoded.append((input_ids, attn_mask))

                # 1. Full contextual state at last prompt token.
                for li in range(num_layers):
                    captured_layers[li] = None
                prefill_out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
                for li in range(num_layers):
                    vec = captured_layers[li]
                    if vec is None:
                        raise RuntimeError(f"Missing causal prefill hook output at layer {li}")
                    causal_states[idx, li, :] = vec

                # 2. 1-step forward on Token-1 immediately after assistant prefix.
                tok1_id = prefill_out.logits[:, -1:, :].argmax(dim=-1)
                step_mask = torch.ones(
                    (1, int(attn_mask.shape[1]) + 1),
                    dtype=attn_mask.dtype,
                    device=model_device,
                )
                for li in range(num_layers):
                    captured_layers[li] = None
                _forward_with_cache(model, tok1_id, step_mask, _extract_cache(prefill_out))
                for li in range(num_layers):
                    vec = captured_layers[li]
                    if vec is None:
                        raise RuntimeError(f"Missing Token-1 hook output at layer {li}")
                    causal_token1_states[idx, li, :] = vec
    finally:
        for handle in handles:
            handle.remove()

    # Wall-clock latency benchmark on GPU 1 (hooks detached to avoid CPU transfer skew).
    token1_ms_list: list[float] = []
    oral_tag_ms_list: list[float] = []
    tag_token_counts: list[int] = []

    def _sync_cuda() -> None:
        if model_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    with torch.inference_mode():
        # Warmup pass using first causal prompt so CUDA kernels are compiled prior to timing.
        if causal_encoded:
            w_ids, w_mask = causal_encoded[0]
            w_out = model(input_ids=w_ids, attention_mask=w_mask, use_cache=True)
            w_tok1 = w_out.logits[:, -1:, :].argmax(dim=-1)
            w_step_mask = torch.ones(
                (1, int(w_mask.shape[1]) + 1), dtype=w_mask.dtype, device=model_device
            )
            _forward_with_cache(model, w_tok1, w_step_mask, _extract_cache(w_out))
            model.generate(
                input_ids=w_ids,
                attention_mask=w_mask,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            _sync_cuda()

        for input_ids, attn_mask in causal_encoded:
            _sync_cuda()
            t0 = time.perf_counter()
            prefill_out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            tok1_id = prefill_out.logits[:, -1:, :].argmax(dim=-1)
            step_mask = torch.ones(
                (1, int(attn_mask.shape[1]) + 1), dtype=attn_mask.dtype, device=model_device
            )
            _forward_with_cache(model, tok1_id, step_mask, _extract_cache(prefill_out))
            _sync_cuda()
            token1_ms_list.append((time.perf_counter() - t0) * 1000.0)

            _sync_cuda()
            t1 = time.perf_counter()
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            _sync_cuda()
            oral_tag_ms_list.append((time.perf_counter() - t1) * 1000.0)

            new_tokens = gen_ids[0, int(input_ids.shape[1]) :].tolist()
            tag_token_counts.append(_count_oral_tag_tokens(tokenizer, new_tokens))

    mean_token1_ms = float(sum(token1_ms_list) / max(1, len(token1_ms_list)))
    mean_oral_tag_ms = float(sum(oral_tag_ms_list) / max(1, len(oral_tag_ms_list)))
    mean_saved_ms = max(0.0, mean_oral_tag_ms - mean_token1_ms)
    oral_tag_tokens_mean = float(sum(tag_token_counts) / max(1, len(tag_token_counts)))

    lead_time_stats: dict[str, Any] = {
        "mean_token1_ms": mean_token1_ms,
        "mean_oral_tag_ms": mean_oral_tag_ms,
        "mean_saved_ms": mean_saved_ms,
        "oral_tag_tokens_mean": oral_tag_tokens_mean,
        "n_causal": len(causal_tests),
    }

    _sync_cuda()
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
        if model_device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    payload: dict[str, Any] = {
        "anchor_states": anchor_states,
        "causal_states": causal_states,
        "causal_token1_states": causal_token1_states,
        "lead_time_stats": lead_time_stats,
        "peak_vram_mib": peak_vram_mib,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "model_id": model_id,
        "anchors": anchors,
        "causal_tests": causal_tests,
        "bg_texts": bg_texts,
        "mock": False,
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target_path)

    del model
    del tokenizer
    gc.collect()
    if model_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(
        "Qwen3 Brain tap saved to %s (layers=%d, hidden=%d, peak_vram=%.1f MiB, saved=%.1f ms)",
        target_path,
        num_layers,
        hidden_size,
        peak_vram_mib,
        mean_saved_ms,
    )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `python -m arcuate.platonic.qwen_brain_tap`."""
    parser = argparse.ArgumentParser(description="Sprint 5 Qwen3 Brain & Early-Intent Tap")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output .pt path for extracted Brain states and corpus metadata.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_BRAIN_MODEL_ID,
        help="HuggingFace causal LM identifier for the Qwen Brain.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Synthesize deterministic CPU mock Brain states without loading GPU models.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Target CUDA device (cuda:0 maps to physical GPU 1).",
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=0.88,
        help="Per-process GPU-1 VRAM fraction cap.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for mock mode.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m arcuate.platonic.qwen_brain_tap`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    extract_qwen_brain_states(
        out_path=args.out,
        model_id=args.model_id,
        mock=args.mock,
        device=args.device,
        mem_fraction=args.mem_fraction,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
