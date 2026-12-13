"""Every tunable number in the game, each with the reason for its value.

This is the single home for settings. docs/PARAMETERS.md explains the
reasoning in prose; the values themselves live only here.
"""

# --- World grid -----------------------------------------------------------
SEED = 11  # Fixed so the same island appears every launch.
GRID_SIZE = 512  # Cells per side. 512 keeps start-up at a few seconds.
MAP_EXTENT_M = 76_000.0  # Side of the square map; leaves ~10 km of sea around the island.
CELL_SIZE_M = MAP_EXTENT_M / (GRID_SIZE - 1)

# --- Island shape ---------------------------------------------------------
# The island is as small as the snow cap allows: the peak must clear the
# tropical freezing level (~4,800 m, see climate below) and an uplifted
# volcanic block holds an average slope of about 11 degrees (Tenerife, the
# steepest large volcanic island, averages ~10). 5,400 m / tan(11 deg) = ~27 km.
PEAK_HEIGHT_M = 5_400.0
ISLAND_RADIUS_M = 27_000.0
COAST_WOBBLE = 0.16  # Coastline radius varies by up to this fraction (bays, capes).
COAST_WOBBLE_WAVES = 9  # Number of angular harmonics that shape the coastline.
# Stratovolcano profile: a steep summit cone blended with a gentle apron.
SUMMIT_CONE_SHARE = 0.75  # Share of the height carried by the steep cone term.
SUMMIT_CONE_POWER = 2.6  # Gives ~24 deg near the top, ~3 deg at the coast.
CRATER_RADIUS_M = 800.0  # Small summit crater, typical of stratovolcanoes.
CRATER_DEPTH_M = 200.0
# Sea floor: a shallow shelf (reef zone) and then a steepening drop.
SHELF_SLOPE_M = 150.0  # Depth gained per island-radius just off the coast.
SHELF_DROP_M = 4_000.0  # Quadratic steepening further out.
SEABED_FLOOR_M = -600.0  # Deeper water is not modelled; clamp here.

# --- Tectonic uplift ------------------------------------------------------
UPLIFT_TILT = 0.12  # The block tilts: one side stands this fraction higher.
UPLIFT_TILT_AZIMUTH_DEG = 135.0  # Raised side faces south-east.
FAULT_AZIMUTH_DEG = 315.0  # A fault cuts the north-west flank...
FAULT_DISTANCE_SHARE = 0.52  # ...this fraction of the radius from the summit.
FAULT_CURVATURE = 0.35  # Gentle overall bow of the fault line; 0 would be a straight cut.
FAULT_WOBBLE_M = 4_500.0  # The scarp edge wanders this far either side of the line (landslide scallops).
FAULT_THROW_VARIATION = 0.45  # The drop varies by this fraction along the fault.
FAULT_CREST_SHARPNESS = 3.0  # Above 1 puts the steepest ground at the cliff top; higher = sharper edge.
FAULT_THROW_M = 450.0  # Land beyond it dropped this far, leaving an escarpment and sea cliffs.
FAULT_WIDTH_M = 900.0  # Cliff top to the foot of its rubble apron; the top third is ~55 degrees.
DROWNED_SHELF_SHARE = 0.05  # Land dropped below sea level settles as a shelf this share as deep.

# --- Surface roughness and erosion ----------------------------------------
ROUGHNESS_M = 110.0  # Amplitude of lava-flow-scale bumps.
ROUGHNESS_FADE_M = 300.0  # Roughness fades out below this height so the coast stays clean.
VALLEY_DEPTH_M = 420.0  # Deepest stream-cut valleys on the wettest slopes.
VALLEY_COUNTS = (9, 17, 31, 53)  # Valleys around the island at four nested scales.
VALLEY_REFERENCE_RAIN_MM = 4_000.0  # Rain at which valleys reach full depth.
VALLEY_TOP_M = (2_600.0, 4_000.0)  # Valleys fade out over this height band (little runoff above).
VALLEY_MAX_SHARE = 0.55  # A valley never removes more than this share of local height.

# --- Climate: temperature -------------------------------------------------
LATITUDE_DEG = 18.0  # Tropical trade-wind belt, north of the equator.
SEA_LEVEL_TEMP_C = 26.5  # Mean annual air temperature of tropical oceans near 18 N.
LAPSE_RATE_C_PER_KM = 5.5  # Observed mean cooling with height on tropical mountains.

# --- Climate: rainfall ----------------------------------------------------
WIND_FROM_AZIMUTH_DEG = 60.0  # North-east trade winds.
OCEAN_TRADE_RAIN_MM = 450.0  # Trade-wind showers over open ocean.
STORM_RAIN_MM = 250.0  # Passing storms; not steered by the trades, so it falls everywhere.
VAPOUR_SCALE_HEIGHT_M = 2_500.0  # Water vapour thins by 1/e over this height.
INVERSION_HEIGHT_M = 2_100.0  # Trade-wind inversion: a warm lid that caps the clouds.
INVERSION_THICKNESS_M = 300.0  # How sharply the lid cuts off.
ABOVE_INVERSION_SHARE = 0.2  # Share of trade moisture that leaks above the lid.
OROGRAPHIC_GAIN = 5.0  # Uplift rain per unit of moisture wrung out; tuned so the wettest slope gets ~5 m/yr (windward Hawaii: 5-7).
MOISTURE_RECOVERY_M = 60_000.0  # Distance for dried-out air to re-moisten.
MOISTURE_FLOOR = 0.05  # Air is never wrung completely dry.
SHADOW_SCALE_M = 1_200.0  # Sinking this far behind a barrier cuts showers by 1/e.
SHADOW_MEMORY_SLOPE = 0.05  # Shelter fades at 50 m of barrier height per km downwind.
RAIN_DRIFT_SIGMA_M = 1_800.0  # Raindrops drift and spread before landing.
# Sheltered lee slopes make their own afternoon cloud from sea breezes
# (the "Kona" effect on Hawaii), giving a wet belt part-way up the dry side.
LEE_CONVECTION_MM = 1_500.0
LEE_CONVECTION_HEIGHT_M = 1_000.0
LEE_CONVECTION_SPREAD_M = 550.0

# --- Seasons ----------------------------------------------------------------
DAYS_PER_YEAR = 365
START_DAY_OF_YEAR = 120  # the game opens on 1 May, as the rains return
AXIAL_TILT_DEG = 23.44  # Earth's tilt: sets how far the sun swings north and south through the year
EQUINOX_DAY = 80  # 21 March: sun over the equator, heading north
# At 18 N the year is a wet and a dry season, not a summer and a winter.
WETTEST_DAY = 270  # late September, as on trade-wind islands at this latitude
RAIN_SEASON_SWING = 0.6  # the wettest weeks bring 1.6x the average rain, the driest 0.4x
WARMEST_DAY = 215  # early August
TEMPERATURE_SEASON_SWING_C = 1.5  # the sea keeps the year within +/- 1.5 C
SOIL_MEMORY_DAYS = 20  # plants feel the rain of about three weeks ago: soil stores water

# --- Clouds ---------------------------------------------------------------
CLOUD_BASE_M = 700.0  # trade-wind air condenses at about this height (typical 600-800 m)
OCEAN_CLOUD_COVER = 0.25  # share of sky under trade-wind cumulus over open sea
MAX_CLOUD_COVER = 0.85  # the wettest slopes sit in cloud most of the time
MIN_CLOUD_COVER = 0.03  # even the rain shadow gets the odd cloud
CLOUD_SPACING_M = 2_000.0  # one possible cloud per 2 km square
CLOUD_FIELD_M = 100_000.0  # clouds are placed this far out from the summit (past the horizon from most trees)
CLOUD_PUFFS = (3, 6)  # blocks per cloud
CLOUD_PUFF_WIDTH_M = (500.0, 1_300.0)
CLOUD_PUFF_THICKNESS_M = (150.0, 450.0)
CLOUD_SCATTER_M = 600.0  # a cloud's blocks sit within this distance of its centre
CLOUD_GROUND_GAP_M = 60.0  # where ground is above the cloud base, cloud hangs this far above it
CLOUD_SPEED_M_S = 20.0  # clouds drift downwind; brisker than real trades (~7 m/s) so the movement can be seen

# --- Biomes ---------------------------------------------------------------
PET_MM_PER_DEGREE = 58.93  # Holdridge: yearly evaporation demand per deg C of biotemperature.
BIOTEMP_MAX_C = 30.0  # Holdridge caps biotemperature here.
BEACH_MAX_HEIGHT_M = 12.0  # Land this low is coastal strand.
REEF_MAX_DEPTH_M = 30.0  # Reef-building corals need light; they stop near 30 m.

# --- Rivers ---------------------------------------------------------------
SECONDS_PER_YEAR = 365.25 * 24 * 3600
FILL_STEP_M = 0.01  # Hollows are filled to a 1 cm-per-cell tilt so water always has a way out.
# Smallest mean flow (cubic metres per second) for each size of watercourse.
# 0.25 is a brook a person can step across; 2.5 is a river that needs a bridge.
# The island drains radially into many short rivers, so none grows large
# (Hawaii's biggest, the Wailuku, averages ~8).
RIVER_CLASS_MIN_FLOW = (("stream", 0.25), ("river", 1.0), ("major_river", 2.5))

# --- Spirit tree site -------------------------------------------------------
# The tree stands by a watercourse on the dry (downwind) side of the island.
TREE_SITE_BIOMES = ("savanna", "dry_forest", "desert_scrub")  # what "dry side" means
TREE_SITE_HEIGHT_RANGE_M = (80.0, 500.0)  # inland of the beach, still in the lowlands
TREE_SITE_MAX_SLOPE_DEG = 10.0  # gentle ground; no cliffs or ravines
TREE_BANK_GAP_M = 5.0  # the trunk stands this far back from the water's edge
TREE_EYE_HEIGHT_M = 5.0  # the view is from the lower crown of a small savanna tree

# --- Plants ---------------------------------------------------------------
PLANT_CELL_M = 30.0  # the island's plant amounts are kept on a 30 m grid
PLANT_PATCHINESS = 0.3  # amounts vary by up to this fraction from place to place (gaps, thickets)
PLANT_PATCH_CELLS = 96  # patches are ~1/96 of the map across (~800 m), with finer ones inside
# Streams feed a strip of trees and shrubs even through dry country (gallery forest).
RIPARIAN_TREE_GAIN = 0.45  # share of the remaining open ground that trees take along a stream
RIPARIAN_SHRUB_GAIN = 0.25
# Individual plants near the spirit tree.
TREE_VIEW_RADIUS_M = 300.0  # single trees, shrub tangles and grass exist only this close to the spirit tree
CROWN_RADIUS_PER_HEIGHT = 0.25  # a tree's crown is about half as wide as the tree is tall...
CROWN_RADIUS_EXTRA_M = 0.5  # ...plus a metre: small trees are broad for their height
CROWN_OVERLAP = 1.2  # crowns in a closed canopy overlap by about a fifth
TREE_HEIGHT_RANGE = (0.7, 1.15)  # single trees range from 70% to 115% of the biome's typical height
SPIRIT_TREE_CLEARING_M = 8.0  # no other trunk this close, so no crown hangs in the spirit tree's face
GRASS_FULL_HEIGHT_M = 1.2  # grass height where grass covers everything (tall tropical grasses)
GRASS_HEIGHT_STEP_M = 0.2  # grass height is drawn in steps of this size
SHRUB_CLUMPS_PER_M2 = 0.08  # one shrub every ~12 m2 where shrubs cover everything
SHRUB_STICKS_PER_CLUMP = 7
SHRUB_HEIGHT_RANGE_M = (0.5, 1.6)
SHRUB_SPREAD_M = 0.9  # how far a shrub's sticks lean out from its base

# --- Plant life through the year ---------------------------------------------
WATER_ENOUGH_INDEX = 1.0  # plants stop being short of water once rain matches evaporation demand
GRASS_GROW_DAYS = 20.0  # grass answers good conditions within about three weeks...
GRASS_DIEBACK_DAYS = 40.0  # ...and browns off over about six in bad ones
SHRUB_GROW_DAYS = 120.0  # shrubs put on and drop leaf over months
SHRUB_DIEBACK_DAYS = 200.0
PLANT_LEVEL_LIMIT = 3.0  # a plant layer never exceeds three times its typical amount
TREE_YEARS_PER_M = 5.0  # a tree kind lives about 5 years per metre it grows tall (30 m forest tree: 150 years)
TREE_MATURITY_SHARE = 0.2  # a tree reaches most of its height in the first fifth of its life
SAPLING_HEIGHT_M = 0.6  # the smallest tree worth drawing
STAND_AGE_RANGE = (0.4, 1.4)  # stands start between 40% and 140% of a lifespan old (old growth and regrowth)
MAX_TREE_AGE_LIFESPANS = 3.0  # no tree outlives three typical lifespans
PLANT_REDRAW_DAYS = 10  # how often the plants drawn around the spirit tree are brought up to date

# --- Forage and herbivores ---------------------------------------------------
# Edible dry plant matter a herbivore can reach, per square metre fully covered by each plant type:
# grass is nearly all food, shrubs offer leaves and shoots, trees only fallen fruit and low branches.
FORAGE_KG_PER_M2 = {"grass": 0.15, "shrub": 0.10, "tree": 0.03}
FORAGE_REGROWTH_PER_DAY = 0.01  # eaten-down forage regrows about 1% a day at first
FORAGE_RESEED_SHARE = 0.02  # roots and seed let even bare ground regrow, as if this share were still standing
HERBIVORE_INTAKE_KG_PER_DAY = 2.5  # one generic herbivore (~100 kg) eats about 2.5% of its weight a day
FORAGE_HALF_FED_SHARE = 0.2  # when forage is down to 20% of what the land can carry, an animal finds only half its fill
HERBIVORE_BREAK_EVEN_FOOD_LEVEL = 0.7  # fed less than 70% of their need, numbers fall; more, they rise
HERBIVORE_MAX_GROWTH_PER_DAY = 0.002  # fully fed, a population about doubles in a year
HERBIVORE_MAX_DECLINE_PER_DAY = 0.004  # with nothing to eat, about 0.4% die each day: a lean season thins a herd, it does not empty the land
FOOD_LEVEL_MEMORY_DAYS = 30.0  # body condition reflects roughly the last month of feeding
GAME_DAYS_PER_SECOND = 1.0  # how fast the world's calendar runs at normal speed
GAME_SPEEDS = (1, 2, 4)  # the speeds the player can pick; pausing is separate
MAX_DAYS_PER_FRAME = 8  # after a long stall the world catches up at most this many days at once

# --- People's food -------------------------------------------------------------
# Food people can gather (fruit, nuts, roots, seeds) is a small part of what grows. Standing amount
# per square metre fully covered by each plant type: trees and shrubs bear most of it.
PLANT_FOOD_KG_PER_M2 = {"grass": 0.0005, "shrub": 0.0015, "tree": 0.002}
PLANT_FOOD_REGROWTH_PER_DAY = 0.004  # picked-over ground comes back slowly: about four years from bare to full
PLANT_FOOD_RESEED_SHARE = 0.02  # what is left on the plants lets a stripped area start to recover
ADULT_FOOD_KG_PER_DAY = 1.5  # fresh food an adult needs
CHILD_FOOD_KG_PER_DAY = 0.9
MEAT_SHARE_OF_DIET = 0.4  # the band looks for 40% of its food by hunting, the rest by gathering
MEAT_KG_PER_HERBIVORE = 50.0  # edible meat on one ~100 kg animal
CATCHABLE_SHARE_OF_GAME = 0.1  # when judging how much food a place holds, only a tenth of its animals count: the rest will not be caught
BAND_RANGE_M = 1_000.0  # the band hunts and gathers within this distance of its camp
HUNT_ENOUGH_PER_KM2 = 20.0  # with at least this much game about, hunters bring home all the meat they set out for
GATHER_ENOUGH_SHARE = 0.2  # with plant food at a fifth of its typical amount or more, gatherers fill their baskets
BAND_FOOD_MEMORY_DAYS = 30.0  # how hungry the band is reflects about the last month

# --- The band on the move ------------------------------------------------------
BAND_MOVES_BELOW_FED = 0.7  # a day that brings in less than 70% of what is needed means this place is finished
NEW_GROUND_FULLNESS = 0.9  # they only move to ground holding at least 90% of the food it typically does...
NEW_GROUND_DAYS_OF_FOOD = 60.0  # ...and enough of it to feed the band for two months
BAND_TRAVEL_KM_PER_DAY = 12.0  # a whole band on foot, children and all

# --- People --------------------------------------------------------------------
BAND_SIZE = 50
TENT_SLEEPS = 3
TENT_SPACING_M = 4.5  # room for each tent on the ring round the fire
CAMP_MIN_RING_RADIUS_M = 6.0  # even a few tents stand this far from the fire
CAMP_START_DISTANCE_M = (15.0, 30.0)  # the game opens with the fire this far from the spirit tree
CAMP_SHIFT_M = 15.0  # the fire is lit within this distance of where the band stopped, on the best ground there
CAMP_CLEARING_EXTRA_M = 5.0  # trampled ground reaches this far beyond the tents
CAMP_MAX_RELIEF_M = 4.0  # the camp wants ground that rises no more than this across its ring (a ring for 50 people is 25 m wide)
CAMP_VIEW_OFFSET_DEG = 35.0  # the opening camp sits this far to the right of the tree's first view, in sight but not in the way

# --- Voxel landscape around the tree ---------------------------------------
VOXEL_SIZE_M = 1.0  # one block is one metre
PATCH_SIZE_VOXELS = int(2 * TREE_VIEW_RADIUS_M / VOXEL_SIZE_M)  # the square that holds the 300 m circle
GROUND_RELIEF_M = 2.5  # hummocks and hollows the 149 m island grid cannot hold
GROUND_RELIEF_CELLS = 5  # broadest hummocks are a fifth of the patch (~75 m)
CHANNEL_MARGIN_CELLS = 2  # streams are traced this many island cells past the patch so they enter and leave cleanly
CHANNEL_STEP_M = 0.5  # spacing of points along the channel line (finer than a block)
RIVER_WIDTH_PER_ROOT_FLOW = 7.0  # width = 7 x sqrt(flow): hydraulic geometry (Leopold & Maddock: 4-7)
RIVER_MIN_WIDTH_M = 3.0  # narrower than three blocks would break into puddles
RIVER_DEPTH_VOXELS = 1  # a stream this size is knee-deep; one block
RIVER_INCISION_M = 1.5  # streams cut down below the surrounding ground
BANK_SLOPE = 0.5  # banks rise 1 m per 2 m (soft alluvium stands at about this angle)
GRAVEL_REACH_M = 2.0  # bare gravel strip beside the water
MEANDER_WAVELENGTH_WIDTHS = 11.0  # streams meander with a wavelength of ~11 channel widths
MEANDER_AMPLITUDE_WIDTHS = 1.2  # how far each bend swings, in channel widths
CONFLUENCE_TAPER_M = 40.0  # a tributary stops meandering over its last stretch so it meets the main stream

# --- Display --------------------------------------------------------------
WORLD_UNITS_PER_M = 0.001  # One screen unit is one kilometre.
VERTICAL_EXAGGERATION = 1.0  # True scale.
WINDOW_SIZE = (1280, 800)  # the size asked for at start; shrunk to fit a smaller screen (render/layout.py)
START_SCREEN_SHARE = 0.9  # the start window takes at most this share of the screen's width and height
MIN_TEXT_HEIGHT_PX = 12  # the smallest on-screen text may never be drawn shorter than this; sets the smallest window
# On-screen layout, in screen units (the window is 2 units tall; its width is 2 x aspect, never less than 2).
TEXT_SCALE = 0.04  # hint and status text; the smallest text on screen (the legend's is a little larger)
SCREEN_MARGIN = 0.03  # gap between anything and the window's edge, and between neighbouring items
BUTTON_SCALE = 0.05
BUTTON_PITCH = 0.11  # distance between one button and the next in a group
BUTTON_GROUP_GAP = 0.05  # extra gap between groups: time | spirit tree | map layers
BUTTON_PADDING = 0.6  # space left and right of the longest label, in button text units
WINDOW_RESIZE_SETTLE_S = 0.2  # a too-small window is put right only after the person stops dragging
WINDOW_RESIZE_TRIES = 3  # ...at most this many times in a row, so a window manager that refuses cannot cause a loop
WINDOW_TITLE = "Spirit Guide"
CAMERA_START = {"distance": 95.0, "heading": 215.0, "pitch": 28.0}  # km / degrees
CAMERA_DISTANCE_LIMITS = (4.0, 220.0)  # km; nearer than 4 km needs the voxel view.
CAMERA_PITCH_LIMITS = (4.0, 89.0)  # degrees; stops the view going under the sea.
CAMERA_FOV_DEG = 40.0
SKY_COLOR = (0.62, 0.76, 0.90)
SUN_HOUR = 9.5  # the sun is always shown at mid-morning: days pass in a second, so a rising and setting sun would strobe
SUN_ANGULAR_SIZE_DEG = 3.5  # drawn about seven times its real width so it reads as a sun, not a dot
