"""Kinds of sound by the names of FSD50K, and the family that says what each is worth to Loopy."""

FAMILIES = {
    "sudden_loud": ("Slam", "Shatter Glass", "Explosion Boom Fireworks Gunshot_and_gunfire", "Thump_and_thud", "Knock",
                    "Crack", "Hammer", "Crash_cymbal Cymbal", "Thunder Thunderstorm", "Whoosh_and_swoosh_and_swish",
                    "Screaming", "Yell Shout"),
    "odd": ("Fart", "Burping_and_eructation", "Squeak", "Screech", "Speech_synthesizer", "Rattle", "Buzz", "Gurgling",
            "Zipper_(clothing)", "Tearing", "Crumpling_and_crinkling", "Packing_tape_and_duct_tape", "Finger_snapping",
            "Scratching_(performance_technique)", "Ratchet_and_pawl", "Cowbell", "Gong", "Hiss", "Keys_jangling", "Rattle_(instrument)"),
    "human": ("Laughter Giggle Chuckle_and_chortle", "Cough", "Sneeze", "Applause Clapping", "Cheering", "Crying_and_sobbing",
              "Sigh", "Gasp", "Breathing", "Whispering", "Chewing_and_mastication", "Walk_and_footsteps Run", "Chatter Crowd"),
    "speech": ("Conversation Speech Male_speech_and_man_speaking Female_speech_and_woman_speaking Child_speech_and_kid_speaking",),
    "animal": ("Dog Bark Growling", "Cat Meow Purr", "Bird Bird_vocalization_and_bird_call_and_bird_song Chirp_and_tweet",
               "Crow", "Gull_and_seagull", "Chicken_and_rooster Fowl", "Frog", "Cricket", "Insect"),
    "household": ("Door", "Sliding_door", "Cupboard_open_or_close Drawer_open_or_close", "Dishes_and_pots_and_pans",
                  "Cutlery_and_silverware", "Chink_and_clink", "Coin_(dropping)", "Computer_keyboard Typing Typewriter",
                  "Writing", "Scissors", "Tap", "Frying_(food)", "Toilet_flush", "Microwave_oven", "Clock Tick Tick-tock", "Camera"),
    "mechanical": ("Drill Power_tool", "Sawing", "Printer", "Mechanical_fan", "Engine Engine_starting Idling Accelerating_and_revving_and_vroom",
                   "Car Car_passing_by Race_car_and_auto_racing Truck Bus Traffic_noise_and_roadway_noise", "Motorcycle",
                   "Train Rail_transport Subway_and_metro_and_underground", "Aircraft Fixed-wing_aircraft_and_airplane", "Bicycle", "Skateboard",
                   "Boat_and_Water_vehicle"),
    "alarm": ("Alarm", "Siren", "Telephone Ringtone", "Doorbell", "Bicycle_bell", "Church_bell", "Vehicle_horn_and_car_horn_and_honking"),
    "water": ("Pour Fill_(with_liquid)", "Sink_(filling_or_washing) Water_tap_and_faucet Bathtub_(filling_or_washing)", "Drip Trickle_and_dribble",
              "Splash_and_splatter", "Boiling"),
    "nature": ("Rain Raindrop", "Wind", "Ocean Waves_and_surf", "Stream", "Fire Crackle", "Wind_chime Chime"),
    "music": ("Acoustic_guitar Guitar Strum Electric_guitar", "Bass_guitar", "Piano Keyboard_(musical)", "Organ", "Accordion", "Harmonica",
              "Bowed_string_instrument", "Harp", "Trumpet Brass_instrument", "Wind_instrument_and_woodwind_instrument", "Glockenspiel",
              "Marimba_and_xylophone Mallet_percussion", "Drum_kit Drum Snare_drum Bass_drum Hi-hat", "Tabla", "Tambourine",
              "Singing Male_singing Female_singing"),
}
KIND = {c: (kinds.split()[0], family) for family, group in FAMILIES.items() for kinds in group for c in kinds.split()}
LEVEL = dict(sudden_loud=-9, odd=-25, human=-23, speech=-24, animal=-20, household=-28, mechanical=-30, alarm=-19, water=-34, nature=-34, music=-25)
