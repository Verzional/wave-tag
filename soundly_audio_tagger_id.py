from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

import librosa
import numpy as np
from panns_inference import AudioTagging, labels

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
MAX_LONG_CHUNKS = 18  # Full 10s scan <=3m; 18 evenly spaced slices for longer recordings

# 1. Verified Indonesian Scene & Folder Rules (most specific first)
FOLDER_SCENE_RULES = [
    ("PASAR MALAM", "Pasar Malam"),
    ("PASAR TEMPAT MASAK", "Pasar, Area Masak"),
    ("PASAR DAGANG", "Pasar, Pedagang"),
    ("PASAR", "Pasar"),
    ("DAGANG", "Pedagang Kaki Lima"),
    ("FOODCOURT", "Food Court"),
    ("IT PLAZA", "Food Court, IT Plaza"),
    ("MALL", "Pusat Perbelanjaan"),
    ("CAFE RESTORAN", "Kafe, Restoran"),
    ("RESTORAN", "Restoran"),
    ("RESTO", "Restoran"),
    ("CAFE", "Kafe"),
    ("PINGGIR SUNGAI", "Pinggir Sungai"),
    ("DERMAGA", "Dermaga"),
    ("TUK TUK", "Tuk Tuk, Jalanan"),
    ("BALAPAN LIAR", "Balapan Liar, Jalanan"),
    ("BENGKEL MOTOR", "Bengkel Motor, Mobil"),
    ("BENGKEL", "Bengkel"),
    ("GUNUNG,DANAU,BUKIT", "Alam, Gunung, Danau"),
    ("GUNUNG", "Gunung"),
    ("DANAU", "Danau"),
    ("BUKIT", "Bukit"),
    ("RUMAH SAKIT", "Rumah Sakit"),
    ("RUMAH SUSUN", "Rumah Susun"),
    ("DALAM RUMAH", "Dalam Rumah"),
    ("RUMAH", "Rumah"),
    ("STASIUN", "Stasiun, Bandara"),
    ("BANDARA", "Bandara"),
    ("PESAWAT", "Bandara, Pesawat"),
    ("SEKOLAH", "Sekolah, Kampus"),
    ("KAMPUS", "Kampus"),
    ("GANG", "Gang, Tukang"),
    ("JALAN RAYA", "Jalan Raya"),
    ("KAMPUNG", "Kampung"),
    ("KANTOR", "Kantor"),
    ("KONSER", "Konser"),
    ("TAMAN", "Taman"),
    ("ATM MALAM", "Suasana Malam"),
    ("ANAK ANAK", "Anak Bermain"),
    ("ANAK KECIL", "Anak Bermain"),
    ("BACKPACKER", "Backpacker"),
    ("CROWD", "Keramaian"),
    ("MRT", "Stasiun MRT, Kereta"),
    ("GUN FOLLEY", "Senjata, Foley"),
    ("GUNSHOTS", "Tembakan Senjata"),
    ("SFX GUN MOVEMENT", "Senjata"),
    ("BUKA KERAN", "Keran Air"),
    ("HANDPHONE", "Handphone, Elektronik"),
    ("ELECTRONIC", "Elektronik"),
    ("PARROTS", "Burung Beo"),
    ("T REX", "T-Rex, Dinosaurus"),
    ("ELEPHANT", "Gajah"),
    ("BINATANG", "Hewan"),
    ("GAME SOUND", "Game"),
    ("KOMENTATOR BOLA", "Komentator Bola"),
    ("SIARAN BOLA", "Siaran Bola"),
    ("SIARAN TV", "Siaran TV"),
    ("RADIO", "Radio"),
    ("ADZAN", "Adzan"),
]

LOCATION_RULES = [
    ("BANGKOK", "Bangkok"),
    ("TOKYO", "Tokyo"),
    ("VIETNAM", "Vietnam"),
    ("GLODOK", "Glodok"),
    ("JKT", "Jakarta"),
    ("JAKARTA", "Jakarta"),
]

FILENAME_PHRASE_MAP = {
    "DOOR HANDLE": "Gagang Pintu",
    "INDOMART": "Indomart, Minimarket",
    "STIK PS": "Stik PS, Tombol Controller",
    "MAGRIB": "Suasana Magrib",
    "MAGHRIB": "Suasana Magrib",
    "PRIWIT": "Peluit",
    "AZAN": "Adzan",
}

GENERIC_FOLDERS = {
    "AUDIO", "STOCK ZOOM NEW", "ZOOM", "FOLDER01", "FOLDER0_2",
    "STOK EFFECT", "STOK ADZAN", "STOCK TV - RADIO - GAMEING",
}

OPAQUE_STEM_RE = re.compile(
    r"^(ZOOM[\s_-]*\d+|MRT[\s_-]*\d+|REC[\s_-]*\d+|TRACK[\s_-]*\d+|AUDIO[\s_-]*\d+|FOLDER[\s_-]*\d+|\d{2,})$",
    re.IGNORECASE,
)

# Context keywords for gating domain-specific false positives
WATER_CONTEXT_KW = ("DERMAGA", "SUNGAI", "PERAHU", "KAPAL", "DANAU", "LAUT", "PANTAI", "AIR")
COOKING_CONTEXT_KW = ("PASAR", "MASAK", "DAPUR", "RESTO", "CAFE", "FOODCOURT", "GORENG", "FRY", "KITCHEN")
TRANSIT_CONTEXT_KW = ("STASIUN", "MRT", "KERETA", "TRAIN", "RAIL", "SUBWAY", "BANDARA")
INDOOR_CONTEXT_KW = (
    "INDOMART", "MALL", "KANTOR", "DALAM RUMAH", "RUMAH SAKIT", "DAPUR",
    "CUCI PIRING", "SENDOK", "DOOR HANDLE", "STIK PS", "PRINT", "WARTEL",
    "BUKA KERAN", "KAFE", "RESTO", "FOODCOURT", "GAME", "SIARAN", "RADIO", "ADZAN", "AZAN",
)
GUN_CONTEXT_KW = ("GUN", "SENJATA", "TEMBAK", "RIFLE", "PISTOL", "SHOTGUN")
TONAL_CONTEXT_KW = ("ELECTRONIC", "HANDPHONE", "GAME", "ALARM", "BEEP", "SIREN", "RADIO", "TV", "SIARAN")

MUSIC_INSTRUMENT_LABELS = {
    "Music", "Singing", "Choir", "Rock music", "Video game music",
    "Guitar", "Acoustic guitar", "Electric guitar", "Plucked string instrument",
    "Violin, fiddle", "Bowed string instrument", "String section",
    "Piano", "Drum kit", "Bass drum", "Snare drum",
}
WATER_VEHICLE_LABELS = {"Boat, Water vehicle", "Motorboat, speedboat", "Rowboat, canoe, kayak", "Ship", "Sailboat, sailing ship"}
RAIL_LABELS = {"Subway, metro, underground", "Train", "Rail transport", "Railroad car, train wagon"}
BIRD_LABELS = {"Pigeon, dove", "Coo", "Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Squawk", "Crow"}

# 2. Expanded Indonesian AudioSet Event Map
EVENT_MAP_ID = {
    # Human, Speech, Crowd & Vocal
    "Speech": ("Suara Orang", 0.30),
    "Narration, monologue": ("Narasi", 0.32),
    "Conversation": ("Orang Ngobrol", 0.24),
    "Chatter": ("Gumaman Orang", 0.22),
    "Babbling": ("Gumaman Orang", 0.25),
    "Hubbub, speech noise, speech babble": ("Gumaman Orang", 0.22),
    "Whispering": ("Bisikan", 0.28),
    "Crowd": ("Keramaian", 0.24),
    "Cheering": ("Sorakan", 0.26),
    "Applause": ("Tepuk Tangan", 0.26),
    "Clapping": ("Tepuk Tangan", 0.28),
    "Children playing": ("Anak Bermain", 0.28),
    "Child speech, kid speaking": ("Suara Anak", 0.28),
    "Children shouting": ("Anak Teriak", 0.26),
    "Child singing": ("Nyanyian Anak", 0.30),
    "Female speech, woman speaking": ("Suara Wanita", 0.34),
    "Male speech, man speaking": ("Suara Pria", 0.34),
    "Shout": ("Teriakan", 0.30),
    "Yell": ("Teriakan", 0.30),
    "Screaming": ("Teriakan", 0.30),
    "Battle cry": ("Teriakan", 0.36),
    "Laughter": ("Tawa", 0.26),
    "Giggle": ("Tawa", 0.28),
    "Chuckle, chortle": ("Tawa Kecil", 0.30),
    "Snicker": ("Tawa Kecil", 0.34),
    "Crying, sobbing": ("Tangisan", 0.30),
    "Baby cry, infant cry": ("Tangisan Bayi", 0.28),
    "Cough": ("Batuk", 0.24),
    "Throat clearing": ("Dehem", 0.28),
    "Sneeze": ("Bersin", 0.28),
    "Snoring": ("Ngorok", 0.24),
    "Snort": ("Dengusan", 0.34),
    "Breathing": ("Napas", 0.24),
    "Wheeze": ("Napas Berat", 0.28),
    "Pant": ("Napas Terengah", 0.28),
    "Gasp": ("Tersengal", 0.28),
    "Sigh": ("Helaan Napas", 0.28),
    "Heart sounds, heartbeat": ("Detak Jantung", 0.34),
    "Walk, footsteps": ("Langkah Kaki", 0.22),
    "Shuffle": ("Langkah Kaki Pelan", 0.24),
    "Run": ("Langkah Berlari", 0.26),
    "Chant": ("Lantunan Suara", 0.25),
    "Mantra": ("Lantunan Suara", 0.28),
    "Singing": ("Orang Bernyanyi", 0.28),
    "Choir": ("Paduan Suara", 0.38),
    "Humming": ("Senandung", 0.30),
    "Whistling": ("Siulan", 0.26),
    # Music & Instruments
    "Music": ("Musik Latar", 0.28),
    "Rock music": ("Musik Rock", 0.35),
    "Guitar": ("Gitar", 0.30),
    "Acoustic guitar": ("Gitar Akustik", 0.30),
    "Electric guitar": ("Gitar Listrik", 0.30),
    "Plucked string instrument": ("Alat Musik Petik", 0.35),
    "Violin, fiddle": ("Biola", 0.30),
    "Bowed string instrument": ("Alat Musik Gesek", 0.35),
    "String section": ("Musik Gesek", 0.35),
    "Piano": ("Piano", 0.30),
    "Drum kit": ("Drum", 0.32),
    "Bass drum": ("Drum", 0.42),
    "Snare drum": ("Drum", 0.42),
    "Video game music": ("Musik Game", 0.28),
    # Vehicles, Traffic & Transit
    "Traffic noise, roadway noise": ("Lalu Lintas", 0.24),
    "Motor vehicle (road)": ("Kendaraan Lewat", 0.26),
    "Car": ("Mobil", 0.28),
    "Car passing by": ("Mobil Lewat", 0.24),
    "Motorcycle": ("Motor", 0.24),
    "Race car, auto racing": ("Geber", 0.26),
    "Truck": ("Truk", 0.28),
    "Bus": ("Bus", 0.28),
    "Vehicle horn, car horn, honking": ("Klakson", 0.22),
    "Toot": ("Klakson", 0.26),
    "Honk": ("Klakson", 0.36),
    "Air horn, truck horn": ("Klakson Truk", 0.26),
    "Car alarm": ("Alarm Mobil", 0.28),
    "Skidding": ("Rem", 0.26),
    "Tire squeal": ("Decit Ban", 0.26),
    "Air brake": ("Rem Angin", 0.24),
    "Engine": ("Mesin", 0.26),
    "Light engine (high frequency)": ("Mesin", 0.28),
    "Medium engine (mid frequency)": ("Mesin", 0.28),
    "Heavy engine (low frequency)": ("Mesin Berat", 0.28),
    "Engine starting": ("Mesin Menyala", 0.26),
    "Idling": ("Idle", 0.24),
    "Accelerating, revving, vroom": ("Akselerasi", 0.24),
    "Siren": ("Sirene", 0.26),
    "Police car (siren)": ("Sirene Polisi", 0.26),
    "Ambulance (siren)": ("Sirene Ambulans", 0.26),
    "Fire engine, fire truck (siren)": ("Sirene Pemadam", 0.26),
    "Emergency vehicle": ("Kendaraan Darurat", 0.28),
    "Boat, Water vehicle": ("Mesin Perahu", 0.26),
    "Motorboat, speedboat": ("Perahu Motor", 0.28),
    "Rowboat, canoe, kayak": ("Perahu Dayung", 0.28),
    "Ship": ("Kapal", 0.30),
    "Sailboat, sailing ship": ("Perahu", 0.30),
    "Subway, metro, underground": ("Kereta Bawah Tanah", 0.36),
    "Train": ("Kereta", 0.36),
    "Rail transport": ("Kereta", 0.36),
    "Railroad car, train wagon": ("Gerbong Kereta", 0.36),
    "Train wheels squealing": ("Decit Rel Kereta", 0.28),
    "Train horn": ("Klakson Kereta", 0.28),
    "Train whistle": ("Peluit Kereta", 0.28),
    "Aircraft": ("Pesawat", 0.48),
    "Aircraft engine": ("Mesin Pesawat", 0.48),
    "Jet engine": ("Mesin Pesawat", 0.44),
    "Helicopter": ("Helikopter", 0.35),
    "Bicycle": ("Sepeda", 0.28),
    "Bicycle bell": ("Bel Sepeda", 0.25),
    # Foley, Kitchen, Doors, Metal & Materials
    "Dishes, pots, and pans": ("Alat Masak, Klotekan Piring", 0.20),
    "Cutlery, silverware": ("Alat Makan", 0.20),
    "Chopping (food)": ("Memotong", 0.24),
    "Frying (food)": ("Suara Menggoreng", 0.24),
    "Door": ("Buka Tutup Pintu", 0.22),
    "Cupboard open or close": ("Buka Tutup Lemari", 0.24),
    "Drawer open or close": ("Laci", 0.24),
    "Doorbell": ("Bel Pintu", 0.24),
    "Ding-dong": ("Bel Pintu", 0.24),
    "Knock": ("Ketukan", 0.24),
    "Tap": ("Ketukan Pelan", 0.26),
    "Bell": ("Bell", 0.24),
    "Ding": ("Bell", 0.26),
    "Chime": ("Lonceng", 0.28),
    "Church bell": ("Lonceng", 0.28),
    "Clang": ("Metal Clank", 0.22),
    "Chink, clink": ("Dentingan Metal", 0.22),
    "Clatter": ("Klotekan", 0.22),
    "Scrape": ("Gesekan Metal", 0.22),
    "Scratch": ("Goresan", 0.26),
    "Squeak": ("Decitan", 0.24),
    "Creak": ("Deritan", 0.24),
    "Squeal": ("Decitan", 0.26),
    "Rattle": ("Gemerincing", 0.24),
    "Jingle, tinkle": ("Gemerincing", 0.24),
    "Keys jangling": ("Gemerincing Kunci", 0.28),
    "Coin (dropping)": ("Koin Jatuh", 0.24),
    "Glass": ("Kaca", 0.24),
    "Shatter": ("Kaca Pecah", 0.26),
    "Wood": ("Kayu", 0.26),
    "Crack": ("Retakan", 0.26),
    "Rustle": ("Gemerisik", 0.24),
    "Crumpling, crinkling": ("Kertas Remas", 0.24),
    "Tearing": ("Robekan", 0.24),
    "Rub": ("Gesekan", 0.26),
    "Zipper (clothing)": ("Resleting", 0.24),
    "Scissors": ("Gunting", 0.24),
    "Clicking": ("Suara Klik", 0.22),
    "Clickety-clack": ("Klotekan", 0.24),
    "Tick": ("Detik Jam", 0.26),
    "Tick-tock": ("Detik Jam", 0.26),
    "Bang": ("Bantingan", 0.26),
    "Slap, smack": ("Tamparan", 0.26),
    "Thump, thud": ("Debuman", 0.26),
    "Thunk": ("Debuman", 0.30),
    "Smash, crash": ("Benturan", 0.26),
    "Breaking": ("Pecahan", 0.26),
    "Crushing": ("Remukan", 0.26),
    "Crunch": ("Kriuk, Remukan", 0.26),
    "Sizzle": ("Desisan", 0.24),
    "Hiss": ("Desisan", 0.32),
    "Whoosh, swoosh, swish": ("Desingan", 0.24),
    "Arrow": ("Desingan Panah", 0.36),
    "Whip": ("Cambukan", 0.38),
    "Flap": ("Kepakan", 0.26),
    # Tools, Office, Electronics & Broadcast
    "Hammer": ("Palu", 0.24),
    "Sawing": ("Gergaji", 0.24),
    "Drill": ("Bor", 0.24),
    "Jackhammer": ("Bor Beton", 0.40),
    "Power tool": ("Alat Bengkel", 0.26),
    "Sanding": ("Amplas", 0.26),
    "Filing (rasp)": ("Kikir", 0.26),
    "Typing": ("Suara Ketikan", 0.22),
    "Computer keyboard": ("Keyboard", 0.22),
    "Typewriter": ("Mesin Tik", 0.24),
    "Printer": ("Mesin Print", 0.22),
    "Cash register": ("Mesin Kasir", 0.22),
    "Mechanical fan": ("Kipas Angin", 0.26),
    "Air conditioning": ("AC", 0.26),
    "Camera": ("Kamera", 0.24),
    "Single-lens reflex camera": ("Shutter Kamera", 0.32),
    "Telephone bell ringing": ("Dering Telepon", 0.24),
    "Ringtone": ("Nada Dering", 0.24),
    "Telephone dialing, DTMF": ("Tombol Telepon", 0.24),
    "Dial tone": ("Nada Sambung", 0.24),
    "Alarm": ("Alarm", 0.26),
    "Alarm clock": ("Jam Weker", 0.26),
    "Buzzer": ("Buzzer", 0.26),
    "Beep, bleep": ("Suara Bip", 0.24),
    "Whistle": ("Peluit", 0.22),
    "Radio": ("Radio", 0.36),
    "Television": ("Televisi", 0.36),
    "Loudspeaker": ("Suara TOA", 0.26),
    # Weapons & Explosions
    "Gunshot, gunfire": ("Tembakan", 0.24),
    "Machine gun": ("Senapan Mesin", 0.26),
    "Fusillade": ("Rentetan Tembakan", 0.26),
    "Artillery fire": ("Artileri", 0.28),
    "Cap gun": ("Letusan Senjata", 0.28),
    "Explosion": ("Ledakan", 0.26),
    "Boom": ("Ledakan", 0.28),
    "Fireworks": ("Kembang Api", 0.26),
    "Firecracker": ("Petasan", 0.26),
    # Water, Weather & Nature
    "Rain": ("Hujan", 0.24),
    "Raindrop": ("Tetesan Hujan", 0.24),
    "Rain on surface": ("Rintik Hujan", 0.24),
    "Thunder": ("Petir", 0.26),
    "Thunderstorm": ("Badai Petir", 0.26),
    "Wind": ("Angin", 0.28),
    "Rustling leaves": ("Gemerisik Daun", 0.24),
    "Water": ("Air", 0.26),
    "Water tap, faucet": ("Keran Air", 0.22),
    "Sink (filling or washing)": ("Air Mengalir", 0.22),
    "Bathtub (filling or washing)": ("Air Mengalir", 0.24),
    "Stream": ("Aliran Air", 0.24),
    "Waterfall": ("Air Terjun", 0.26),
    "Pour": ("Tuangan Air", 0.22),
    "Drip": ("Tetesan Air", 0.22),
    "Trickle, dribble": ("Gemericik Air", 0.22),
    "Gurgling": ("Gemericik Air", 0.24),
    "Splash, splatter": ("Kecipak Air", 0.22),
    "Slosh": ("Kocokan Air", 0.24),
    "Spray": ("Semprotan Air", 0.24),
    "Waves, surf": ("Riak Air", 0.26),
    "Ocean": ("Air Mengalir", 0.30),
    "Fire": ("Api", 0.26),
    "Crackle": ("Gemeretak Api", 0.26),
    # Animals
    "Crowing, cock-a-doodle-doo": ("Ayam Berkokok", 0.24),
    "Chicken, rooster": ("Ayam", 0.22),
    "Cluck": ("Ayam", 0.28),
    "Fowl": ("Unggas", 0.26),
    "Pigeon, dove": ("Burung Merpati", 0.28),
    "Coo": ("Burung Merpati", 0.28),
    "Bird": ("Burung", 0.24),
    "Bird vocalization, bird call, bird song": ("Burung", 0.24),
    "Chirp, tweet": ("Kicau Burung", 0.24),
    "Squawk": ("Burung Beo", 0.26),
    "Crow": ("Burung Gagak", 0.28),
    "Goose": ("Angsa", 0.38),
    "Duck": ("Bebek", 0.26),
    "Quack": ("Bebek", 0.26),
    "Dog": ("Anjing", 0.24),
    "Bark": ("Gonggongan Anjing", 0.26),
    "Bow-wow": ("Gonggongan Anjing", 0.26),
    "Cat": ("Kucing", 0.26),
    "Meow": ("Kucing", 0.26),
    "Roar": ("Auman", 0.26),
    "Roaring cats (lions, tigers)": ("Auman", 0.26),
    "Growling": ("Geraman", 0.26),
    "Insect": ("Serangga", 0.26),
    "Cricket": ("Jangkrik", 0.22),
    "Fly, housefly": ("Lalat", 0.34),
    "Mosquito": ("Nyamuk", 0.26),
    "Frog": ("Katak", 0.24),
    "Croak": ("Katak", 0.24),
}

BLACKLIST_LABELS = {
    "Outside, urban or manmade",
    "Outside, rural or natural",
    "Environmental noise",
    "Noise",
    "Sound effect",
    "Inside, small room",
    "Inside, large room or hall",
    "Inside, public space",
    "Silence",
    "Echo",
    "Reverberation",
    "Static",
    "Hum",
    "Buzz",
    "Vibration",
    "White noise",
    "Pink noise",
    "Field recording",
    "Animal",
    "Domestic animals, pets",
    "Livestock, farm animals, working animals",
    "Wild animals",
    "Vehicle",
    "Musical instrument",
    "Wind instrument, woodwind instrument",
    "Synthesizer",
    "Organ",
    "Percussion",
    "Drum",
    "Effects unit",
    "Distortion",
    "Sound reproduction",
    "Wind noise (microphone)",  # Routed exclusively to Notes as 'wind blow'
    # Common spectral false positives excluded from tagging
    "Clip-clop",
    "Horse",
    "Neigh, whinny",
    "Chainsaw",
    "Lawn mower",
    "Propeller, airscrew",
    "Fixed-wing aircraft, airplane",
    "Mouse",
    "Yodeling",
    "Basketball bounce",
    "Engine knocking",
    "Music of Latin America",
    "Timpani",
    "Rimshot",
    "Shofar",
}

OVERLAP_GROUPS = [
    {"Ayam Berkokok", "Ayam", "Unggas"},
    {"Anak Bermain", "Suara Anak"},
    {"Mesin Perahu", "Perahu Motor", "Perahu", "Kapal"},
    {"Kereta", "Kereta Bawah Tanah", "Gerbong Kereta"},
    {"Riak Air", "Air Mengalir", "Aliran Air", "Air", "Kecipak Air"},
    {"Keran Air", "Buka Keran"},
    {"Gitar", "Gitar Akustik", "Gitar Listrik", "Alat Musik Petik"},
    {"Biola", "Alat Musik Gesek", "Musik Gesek"},
    {"Tawa", "Tawa Kecil"},
    {"Tembakan", "Tembakan Senjata", "Senapan Mesin", "Rentetan Tembakan"},
    {"Burung", "Kicau Burung", "Burung Merpati", "Burung Beo"},
    {"Dering Telepon", "Nada Dering"},
    {"Mobil", "Mobil Lewat"},
    {"Langkah Kaki", "Langkah Kaki Pelan"},
    {"Hujan", "Rintik Hujan", "Tetesan Hujan"},
    {"Anjing", "Gonggongan Anjing"},
    {"Kamera", "Shutter Kamera"},
    {"Desingan", "Desingan Panah"},
    {"Musik Latar", "Musik Rock"},
]


def is_redundant_tag(candidate: str, existing_tags: list[str]) -> bool:
    cand_low = candidate.lower()
    for ex in existing_tags:
        ex_low = ex.lower()
        if cand_low in ex_low or ex_low in cand_low:
            return True
        for group in OVERLAP_GROUPS:
            if candidate in group and ex in group:
                return True
    return False


def infer_category(filepath: Path, raw_root: Path, duration: float) -> str:
    rel_parts = filepath.parent.relative_to(raw_root).parts
    stem_clean = re.sub(r"[_\-]+", " ", filepath.stem).upper()
    path_upper = " ".join(rel_parts + (stem_clean,)).upper()

    if "ADZAN" in stem_clean or "AZAN" in stem_clean:
        return "Voice"
    if re.search(r"\b(ATM|AMBIENCE|AMBIENT)\b", stem_clean):
        return "Ambience"
    if "GUN FOLLEY" in path_upper or "FOLEY" in path_upper:
        return "Foley"
    if "GAME_SOUND" in path_upper or "GAME SOUND" in path_upper:
        return "SFX"
    if any(k in path_upper for k in ("SIARAN TV", "SIARAN BOLA", "KOMENTATOR", "RADIO")):
        return "Broadcast"
    if "BINATANG" in path_upper:
        return "Animals"
    if "ADZAN" in path_upper:
        return "Voice"
    if any(k in path_upper for k in ("SFX", "STOK EFFECT", "HANDPHONE", "ELECTRONIC", "GUNSHOT")):
        return "SFX"
    if any(p.upper().startswith("ATM") or "AMBIEN" in p.upper() for p in rel_parts):
        return "Ambience"
    return "SFX" if duration < 15.0 else "Ambience"


def extract_filename_subject(stem: str, location: str) -> str:
    if OPAQUE_STEM_RE.match(stem.strip()):
        return ""

    s = re.sub(r"\.(avi|mp4|mov|mkv)$", "", stem, flags=re.IGNORECASE)
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"\b(sound\s*effect|sfx|atm|ambience|ambient|atmos|full\s*hd|hd|dup\d+)\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(take\s*\d+|t\d+)\b", " ", s, flags=re.IGNORECASE)
    if location:
        s = re.sub(rf"\b({re.escape(location)}|JKT)\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+\d{1,2}$", "", s.strip())
    s = re.sub(r"\s+", " ", s).strip(" ,.-")
    if not s or len(s) < 2:
        return ""

    up = s.upper()
    for k, v in FILENAME_PHRASE_MAP.items():
        if up == k:
            return v
        if re.search(rf"\b{re.escape(k)}\b", up):
            s = re.sub(rf"\b{re.escape(k)}\b", v, s, flags=re.IGNORECASE)
            up = s.upper()

    acronyms = {"DVD", "PS", "TV", "MRT", "AC", "TOA", "IT", "PC", "DJ", "MC"}
    words = []
    for w in s.split():
        clean_w = w.strip(",")
        if clean_w.upper() in acronyms:
            words.append(clean_w.upper() + ("," if w.endswith(",") else ""))
        else:
            words.append(w.capitalize())
    return " ".join(words)


def extract_verified_context(filepath: Path, raw_root: Path) -> tuple[list[str], str, bool]:
    rel_parts = filepath.parent.relative_to(raw_root).parts
    folder_text = " ".join(rel_parts).upper().replace("_", " ").replace("-", " ")
    stem_text = filepath.stem.upper().replace("_", " ").replace("-", " ")
    full_text = f"{folder_text} {stem_text}"

    location = ""
    for key, loc_label in LOCATION_RULES:
        if re.search(rf"\b{re.escape(key)}\b", full_text):
            location = loc_label
            break

    tags: list[str] = []
    for key, ind_label in FOLDER_SCENE_RULES:
        if key in folder_text:
            if ind_label == "Pasar" and any("Pasar" in t for t in tags):
                continue
            if not is_redundant_tag(ind_label, tags):
                tags.append(ind_label)
            break

    fn_subject = extract_filename_subject(filepath.stem, location)
    if fn_subject:
        replaced = False
        for i, existing in enumerate(tags):
            if existing.lower() in fn_subject.lower() and len(fn_subject) > len(existing):
                tags[i] = fn_subject
                replaced = True
                break
        if not replaced and not is_redundant_tag(fn_subject, tags):
            tags.append(fn_subject)

    is_opaque = bool(OPAQUE_STEM_RE.match(filepath.stem.strip())) or (
        not tags and any(p.upper() in GENERIC_FOLDERS for p in rel_parts)
    )
    return tags, location, is_opaque


def analyze_dsp_notes(filepath: Path, duration: float, top_probs: dict[str, list]) -> list[str]:
    """Detect genuine handling bumps on longer WAV field recordings (wind blow handled strictly via PANNs)."""
    notes: list[str] = []
    try:
        if duration >= 30.0 and filepath.suffix.lower() == ".wav":
            y_start, sr = librosa.load(str(filepath), sr=16000, mono=True, offset=0.0, duration=4.0)
            if len(y_start) >= 1600:
                S = np.abs(librosa.stft(y_start, n_fft=1024, hop_length=512))
                freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
                low_frames = np.mean(S[freqs < 90] ** 2, axis=0)
                med_low = float(np.median(low_frames)) + 1e-12
                if len(low_frames) > 10 and float(np.max(low_frames[:40]) / med_low) > 35.0:
                    notes.append("mic movement at start")
    except Exception:
        pass
    return notes


def scan_raw_audio(tagger: AudioTagging, filepath: Path) -> dict:
    duration = float(librosa.get_duration(path=str(filepath)))

    if duration <= 15.0:
        win = min(3.0, max(1.0, duration))
        hop = max(1.0, win / 2.0)
        offsets = np.arange(0.0, max(0.1, duration - 0.3), hop)[:10]
    elif duration <= 180.0:
        win = 10.0
        offsets = np.arange(0.0, max(1.0, duration - 1.0), 10.0)
    else:
        win = 10.0
        offsets = np.linspace(0.0, max(1.0, duration - 10.0), MAX_LONG_CHUNKS)

    max_probs = np.zeros(len(labels), dtype=np.float32)
    peak_offsets = np.zeros(len(labels), dtype=np.float32)

    for off in offsets:
        y, _ = librosa.load(str(filepath), sr=32000, mono=True, offset=float(off), duration=float(win))
        if len(y) < 1600:
            continue
        if len(y) < 32000:
            y = np.pad(y, (0, 32000 - len(y)))
        clipwise_output, _ = tagger.inference(y[None, :])
        probs = clipwise_output[0]
        better = probs > max_probs
        max_probs = np.where(better, probs, max_probs)
        peak_offsets = np.where(better, float(off), peak_offsets)

    top_probs: dict[str, list] = {}
    for idx in np.argsort(max_probs)[::-1][:40]:
        score = float(max_probs[idx])
        if score < 0.08:
            break
        sec = int(peak_offsets[idx])
        ts = f"{sec // 60:02d}:{sec % 60:02d}"
        top_probs[labels[idx]] = [round(score, 3), ts]

    dsp_notes = analyze_dsp_notes(filepath, duration, top_probs)
    return {
        "duration": round(duration, 2),
        "top_probs": top_probs,
        "dsp_notes": dsp_notes,
        "error": "",
    }


def build_tags_and_notes(
    filepath: Path, raw_root: Path, rec: dict, top_k: int = 7
) -> tuple[str, list[str], str, list[str], str, bool]:
    duration = float(rec.get("duration", 0.0))
    category = infer_category(filepath, raw_root, duration)
    context_tags, location, is_opaque = extract_verified_context(filepath, raw_root)
    top_probs: dict[str, list] = rec.get("top_probs", {})

    path_up = f"{filepath.parent.relative_to(raw_root)} {filepath.stem}".upper().replace("_", " ").replace("-", " ")
    is_adzan = "ADZAN" in path_up or "AZAN" in path_up
    is_sfx_like = category in {"SFX", "Foley", "Animals"}
    is_gun = any(k in path_up for k in GUN_CONTEXT_KW)
    is_indoor = any(k in path_up for k in INDOOR_CONTEXT_KW)
    has_water_ctx = any(k in path_up for k in WATER_CONTEXT_KW)
    has_cook_ctx = any(k in path_up for k in COOKING_CONTEXT_KW)
    has_transit_ctx = any(k in path_up for k in TRANSIT_CONTEXT_KW)
    is_tonal_sfx = any(k in path_up for k in TONAL_CONTEXT_KW)
    is_large_animal = any(k in path_up for k in ("ELEPHANT", "GAJAH", "T REX", "TREX"))
    music_score = top_probs.get("Music", [0.0])[0]

    indonesian_tags: list[str] = []
    full_527_log: list[str] = []
    has_novel_high_conf = False

    # Rebuild Notes cleanly from verified signals
    notes: list[str] = []
    if (
        "mic movement at start" in rec.get("dsp_notes", [])
        and category == "Ambience"
        and duration >= 30.0
        and filepath.suffix.lower() == ".wav"
    ):
        notes.append("mic movement at start")

    wind_mic = top_probs.get("Wind noise (microphone)", [0.0])[0]
    if wind_mic >= 0.25 and not is_indoor and category == "Ambience":
        notes.append("wind blow")

    sine_hit = top_probs.get("Sine wave")
    if sine_hit and sine_hit[0] >= 0.40 and not is_tonal_sfx:
        notes.append(f"mic feedback ({sine_hit[1]})")

    for raw_label, (score, ts) in sorted(top_probs.items(), key=lambda x: -x[1][0]):
        if score < 0.20:
            break
        if raw_label in BLACKLIST_LABELS:
            continue

        # Context-aware false-positive guards
        if raw_label == "Speech" and is_sfx_like and score < 0.72:
            continue
        if raw_label in MUSIC_INSTRUMENT_LABELS and is_adzan:
            continue
        if raw_label in {"Bass drum", "Snare drum"} and (is_gun or is_sfx_like or music_score < 0.30):
            continue
        if raw_label in {"Whip", "Jackhammer"} and is_gun:
            continue
        if raw_label == "Frying (food)" and not has_cook_ctx and score < 0.55:
            continue
        if raw_label in WATER_VEHICLE_LABELS and not has_water_ctx and score < 0.55:
            continue
        if raw_label in RAIL_LABELS and not has_transit_ctx and score < 0.52:
            continue
        if raw_label in BIRD_LABELS and is_indoor and score < 0.55:
            continue
        if raw_label in {"Goose", "Honk"} and is_large_animal:
            continue

        if raw_label in EVENT_MAP_ID:
            clean_id, min_thresh = EVENT_MAP_ID[raw_label]
            if raw_label == "Music" and is_sfx_like:
                min_thresh = 0.48
            if score >= min_thresh:
                if not is_redundant_tag(clean_id, indonesian_tags) and len(indonesian_tags) < top_k:
                    indonesian_tags.append(clean_id)
                full_527_log.append(f"{clean_id} ({score:.2f} @ {ts})")
                if raw_label == "Music" and category == "Ambience" and "music" not in notes:
                    notes.append("music")
        elif score >= 0.48:
            has_novel_high_conf = True
            full_527_log.append(f"[EN] {raw_label} ({score:.2f} @ {ts})")

    # Soundly / spreadsheet export ordering: Category, [Location], [Scene / Filename Subject], [Detected Events...]
    combined: list[str] = []
    if location:
        combined.append(location)
    for ct in context_tags:
        if not is_redundant_tag(ct, combined):
            combined.append(ct)
    for ev in indonesian_tags:
        if not is_redundant_tag(ev, combined):
            combined.append(ev)

    audit_log = ", ".join(full_527_log) or "Low confidence — manual check required"
    notes_str = ", ".join(dict.fromkeys(notes)) if notes else "-"
    return category, combined, audit_log, indonesian_tags, notes_str, (is_opaque or has_novel_high_conf)


def sanitize_filename(name: str) -> str:
    s = re.sub(r'[<>:"/\\|?*\uf000-\uf8ff]', "", name)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:180]


EXCLUDED_DIRS = {"STAGED_SOUNDLY_ID", "STAGED_OUTPUT", "__pycache__"}


def resolve_source_root(target_dir: Path) -> Path:
    """Use raw_sources/ if present, otherwise scan target_dir directly."""
    raw_root = target_dir / "raw_sources"
    return raw_root if raw_root.is_dir() else target_dir


def is_ignored_path(path: Path, root: Path) -> bool:
    rel_parts = path.relative_to(root).parts
    return any(p.startswith(".") or p in EXCLUDED_DIRS for p in rel_parts)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 soundly_audio_tagger_id.py <target_dir> [--fresh | --retag]")
        sys.exit(1)

    target_dir = Path(sys.argv[1]).resolve()
    if not target_dir.is_dir():
        print(f"Error: directory not found: {target_dir}")
        sys.exit(1)

    fresh = "--fresh" in sys.argv[2:]
    retag_only = "--retag" in sys.argv[2:]

    source_root = resolve_source_root(target_dir)
    staged_dir = target_dir / "STAGED_SOUNDLY_ID"
    register_csv = target_dir / "soundly_register_id.csv"
    sheet_csv = target_dir / "sheet_export.csv"
    cache_jsonl = target_dir / ".tagger_raw_v2.jsonl"

    if fresh and cache_jsonl.exists():
        cache_jsonl.unlink()

    cached: dict[str, dict] = {}
    if cache_jsonl.exists():
        with cache_jsonl.open("r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["rel_path"]] = rec

    files = sorted(
        f for f in source_root.rglob("*")
        if f.is_file() and not is_ignored_path(f, source_root) and f.suffix.lower() in AUDIO_EXTS
    )
    total = len(files)
    missing = [f for f in files if str(f.relative_to(source_root)) not in cached]

    if missing and not retag_only:
        print(f"Found {total} audio files ({len(cached)} cached, {len(missing)} to scan). Loading PANNs...")
        tagger = AudioTagging(checkpoint_path=None, device="cpu")
        start_time = time.time()
        processed_now = 0

        with cache_jsonl.open("a", encoding="utf-8") as cf:
            for i, f in enumerate(files, start=1):
                rel_key = str(f.relative_to(source_root))
                if rel_key in cached:
                    continue

                try:
                    entry = scan_raw_audio(tagger, f)
                except Exception as exc:
                    entry = {"duration": 0.0, "top_probs": {}, "dsp_notes": [], "error": str(exc)}

                entry["rel_path"] = rel_key
                cached[rel_key] = entry
                cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cf.flush()

                processed_now += 1
                elapsed = time.time() - start_time
                remaining = len(missing) - processed_now
                eta_min = (elapsed / processed_now) * remaining / 60.0 if processed_now else 0.0
                cat, comb, _, _, notes_str, _ = build_tags_and_notes(f, source_root, entry)
                preview = ", ".join([cat] + comb)
                print(f"[{i}/{total}] (ETA {eta_min:.1f}m) {rel_key}\n   -> {preview}  | Notes: {notes_str}")
    else:
        print(f"Retagging {total} files instantly from {cache_jsonl.name}...")

    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True)

    rows = []
    sheet_rows = []
    seen_names: dict[tuple[str, str], int] = {}

    for idx, f in enumerate(files, start=1):
        rel_key = str(f.relative_to(source_root))
        rec = cached.get(rel_key, {"duration": 0.0, "top_probs": {}, "dsp_notes": [], "error": "not cached"})
        category, combined_tags, audit_log, detected_events, notes_str, flagged_extra = build_tags_and_notes(
            f, source_root, rec
        )

        base_title = sanitize_filename(", ".join([category] + combined_tags))
        ext = f.suffix.lower()
        rel_dir_str = str(f.parent.relative_to(source_root))

        name_key = (rel_dir_str.lower(), f"{base_title.lower()}{ext}")
        seen_names[name_key] = seen_names.get(name_key, 0) + 1
        final_title = f"{base_title} {seen_names[name_key]:02d}" if seen_names[name_key] > 1 else base_title
        proposed_filename = f"{final_title}{ext}"

        dest_dir = staged_dir / f.parent.relative_to(source_root)
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest_dir / proposed_filename)

        needs_review = flagged_extra or not detected_events or bool(rec.get("error")) or ext == ".mp3"
        rows.append({
            "Asset_ID": f"SND-{idx:04d}",
            "Original_Path": rel_key,
            "Category": category,
            "Proposed_Filename_ID": proposed_filename,
            "Notes": notes_str,
            "All_Detected_527": audit_log,
            "Review_Status": "NEEDS_REVIEW" if needs_review else "READY",
        })
        sheet_rows.append({
            "File Name": f.stem,
            "Renamed Files": final_title,
            "Notes": notes_str,
        })

    if rows:
        with register_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with sheet_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["File Name", "Renamed Files", "Notes"])
            writer.writeheader()
            writer.writerows(sheet_rows)

    print(f"\nDone! Staged {len(rows)} files in {staged_dir}/")
    print(f"Saved {register_csv} and spreadsheet-ready {sheet_csv}.")


if __name__ == "__main__":
    main()
